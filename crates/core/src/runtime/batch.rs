//! Checked, independent-sequence decode. Invalid inputs never advance a lane.

use super::{Forward, Model, Network, Output, Session};
use crate::{Error, Result, sampling::argmax};

/// A decode lane may request on-device greedy selection or full F32 logits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecodeMode {
    Greedy,
    Logits,
}

/// One next-token evaluation in an independent session. Results are exposed
/// only after the entire checked operation completes.
pub struct DecodeStep<'a, 'model> {
    session: &'a mut Session<'model>,
    token: u32,
    mode: DecodeMode,
    selected: Option<u32>,
    completed: bool,
}

impl<'a, 'model> DecodeStep<'a, 'model> {
    pub fn new(session: &'a mut Session<'model>, token: u32, mode: DecodeMode) -> Self {
        Self {
            session,
            token,
            mode,
            selected: None,
            completed: false,
        }
    }

    pub fn selected(&self) -> Option<u32> {
        self.completed.then_some(self.selected).flatten()
    }

    pub fn scores(&self) -> Option<&[f32]> {
        (self.completed && self.mode == DecodeMode::Logits).then_some(&self.session.logits)
    }
}

impl Model {
    /// Maximum supported independent-sequence decode lanes for placement.
    pub fn max_decode_batch(&self) -> usize {
        match &self.network {
            Network::Cpu(_) => 1,
            #[cfg(feature = "cuda")]
            Network::Cuda(_) => 8,
        }
    }

    /// Advance each supplied session by exactly one token. Two or more lanes
    /// execute a shared CUDA layer recipe, not multiple serial forwards.
    /// One lane keeps the existing fast path. All inputs are checked before
    /// evaluation; a device failure invalidates any possibly advanced lanes.
    pub fn decode_batch(&self, steps: &mut [DecodeStep<'_, '_>]) -> Result<()> {
        for step in steps.iter_mut() {
            step.completed = false;
            step.selected = None;
        }
        if steps.is_empty() || steps.len() > self.max_decode_batch() {
            return Err(Error::unsupported("decode batch size for selected device"));
        }
        for step in steps.iter() {
            if !self.owns(step.session) {
                return Err(Error::invalid("decode lane belongs to another model"));
            }
            step.session
                .validate_append(std::slice::from_ref(&step.token))?;
        }
        if let [step] = steps {
            let output = match step.mode {
                DecodeMode::Greedy => Output::Greedy,
                DecodeMode::Logits => Output::Logits,
            };
            let selected = step
                .session
                .append(std::slice::from_ref(&step.token), output)?;
            if step.mode == DecodeMode::Greedy {
                step.selected = Some(selected.unwrap_or_else(|| argmax(&step.session.logits)));
            }
            step.completed = true;
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            self.cuda_decode(steps)
        }
        #[cfg(not(feature = "cuda"))]
        unreachable!("CPU batch limit checked")
    }

    fn owns(&self, session: &Session<'_>) -> bool {
        match (&self.network, &session.forward) {
            (Network::Cpu(model), Forward::Cpu(owner, _)) => std::ptr::eq(model.as_ref(), *owner),
            #[cfg(feature = "cuda")]
            (Network::Cuda(model), Forward::Cuda(owner, _)) => std::ptr::eq(model.as_ref(), *owner),
            #[cfg(feature = "cuda")]
            _ => false,
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_decode(&self, steps: &mut [DecodeStep<'_, '_>]) -> Result<()> {
        use crate::ops::LaneOutput;
        let Network::Cuda(net) = &self.network else {
            unreachable!("placement checked")
        };
        let count = steps.len();
        let mut tokens = Vec::with_capacity(count);
        let mut positions = Vec::with_capacity(count);
        let result = {
            let mut works = Vec::with_capacity(count);
            let mut outputs = Vec::with_capacity(count);
            for step in steps.iter_mut() {
                let session = &mut *step.session;
                let Forward::Cuda(_, work) = &mut session.forward else {
                    unreachable!("lane owner checked")
                };
                works.push(work.as_deref_mut().expect("live workspace"));
                tokens.push(step.token);
                positions.push(session.position);
                outputs.push(LaneOutput {
                    host: session.logits.as_mut_slice(),
                    greedy: step.mode == DecodeMode::Greedy,
                    selected: None,
                });
            }
            net.evaluate_cohort(&tokens, &positions, &mut works, &mut outputs)
                .map(|_| outputs.iter().map(|lane| lane.selected).collect::<Vec<_>>())
        };
        // Model a failure after device state may have changed, such as an
        // unsuccessful output read. This hook exists only in unit tests.
        #[cfg(test)]
        let result = tests::fail_after_evaluation(result);
        // A partially executed layer can have changed every cohort state.
        // Do not expose any successful position/result if one lane failed.
        let selected = match result {
            Ok(selected) => selected,
            Err(error) => {
                invalidate_all(steps);
                return Err(error);
            }
        };
        for (step, selected) in steps.iter_mut().zip(selected) {
            let result = step.session.complete(Ok(selected), true);
            match (result, step.mode) {
                (Ok(Some(id)), DecodeMode::Greedy) => step.selected = Some(id),
                (Ok(None), DecodeMode::Logits) => {}
                (Err(error), _) => {
                    invalidate_all(steps);
                    return Err(error);
                }
                _ => {
                    invalidate_all(steps);
                    return Err(Error::invalid("unexpected decode cohort output mode"));
                }
            }
        }
        for step in steps {
            step.session.position += 1;
            step.completed = true;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn invalidate_all(steps: &mut [DecodeStep<'_, '_>]) {
    for step in steps {
        step.session.invalidate();
        step.completed = false;
        step.selected = None;
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests;
