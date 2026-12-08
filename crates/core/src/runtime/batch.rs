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
        if self.draft.is_some() {
            return 1;
        }
        match &self.network {
            Network::Cpu(net) if net.cpu_cohort_supported() => 2,
            Network::Cpu(_) | Network::MellumCpu(_) => 1,
            #[cfg(feature = "cuda")]
            Network::Cuda(_) => 8,
            #[cfg(feature = "cuda")]
            Network::MellumCuda(_) => 2,
            #[cfg(feature = "cuda")]
            Network::Mixed(net) => net.max_decode_batch(),
        }
    }

    /// Advance each supplied session by exactly one token. Two or more lanes
    /// execute one shared layer recipe, not multiple serial forwards.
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
        if matches!(&self.network, Network::Cpu(_)) {
            return self.cpu_decode_pair(steps);
        }
        #[cfg(feature = "cuda")]
        {
            self.cuda_decode(steps)
        }
        #[cfg(not(feature = "cuda"))]
        unreachable!("CPU batch limit checked")
    }

    fn cpu_decode_pair(&self, steps: &mut [DecodeStep<'_, '_>]) -> Result<()> {
        let [a, b] = steps else {
            return Err(Error::invalid("expected two CPU decode lanes"));
        };
        let tokens = [a.token, b.token];
        let positions = [a.session.position, b.session.position];
        let greedy = [a.mode == DecodeMode::Greedy, b.mode == DecodeMode::Greedy];
        let result = match (
            &self.network,
            &mut a.session.forward,
            &mut b.session.forward,
        ) {
            (Network::Cpu(net), Forward::Cpu(_, aw), Forward::Cpu(_, bw)) => net
                .evaluate_cpu_pair(
                    tokens,
                    positions,
                    aw,
                    bw,
                    [
                        a.session.logits.as_mut_slice(),
                        b.session.logits.as_mut_slice(),
                    ],
                    greedy,
                )
                .map(Vec::from),
            _ => Err(Error::invalid("CPU decode pair ownership mismatch")),
        };
        Self::complete_cohort(steps, result)
    }

    fn owns(&self, session: &Session<'_>) -> bool {
        match (&self.network, &session.forward) {
            (Network::Cpu(model), Forward::Cpu(owner, _)) => std::ptr::eq(model.as_ref(), *owner),
            (Network::MellumCpu(model), Forward::MellumCpu(owner, _)) => {
                std::ptr::eq(model.as_ref(), *owner)
            }
            #[cfg(feature = "cuda")]
            (Network::Cuda(model), Forward::Cuda(owner, _)) => std::ptr::eq(model.as_ref(), *owner),
            #[cfg(feature = "cuda")]
            (Network::MellumCuda(model), Forward::MellumCuda(owner, _)) => {
                std::ptr::eq(model.as_ref(), *owner)
            }
            #[cfg(feature = "cuda")]
            (Network::Mixed(model), Forward::Mixed(owner, _)) => {
                std::ptr::eq(model.as_ref(), *owner)
            }
            _ => false,
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_decode(&self, steps: &mut [DecodeStep<'_, '_>]) -> Result<()> {
        use crate::ops::LaneOutput;
        let Network::Cuda(net) = &self.network else {
            let result = self.mellum_pair(steps).map(Vec::from);
            return Self::complete_cohort(steps, result);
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
        Self::complete_cohort(steps, result)
    }

    #[cfg(feature = "cuda")]
    fn mellum_pair(&self, steps: &mut [DecodeStep<'_, '_>]) -> Result<[Option<u32>; 2]> {
        let [a, b] = steps else {
            return Err(Error::invalid("expected two Mellum decode lanes"));
        };
        let tokens = [a.token, b.token];
        let positions = [a.session.position, b.session.position];
        let modes = [a.mode == DecodeMode::Greedy, b.mode == DecodeMode::Greedy];
        let outputs = [
            a.session.logits.as_mut_slice(),
            b.session.logits.as_mut_slice(),
        ];
        match (
            &self.network,
            &mut a.session.forward,
            &mut b.session.forward,
        ) {
            (Network::MellumCuda(n), Forward::MellumCuda(_, aw), Forward::MellumCuda(_, bw)) => {
                n.decode_pair(tokens, positions, aw, bw, outputs, modes)
            }
            (Network::Mixed(n), Forward::Mixed(_, aw), Forward::Mixed(_, bw)) => {
                n.decode_pair(tokens, positions, aw, bw, outputs, modes)
            }
            _ => Err(Error::invalid("Mellum cohort ownership mismatch")),
        }
    }

    fn complete_cohort(
        steps: &mut [DecodeStep<'_, '_>],
        result: Result<Vec<Option<u32>>>,
    ) -> Result<()> {
        // Model a failure after device state may have changed, such as an
        // unsuccessful output read. This hook exists only in unit tests.
        #[cfg(test)]
        let result = cpu_tests::fail_after_evaluation(result);
        #[cfg(all(test, feature = "cuda"))]
        let result = tests::fail_after_evaluation(result);
        // A partially executed layer can have changed every cohort state.
        // Do not expose any successful position/result if one lane failed.
        let selected = match result {
            Ok(selected) if selected.len() == steps.len() => selected,
            Ok(_) => {
                invalidate_all(steps);
                return Err(Error::invalid("unexpected decode cohort result count"));
            }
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

fn invalidate_all(steps: &mut [DecodeStep<'_, '_>]) {
    for step in steps {
        step.session.invalidate();
        step.completed = false;
        step.selected = None;
    }
}

#[cfg(test)]
mod cpu_long_tests;
#[cfg(test)]
mod cpu_tests;
#[cfg(all(test, feature = "cuda"))]
mod tests;
