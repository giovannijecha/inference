//! Checked, independent-sequence decode. Invalid inputs never advance a lane.

use super::{Model, Output, Session};
use crate::{Error, Result, runtime::sampling::argmax};

/// A decode lane may request on-device greedy selection, on-device sampling,
/// or full F32 logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecodeMode {
    Greedy,
    Sampled(crate::SamplingOptions, f64),
    Logits,
}

/// One next-token evaluation in an independent session. Results are exposed
/// only after the entire checked operation completes.
pub struct DecodeStep<'a, 'model> {
    pub(crate) session: &'a mut Session<'model>,
    pub(crate) token: u32,
    pub(crate) mode: DecodeMode,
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

    pub fn mode(&self) -> DecodeMode {
        self.mode
    }

    pub fn selected(&self) -> Option<u32> {
        self.completed.then_some(self.selected).flatten()
    }

    pub fn scores(&self) -> Option<&[f32]> {
        (self.completed
            && (self.mode == DecodeMode::Logits
                || (matches!(self.mode, DecodeMode::Sampled(..)) && self.selected.is_none())))
        .then_some(&self.session.logits)
    }

    pub(crate) fn scores_mut(&mut self) -> Option<&mut [f32]> {
        (self.completed && self.mode == DecodeMode::Logits)
            .then_some(self.session.logits.as_mut_slice())
    }
}

impl Model {
    /// Maximum supported independent-sequence decode lanes for placement.
    pub fn max_decode_batch(&self) -> usize {
        self.network.max_decode_batch()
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
                DecodeMode::Sampled(options, draw) => Output::Sampled(options, draw),
                DecodeMode::Logits => Output::Logits,
            };
            let selected = step
                .session
                .append(std::slice::from_ref(&step.token), output)?;
            match step.mode {
                DecodeMode::Greedy => {
                    step.selected = Some(selected.unwrap_or_else(|| argmax(&step.session.logits)));
                }
                DecodeMode::Sampled(..) => {
                    step.selected = selected;
                }
                DecodeMode::Logits => {}
            }
            step.completed = true;
            return Ok(());
        }
        let result = self.network.decode_cohort(steps);
        Self::complete_cohort(steps, result)
    }

    fn owns(&self, session: &Session<'_>) -> bool {
        std::ptr::eq(self, session.model)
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
                (Ok(id), DecodeMode::Sampled(..)) => step.selected = id,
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
