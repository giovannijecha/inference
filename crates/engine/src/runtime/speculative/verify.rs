//! Shared draft decisions, acceptance, and pending-token accounting.

use super::{adaptive::AdaptiveSpeculator, rejection::verify_draft_token};
use crate::{Result, runtime::sampling::Sampler};
use std::collections::VecDeque;

pub(crate) enum DraftChoice {
    Ngram(Vec<u32>),
    Native(usize),
    None,
}

/// Drains one verified output only when the caller supplied the expected token.
/// A mismatch or a new multi-token prompt invalidates the remaining queue.
pub(crate) fn take_matching_pending(
    pending: &mut VecDeque<(u32, u32)>,
    tokens: &[u32],
) -> Option<u32> {
    if let [tok] = tokens
        && let Some((expected, next)) = pending.pop_front()
        && expected == *tok
    {
        return Some(next);
    }
    pending.clear();
    None
}

/// Selects prompt lookup before an in-sync native draft head, preserving
/// controller depth and cooldown decisions.
pub(crate) fn choose_hybrid_draft(
    spec: &mut AdaptiveSpeculator,
    max_k: usize,
    native_in_sync: bool,
    stop: impl Fn(u32) -> bool,
) -> DraftChoice {
    let ngram = spec.propose_ngram_min_len(max_k, 4, stop);
    if !ngram.is_empty() {
        return DraftChoice::Ngram(ngram);
    }
    let depth = if native_in_sync {
        spec.controller.choose_mtp_k(max_k)
    } else {
        0
    };
    if depth == 0 {
        DraftChoice::None
    } else {
        DraftChoice::Native(depth)
    }
}

/// Scores one proposal without changing the order or number of RNG draws.
fn decide_draft(
    candidate: u32,
    greedy_target: Option<u32>,
    target_logits: &[f32],
    draft_distribution: &[(u32, f64)],
    sampler: &mut Sampler,
) -> Result<(bool, u32)> {
    if let Some(target) = greedy_target {
        return Ok((target == candidate, target));
    }
    let target = sampler.distribution(target_logits)?;
    Ok(verify_draft_token(
        &target,
        draft_distribution,
        candidate,
        sampler.draw_unit(),
        sampler.draw_unit(),
    ))
}

/// A verified prefix is committed as a unit. The caller owns any
/// device-specific snapshot needed to rewind the remaining rows.
pub(crate) struct Acceptance {
    pub count: usize,
    correction: Option<u32>,
    stopped: bool,
}

pub(crate) fn verification_tokens(input: u32, drafts: &[u32]) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(1 + drafts.len());
    tokens.push(input);
    tokens.extend_from_slice(drafts);
    tokens
}

impl Acceptance {
    pub(crate) fn complete(
        self,
        drafts: &[u32],
        host: &mut [f32],
        sampler: &mut Sampler,
        score: impl FnOnce(usize, &mut [f32], bool) -> Result<Option<u32>>,
    ) -> Result<(u32, Vec<(u32, u32)>)> {
        self.finish(drafts, || {
            let greedy = sampler.is_greedy();
            let id = score(drafts.len(), host, greedy)?;
            if greedy {
                Ok(id.unwrap_or_else(|| crate::runtime::sampling::argmax(host)))
            } else {
                sampler.sample(host)
            }
        })
    }

    pub(crate) fn commit(
        &self,
        proposed: usize,
        rollback: impl FnOnce(usize) -> Result<()>,
    ) -> Result<usize> {
        // The input token precedes the proposed continuation.
        let committed = 1 + self.count;
        if self.count < proposed {
            rollback(committed)?;
        }
        Ok(committed)
    }

    pub(crate) fn finish(
        self,
        drafts: &[u32],
        bonus: impl FnOnce() -> Result<u32>,
    ) -> Result<(u32, Vec<(u32, u32)>)> {
        if self.count == 0 {
            return Ok((self.correction.expect("rejected token"), Vec::new()));
        }
        let continuation = match (self.stopped, self.correction) {
            (true, _) => None,
            (_, Some(id)) => Some(id),
            (_, None) => Some(bonus()?),
        };
        Ok((
            drafts[0],
            verified_pending(drafts, self.count, continuation),
        ))
    }
}

/// A missing distribution denotes deterministic prompt lookup. Native
/// draft heads pass their actual sampling distributions in proposal order.
pub(crate) fn verify(
    drafts: &[u32],
    distributions: Option<&[Vec<(u32, f64)>]>,
    host: &mut [f32],
    sampler: &mut Sampler,
    stop: impl Fn(u32) -> bool,
    mut score: impl FnMut(usize, &mut [f32], bool) -> Result<Option<u32>>,
) -> Result<Acceptance> {
    let greedy = sampler.is_greedy();
    for (i, &candidate) in drafts.iter().enumerate() {
        let id = score(i, host, greedy)?;
        let target = greedy.then(|| id.unwrap_or_else(|| crate::runtime::sampling::argmax(host)));
        let point_mass = [(candidate, 1.)];
        let proposal = match distributions {
            Some(rows) => rows.get(i).map(Vec::as_slice).unwrap_or_default(),
            None => &point_mass,
        };
        let (accepted, actual) = decide_draft(candidate, target, host, proposal, sampler)?;
        if !accepted {
            return Ok(Acceptance {
                count: i,
                correction: Some(actual),
                stopped: false,
            });
        }
        if stop(candidate) {
            return Ok(Acceptance {
                count: i + 1,
                correction: None,
                stopped: true,
            });
        }
    }
    Ok(Acceptance {
        count: drafts.len(),
        correction: None,
        stopped: false,
    })
}

/// Links accepted native drafts and an optional rejection or bonus token.
fn verified_pending(drafts: &[u32], accepted: usize, continuation: Option<u32>) -> Vec<(u32, u32)> {
    let mut pending = Vec::with_capacity(accepted);
    for i in 0..accepted {
        let next = if i + 1 < accepted {
            Some(drafts[i + 1])
        } else {
            continuation
        };
        if let Some(next) = next {
            pending.push((drafts[i], next));
        }
    }
    pending
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rollback_includes_input_and_queues_only_verified_tokens() {
        let result = Acceptance {
            count: 2,
            correction: Some(9),
            stopped: false,
        };
        let mut rewind = 0;
        result
            .commit(3, |n| {
                rewind = n;
                Ok(())
            })
            .unwrap();
        assert_eq!(rewind, 3);
        assert_eq!(
            result.finish(&[1, 2, 3], || panic!()).unwrap(),
            (1, vec![(1, 2), (2, 9)])
        );
        let result = Acceptance {
            count: 1,
            correction: None,
            stopped: true,
        };
        assert_eq!(result.finish(&[7], || panic!()).unwrap(), (7, vec![]));
        let result = Acceptance {
            count: 0,
            correction: Some(8),
            stopped: false,
        };
        assert_eq!(result.finish(&[1], || panic!()).unwrap(), (8, vec![]));
    }
}
