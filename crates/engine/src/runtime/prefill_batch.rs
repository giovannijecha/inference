//! Batched cross-request prefill for `ConstrainedTurn` cohorts on CUDA
//! (up to 512 tokens): packs ready prompts greedily into ONE shared
//! dense-projection pass.

use super::{ConstrainedTurn, Model};
#[cfg(feature = "cuda")]
use super::{DecodeMode, Forward};
#[cfg(feature = "cuda")]
use crate::GenerationEvent;
use crate::{Error, Result, StreamEvent, TurnPhase};

#[cfg(feature = "cuda")]
pub(crate) struct PrefillLane<'a, 'model> {
    pub tokens: &'a [u32],
    pub start: usize,
    pub finish: bool,
    pub mode: DecodeMode,
    pub forward: &'a mut Forward<'model>,
    pub logits: &'a mut [f32],
}

impl Model {
    /// Whether this model and placement supports batched cross-request prefill.
    pub fn supports_batched_prefill(&self) -> bool {
        self.network.supports_batched_prefill()
    }

    /// Advances a cohort of `ConstrainedTurn` lanes currently in `TurnPhase::Prefill`
    /// in a single batched forward pass (bounded by `total_budget`).
    pub fn prefill_constrained_batch(
        &self,
        turns: &mut [&mut ConstrainedTurn<'_>],
        total_budget: usize,
        mut observe: impl FnMut(usize, StreamEvent<'_>) -> Result<()>,
    ) -> Result<Vec<Result<()>>> {
        if turns.len() < 2 || turns.len() > self.max_decode_batch() || total_budget == 0 {
            return Err(Error::invalid("invalid constrained prefill batch"));
        }
        for t in turns.iter() {
            if !std::ptr::eq(self, t.model) || t.turn_phase() != TurnPhase::Prefill {
                return Err(Error::invalid("prefill batch requires prefill-ready turns"));
            }
        }

        #[cfg(feature = "cuda")]
        if self.supports_batched_prefill() {
            return self.prefill_cuda_cohort(turns, total_budget.min(512), &mut observe);
        }

        let mut results = Vec::with_capacity(turns.len());
        let per = (total_budget / turns.len()).max(1);
        for (idx, t) in turns.iter_mut().enumerate() {
            let r = t.advance(per, |ev| observe(idx, ev)).map(|_| ());
            results.push(r);
        }
        Ok(results)
    }

    #[cfg(feature = "cuda")]
    fn prefill_cuda_cohort(
        &self,
        turns: &mut [&mut ConstrainedTurn<'_>],
        budget: usize,
        observe: &mut impl FnMut(usize, StreamEvent<'_>) -> Result<()>,
    ) -> Result<Vec<Result<()>>> {
        let lanes = turns.len();
        // 1. Probe prefix cache on newly started turns, then greedily pack full
        //    prompts/checkpoints within `budget` so completed prompts enter
        //    decode together without unnecessary splits.
        let mut active_indices: Vec<usize> = Vec::with_capacity(lanes);
        let mut ranges: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(lanes);
        let mut remaining_budget = budget;
        for (idx, t) in turns.iter_mut().enumerate() {
            if remaining_budget == 0 {
                break;
            }
            if !t.prefill_started {
                t.prefill_started = true;
                observe(
                    idx,
                    StreamEvent::Generation(GenerationEvent::PrefillStarted),
                )?;
                let hit = t.session.prefill_cached(&t.prompt)?;
                t.cached_tokens = hit;
                t.evaluated = hit;
            }
            let next_cp = t.checkpoints.iter().copied().find(|&cp| cp > t.evaluated);
            let target = next_cp.unwrap_or(t.prompt.len());
            let want = target - t.evaluated;
            if want > remaining_budget && !active_indices.is_empty() {
                continue;
            }
            let take = want.min(remaining_budget);
            let end = t.evaluated + take;
            remaining_budget -= take;
            let save_cp = next_cp.filter(|&cp| end == cp);
            active_indices.push(idx);
            ranges.push((t.evaluated, end, save_cp));
        }

        let mut results: Vec<Result<()>> = (0..lanes).map(|_| Ok(())).collect();
        if active_indices.len() == 1 {
            let idx = active_indices[0];
            let (start, end, _) = ranges[0];
            let r = turns[idx]
                .advance(end - start, |ev| observe(idx, ev))
                .map(|_| ());
            results[idx] = r;
            return Ok(results);
        }

        let n = active_indices.len();
        for (&idx, &(start, end, _)) in active_indices.iter().zip(&ranges) {
            turns[idx]
                .session
                .validate_append(&turns[idx].prompt[start..end])?;
        }

        let mut modes = Vec::with_capacity(n);
        let mut batch = Vec::with_capacity(n);
        for (i, t) in turns.iter_mut().enumerate() {
            let slot = batch.len();
            if active_indices.get(slot) != Some(&i) {
                continue;
            }
            let (start, end, _) = ranges[slot];
            let finish = end == t.prompt.len();
            let mode = if finish {
                t.decode_mode()
            } else {
                DecodeMode::Greedy
            };
            modes.push(mode);
            batch.push(PrefillLane {
                tokens: &t.prompt[start..end],
                start: t.session.position,
                finish,
                mode,
                forward: &mut t.session.forward,
                logits: &mut t.session.logits,
            });
        }
        let selected_res = self.network.prefill_cohort(batch);
        let selected = match selected_res {
            Ok(s) => s,
            Err(err) => {
                for &idx in &active_indices {
                    turns[idx].cancel();
                }
                return Err(err);
            }
        };

        for (slot, ((&idx, &(start, end, save_cp)), sel)) in
            active_indices.iter().zip(&ranges).zip(selected).enumerate()
        {
            let t = &mut turns[idx];
            let res: Result<()> = (|| {
                t.session.position += end - start;
                t.evaluated = end;
                if let Some(cp) = save_cp {
                    let is_final = t.checkpoints.last().copied() == Some(cp);
                    t.session.save_prefix_inner(&t.prompt[..cp], false)?;
                    if is_final && self.has_disk_cache() {
                        t.pending_disk_save = Some(cp);
                    }
                }
                if end == t.prompt.len() {
                    observe(
                        idx,
                        StreamEvent::Generation(GenerationEvent::PrefillFinished),
                    )?;
                    let tok = match (t.constraint.as_ref(), modes[slot], sel) {
                        (Some(grammar), _, _) => {
                            grammar.apply_mask(&mut t.session.logits, self.tokenizer())?;
                            t.sampler.sample_masked(&t.session.logits)?
                        }
                        (None, DecodeMode::Greedy, Some(id)) => id,
                        (None, DecodeMode::Sampled(_, _), Some(id)) => id,
                        (None, DecodeMode::Sampled(_, draw), None) => {
                            t.sampler.sample_with_draw(&t.session.logits, draw)?
                        }
                        (None, DecodeMode::Logits, _) => t.sampler.sample(&t.session.logits)?,
                        _ => return Err(Error::invalid("missing batched prefill token")),
                    };
                    t.accept_token(tok, &mut |ev| observe(idx, ev))?;
                }
                Ok(())
            })();
            if res.is_err() {
                t.cancel();
            }
            results[idx] = res;
        }
        Ok(results)
    }
}
