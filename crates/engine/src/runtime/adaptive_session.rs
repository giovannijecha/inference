//! Session-level adaptive n-gram speculative verification dispatch
//! with architecture capabilities bound in `arch`.

use crate::execution::speculative::{adaptive::DraftSource, verify::take_matching_pending};
use crate::{Result, Tokenizer, execution::sampling::Sampler, runtime::Session};

impl Session<'_> {
    /// Observes prompt tokens (including SSD-cached prefixes) in the n-gram
    /// drafter so prompt-lookup works identically after cache hits.
    pub(crate) fn observe_speculation_prompt(&mut self, tokens: &[u32]) {
        self.speculator.observe(tokens);
    }

    /// Bounds speculative lookahead to the remaining caller token budget so
    /// pending verified tokens are always drained before a turn finishes.
    pub(crate) fn set_speculation_budget(&mut self, remaining_tokens: usize) {
        self.spec_remaining = remaining_tokens;
    }

    /// Dispatches one decode/prefill token slice through `AdaptiveSpeculator`
    /// when a matching n-gram continuation exists.
    pub(crate) fn try_select_adaptive_ngram(
        &mut self,
        tokens: &[u32],
        sampler: &mut Sampler,
        tokenizer: &Tokenizer,
    ) -> Option<Result<u32>> {
        if !self.speculator.controller.mode().uses_ngram() {
            return None;
        }
        // Serve previously verified queued token if input matches.
        if let [_tok] = tokens {
            if let Some(next) = take_matching_pending(&mut self.spec_pending, tokens) {
                self.position += 1;
                self.speculator.observe(&[next]);
                return Some(Ok(next));
            }
        } else {
            self.spec_pending.clear();
            self.speculator.observe(tokens);
            return None;
        }

        let [tok] = *tokens else {
            return None;
        };
        if self.position == 0
            || tokenizer.is_stop(tok)
            || self.spec_remaining <= 1
            || self.position + 2 >= self.context
        {
            return None;
        }

        let supported = self.forward.supports_ngram_verify();
        if !supported {
            return None;
        }

        let max_k = 3
            .min(self.context.saturating_sub(self.position + 1))
            .min(self.spec_remaining.saturating_sub(1));
        if max_k == 0 {
            return None;
        }
        let drafts = self
            .speculator
            .propose_ngram(max_k, |t| tokenizer.is_stop(t));
        if drafts.is_empty() {
            return None;
        }
        if let Err(err) = self.validate_append(tokens) {
            return Some(Err(err));
        }

        #[cfg(feature = "cuda")]
        {
            let pos = self.position;
            let res = self.forward.verify_ngram_drafts(
                tok,
                &drafts,
                pos,
                self.logits.as_mut_slice(),
                sampler,
                tokenizer,
                &mut self.speculator,
            );
            Some(match res {
                Ok((first, pending)) => {
                    self.position += 1;
                    self.spec_pending.extend(pending);
                    self.speculator.observe(&[first]);
                    Ok(first)
                }
                Err(err) => {
                    self.failed = true;
                    Err(err)
                }
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (sampler, drafts, DraftSource::None);
            None
        }
    }

    pub(crate) fn record_plain_decode_timing(&mut self, elapsed_ms: f64) {
        self.speculator
            .controller
            .record_step(DraftSource::None, 0, 0, elapsed_ms);
    }
}
