//! Incremental single-sequence execution session with automatic workspace and logits pooling.

use super::{Forward, Output};
use crate::{
    Error, Result, Tokenizer,
    execution::{sampling::Sampler, speculative},
    ops::argmax,
};

/// Incremental, single-sequence context. Invalid input does not advance it;
/// a failed evaluation invalidates the potentially partial layer state.
pub struct Session<'a> {
    pub(super) model: &'a super::Model,
    pub(super) disk_cache: Option<&'a super::kv::disk_cache::DiskPrefixCache>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) model_fingerprint: [u8; 32],
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) profile: crate::ComputeProfile,
    pub(super) disk_checkpoints: Vec<super::kv::disk_cache_format::CheckpointRecord>,
    pub(super) speculator: speculative::adaptive::AdaptiveSpeculator,
    pub(super) spec_pending: std::collections::VecDeque<(u32, u32)>,
    pub(super) spec_remaining: usize,
    pub(crate) forward: Forward<'a>,
    pub(super) context: usize,
    pub(crate) position: usize,
    pub(super) failed: bool,
    pub(crate) logits: Vec<f32>,
}

impl Session<'_> {
    /// Number of tokens already evaluated into this session's state.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Fixed maximum number of tokens in this session.
    pub fn capacity(&self) -> usize {
        self.context
    }

    /// Space remaining without resetting or changing the context.
    pub fn remaining(&self) -> usize {
        self.context - self.position
    }

    /// Appends a prefix, computing logits only after its last token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.append(tokens, Output::Logits)?;
        Ok(&self.logits)
    }

    /// Consumes one token and returns next-token logits in vocabulary order.
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        self.prefill(std::slice::from_ref(&token))
    }

    pub(crate) fn select(&mut self, tokens: &[u32], sampler: &mut Sampler) -> Result<u32> {
        if sampler.is_greedy() {
            let selected = self.append(tokens, Output::Greedy)?;
            Ok(selected.unwrap_or_else(|| argmax(&self.logits)))
        } else {
            let draw = sampler.draw_unit();
            let options = sampler.options();
            let selected = self.append(tokens, Output::Sampled(options, draw))?;
            match selected {
                Some(id) => Ok(id),
                None => sampler.sample_with_draw(&self.logits, draw),
            }
        }
    }

    pub(crate) fn select_with_tokenizer(
        &mut self,
        tokens: &[u32],
        sampler: &mut Sampler,
        tokenizer: &Tokenizer,
    ) -> Result<u32> {
        if let Some(res) = self.try_select_native_mtp(tokens, sampler, tokenizer) {
            return res;
        }
        if let Some(res) = self.try_select_adaptive_ngram(tokens, sampler, tokenizer) {
            return res;
        }
        let t0 = std::time::Instant::now();
        let tok = self.select(tokens, sampler)?;
        if tokens.len() == 1 {
            self.record_plain_decode_timing(t0.elapsed().as_secs_f64() * 1000.0);
            self.speculator.observe(&[tok]);
        } else {
            self.speculator.observe(tokens);
            self.speculator.observe(&[tok]);
        }
        Ok(tok)
    }

    pub(crate) fn select_constrained(
        &mut self,
        tokens: &[u32],
        sampler: &mut Sampler,
        constraint: Option<&crate::JsonConstraint>,
        tokenizer: &Tokenizer,
    ) -> Result<u32> {
        if let Some(grammar) = constraint {
            self.append(tokens, Output::Logits)?;
            grammar.apply_mask(&mut self.logits, tokenizer)?;
            sampler.sample_masked(&self.logits)
        } else {
            self.select_with_tokenizer(tokens, sampler, tokenizer)
        }
    }

    /// Retains completed turn tokens without computing an unused distribution.
    pub(crate) fn retain(&mut self, tokens: &[u32]) -> Result<()> {
        self.append(tokens, Output::State)?;
        Ok(())
    }

    pub(crate) fn check_state(&self) -> Result<()> {
        if self.failed {
            return Err(Error::invalid(
                "session cannot be reused after a failed evaluation or stream",
            ));
        }
        Ok(())
    }

    pub(crate) fn invalidate(&mut self) {
        self.failed = true;
    }

    pub(super) fn validate_append(&self, tokens: &[u32]) -> Result<()> {
        self.check_state()?;
        if tokens.is_empty() {
            return Err(Error::invalid("empty tokenized prompt"));
        }
        if tokens.len() > self.remaining() {
            return Err(Error::invalid("prefix exceeds remaining session context"));
        }
        if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= self.logits.len()) {
            return Err(Error::invalid(format!(
                "token id {bad} is outside the vocabulary"
            )));
        }
        Ok(())
    }

    pub(crate) fn prefill_quantum(&self) -> usize {
        self.forward.tile_capacity()
    }

    pub(super) fn append(&mut self, tokens: &[u32], output: Output) -> Result<Option<u32>> {
        self.validate_append(tokens)?;
        let wants_logits = !matches!(output, Output::State);
        let result = self.forward.execute(super::execution::Request {
            tokens,
            start: self.position,
            output,
            logits: &mut self.logits,
        });
        let selected = self.complete(result, wants_logits)?;
        self.position += tokens.len();
        Ok(selected)
    }

    pub(super) fn complete(
        &mut self,
        result: Result<Option<u32>>,
        check_logits: bool,
    ) -> Result<Option<u32>> {
        match result {
            Err(error) => {
                self.invalidate();
                Err(error)
            }
            Ok(Some(token)) if token as usize >= self.logits.len() => {
                self.invalidate();
                Err(Error::invalid("device produced an invalid token ID"))
            }
            Ok(None) if check_logits && self.logits.iter().any(|score| !score.is_finite()) => {
                self.invalidate();
                Err(Error::invalid("model produced non-finite logits"))
            }
            Ok(selected) => Ok(selected),
        }
    }
}
