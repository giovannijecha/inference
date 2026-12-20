//! Adaptive lossless speculative decoding (native MTP and n-gram lookup).

pub(crate) mod adaptive;
mod adaptive_session;
#[cfg(test)]
mod adaptive_tests;
pub(crate) mod native;
pub(crate) mod ngram;
pub(crate) mod progress;
pub(crate) mod rejection;
pub(crate) mod verify;
pub use adaptive::SpeculationMode;

use super::{Model, Session};
use crate::Result;

impl Model {
    pub(crate) fn check_sampler(&self, _sampler: &crate::runtime::sampling::Sampler) -> Result<()> {
        Ok(())
    }

    /// Configures native MTP draft depth (`0` disables native MTP, `1..=2`
    /// sets the speculative lookahead depth for architectures with built-in
    /// MTP layers).
    pub fn set_mtp_draft_depth(&mut self, depth: usize) {
        self.network.set_mtp_draft_depth(depth);
    }
}

impl Session<'_> {
    pub(super) fn try_select_native_mtp(
        &mut self,
        tokens: &[u32],
        sampler: &mut crate::runtime::sampling::Sampler,
        tokenizer: &crate::Tokenizer,
    ) -> Option<Result<u32>> {
        let has_native = self.forward.has_native_mtp();
        if !has_native {
            return None;
        }
        if let Err(err) = self.validate_append(tokens) {
            return Some(Err(err));
        }
        let pos = self.position;
        self.speculator.observe(tokens);
        let res = self
            .forward
            .select_native_mtp(
                tokens,
                pos,
                self.logits.as_mut_slice(),
                sampler,
                tokenizer,
                &mut self.speculator,
            )
            .expect("checked native MTP");
        Some(match res {
            Ok(id) => {
                self.position += tokens.len();
                Ok(id)
            }
            Err(err) => {
                self.failed = true;
                Err(err)
            }
        })
    }

    /// Proposed and accepted next-token candidates for this session.
    pub fn draft_counts(&self) -> Option<(usize, usize)> {
        self.forward.draft_counts()
    }
}
