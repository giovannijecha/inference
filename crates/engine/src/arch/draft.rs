//! Bind the optional native draft block and verification operations.
use super::{Forward, Network};
use crate::Result;
impl Network {
    pub(crate) fn set_mtp_draft_depth(&mut self, depth: usize) {
        match self {
            Self::Qwen4Cpu(net) => net.set_mtp_draft_depth(depth),
            #[cfg(feature = "cuda")]
            Self::Qwen4Cuda(net) => net.set_cuda_mtp_draft_depth(depth),
            _ => {}
        }
    }
}

impl Forward<'_> {
    pub(crate) fn has_native_mtp(&self) -> bool {
        match self {
            Self::Qwen4Cpu(_, work) => work.as_deref().is_some_and(|w| w.has_mtp()),
            #[cfg(feature = "cuda")]
            Self::Qwen4Cuda(_, work) => work.as_deref().is_some_and(|w| w.has_mtp()),
            _ => false,
        }
    }

    pub(crate) fn draft_counts(&self) -> Option<(usize, usize)> {
        match self {
            Self::Qwen4Cpu(_, work) => work.as_deref().and_then(|w| w.draft_counts()),
            #[cfg(feature = "cuda")]
            Self::Qwen4Cuda(_, work) => work.as_deref().and_then(|w| w.draft_counts()),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_native_mtp(
        &mut self,
        tokens: &[u32],
        position: usize,
        host: &mut [f32],
        sampler: &mut crate::execution::sampling::Sampler,
        tokenizer: &crate::Tokenizer,
        spec: &mut crate::execution::speculative::adaptive::AdaptiveSpeculator,
    ) -> Option<Result<u32>> {
        match self {
            Self::Qwen4Cpu(net, work) => Some(net.select_with_mtp(
                tokens,
                position,
                work.as_deref_mut().expect("live workspace"),
                host,
                sampler,
                tokenizer,
                spec,
            )),
            #[cfg(feature = "cuda")]
            Self::Qwen4Cuda(net, work) => Some(net.select_with_mtp(
                tokens,
                position,
                work.as_deref_mut().expect("live workspace"),
                host,
                sampler,
                tokenizer,
                spec,
            )),
            _ => None,
        }
    }

    pub(crate) fn supports_ngram_verify(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(self, Self::NanbeigeCuda(_, _))
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_ngram_drafts(
        &mut self,
        tok: u32,
        drafts: &[u32],
        position: usize,
        host: &mut [f32],
        sampler: &mut crate::execution::sampling::Sampler,
        tokenizer: &crate::Tokenizer,
        spec: &mut crate::execution::speculative::adaptive::AdaptiveSpeculator,
    ) -> Result<(u32, Vec<(u32, u32)>)> {
        if let Self::NanbeigeCuda(net, work) = self {
            return net.verify_ngram_drafts(
                tok,
                drafts,
                position,
                work.as_deref_mut().expect("live workspace"),
                host,
                sampler,
                tokenizer,
                spec,
            );
        }
        Err(crate::Error::unsupported(
            "placement has no n-gram verifier",
        ))
    }
}
