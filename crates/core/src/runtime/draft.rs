use super::{Forward, Model, Network, Session};
#[cfg(feature = "cuda")]
use crate::cuda::Cuda;
use crate::{
    Error, Result,
    cpu::Cpu,
    gguf::Gguf,
    mellum::{Draft, Lookahead},
};
use std::path::Path;

pub(super) enum Head {
    Cpu(Box<Draft<Cpu>>),
    #[cfg(feature = "cuda")]
    Cuda(Box<Draft<Cuda>>),
}

pub(super) enum Active<'a> {
    Cpu(Box<Lookahead<'a, Cpu>>),
    #[cfg(feature = "cuda")]
    Cuda(Box<Lookahead<'a, Cuda>>),
}

impl Model {
    pub(crate) fn check_sampler(&self, sampler: &crate::sampling::Sampler) -> Result<()> {
        if self.draft.is_some() {
            crate::mellum::require_greedy(sampler.is_greedy())?;
        }
        Ok(())
    }

    pub(super) fn draft_memory(&self, context: usize) -> crate::WorkspaceMemory {
        match &self.draft {
            Some(Head::Cpu(h)) => h.session_memory(context, false),
            #[cfg(feature = "cuda")]
            Some(Head::Cuda(h)) => h.session_memory(context, true),
            None => crate::WorkspaceMemory::default(),
        }
    }

    /// Attach the matching local BF16 Mellum MTP head for target-verified
    /// greedy generation. Each session has a separate draft cache.
    pub fn with_draft_head(mut self, path: impl AsRef<Path>) -> Result<Self> {
        if self.draft.is_some() {
            return Err(Error::invalid("a draft head is already attached"));
        }
        let mut gguf = Gguf::open(path.as_ref())?;
        if gguf.text("general.architecture")? != "mellum"
            || gguf.u32("mellum.nextn_predict_layers")? != 1
        {
            return Err(Error::unsupported("expected a Mellum MTP draft head"));
        }
        let tokenizer = crate::tokenizer::read_tokenizer(&mut gguf, "mellum")?;
        if tokenizer != self.tokenizer {
            return Err(Error::invalid(
                "draft tokenizer differs from the target tokenizer",
            ));
        }
        drop(tokenizer);
        self.draft = Some(match &self.network {
            Network::MellumCpu(n) => Head::Cpu(Box::new(Draft::load(gguf, n.device())?)),
            #[cfg(feature = "cuda")]
            Network::MellumCuda(n) => Head::Cuda(Box::new(Draft::load(gguf, n.device())?)),
            #[cfg(feature = "cuda")]
            Network::Mixed(n) => Head::Cuda(Box::new(Draft::load(gguf, n.gpu())?)),
            _ => {
                return Err(Error::unsupported(
                    "a Mellum MTP head requires a Mellum target",
                ));
            }
        });
        self.placement.push_str(", target-verified BF16 MTP");
        Ok(self)
    }

    pub(super) fn draft_session(&self, context: usize) -> Result<Option<Active<'_>>> {
        let Some(head) = &self.draft else {
            return Ok(None);
        };
        let t = &self.tokenizer;
        Ok(Some(match (head, &self.network) {
            (Head::Cpu(h), Network::MellumCpu(n)) => {
                Active::Cpu(Box::new(Lookahead::new(h, n.device(), t, context)?))
            }
            #[cfg(feature = "cuda")]
            (Head::Cuda(h), Network::MellumCuda(n)) => {
                Active::Cuda(Box::new(Lookahead::new(h, n.device(), t, context)?))
            }
            #[cfg(feature = "cuda")]
            (Head::Cuda(h), Network::Mixed(n)) => {
                Active::Cuda(Box::new(Lookahead::new(h, n.gpu(), t, context)?))
            }
            _ => return Err(Error::invalid("draft and target placement mismatch")),
        }))
    }
}

impl Active<'_> {
    pub(super) fn evaluate(
        &mut self,
        forward: &mut Forward<'_>,
        tokens: &[u32],
        position: usize,
        host: Option<&mut [f32]>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        match (self, forward) {
            (Self::Cpu(s), Forward::MellumCpu(n, w)) => {
                s.evaluate(*n, w, tokens, position, host, greedy)
            }
            #[cfg(feature = "cuda")]
            (Self::Cuda(s), Forward::MellumCuda(n, w)) => {
                s.evaluate(*n, w, tokens, position, host, greedy)
            }
            #[cfg(feature = "cuda")]
            (Self::Cuda(s), Forward::Mixed(n, w)) => {
                s.evaluate(*n, w, tokens, position, host, greedy)
            }
            _ => Err(Error::invalid(
                "draft session does not match target placement",
            )),
        }
    }
}

impl Session<'_> {
    /// Proposed and accepted next-token candidates for this session.
    pub fn draft_counts(&self) -> Option<(usize, usize)> {
        self.draft.as_ref().map(|state| match state {
            Active::Cpu(s) => (s.proposed, s.accepted),
            #[cfg(feature = "cuda")]
            Active::Cuda(s) => (s.proposed, s.accepted),
        })
    }
}
