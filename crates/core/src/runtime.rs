//! Local model loading and checked, incremental execution sessions.

mod batch;
mod draft;
mod load;
mod memory;
pub use batch::{DecodeMode, DecodeStep};
pub use memory::WorkspaceMemory;

#[cfg(feature = "cuda")]
use crate::cuda::Cuda;
use crate::{
    DeviceMemory, Error, Result, Tokenizer,
    chat_template::ChatTemplate,
    cpu::Cpu,
    lfm3, mellum,
    sampling::{Sampler, argmax},
};

enum Network {
    Cpu(Box<lfm3::Network<Cpu>>),
    MellumCpu(Box<mellum::Network<Cpu>>),
    #[cfg(feature = "cuda")]
    Cuda(Box<lfm3::Network<Cuda>>),
    #[cfg(feature = "cuda")]
    MellumCuda(Box<mellum::Network<Cuda>>),
    #[cfg(feature = "cuda")]
    Mixed(Box<mellum::Hybrid>),
}

/// Loaded immutable weights, tokenizer and a verified optional chat profile.
/// Each session owns its sequence state and shares the loaded model.
pub struct Model {
    network: Network,
    tokenizer: Tokenizer,
    chat_template: Option<ChatTemplate>,
    default_id: &'static str,
    placement: String,
    draft: Option<draft::Head>,
}

impl Model {
    /// Default identifier advertised by the local API for this checkpoint profile.
    pub fn default_id(&self) -> &'static str {
        self.default_id
    }

    /// Selected execution devices and layer split.
    pub fn placement(&self) -> &str {
        &self.placement
    }

    /// The byte-BPE tokenizer associated with the loaded weights.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Largest verified session for this checkpoint, subject to the KV budget.
    pub fn context_limit(&self) -> usize {
        match &self.network {
            Network::Cpu(model) => model.context_limit(),
            Network::MellumCpu(model) => model.context_limit(),
            #[cfg(feature = "cuda")]
            Network::Cuda(model) => model.context_limit(),
            #[cfg(feature = "cuda")]
            Network::MellumCuda(model) => model.context_limit(),
            #[cfg(feature = "cuda")]
            Network::Mixed(model) => model.context_limit(),
        }
    }

    /// Whether the checkpoint has a recognized text-only chat template.
    pub fn supports_chat(&self) -> bool {
        self.chat_template.is_some()
    }

    pub(crate) fn chat_template(&self) -> Result<&ChatTemplate> {
        self.chat_template
            .as_ref()
            .ok_or_else(|| Error::unsupported("checkpoint has no verified text chat template"))
    }

    /// Native accelerator allocation accounting, when using CUDA.
    pub fn device_memory(&self) -> Result<Option<DeviceMemory>> {
        match &self.network {
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => net.device().memory().map(Some),
            #[cfg(feature = "cuda")]
            Network::MellumCuda(net) => net.device().memory().map(Some),
            #[cfg(feature = "cuda")]
            Network::Mixed(net) => net.gpu().memory().map(Some),
            _ => Ok(None),
        }
    }

    /// Starts an empty, independent session with a fixed token capacity.
    pub fn session(&self, context: usize) -> Result<Session<'_>> {
        let draft = self.draft_session(context)?;
        let forward = match &self.network {
            Network::Cpu(net) => Forward::Cpu(net, net.workspace(context)?),
            Network::MellumCpu(net) => Forward::MellumCpu(net, net.workspace(context)?),
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => Forward::Cuda(net, Some(net.workspace(context)?)),
            #[cfg(feature = "cuda")]
            Network::MellumCuda(net) => Forward::MellumCuda(net, net.workspace(context)?),
            #[cfg(feature = "cuda")]
            Network::Mixed(net) => Forward::Mixed(net, net.workspace(context)?),
        };
        Ok(Session {
            forward,
            draft,
            position: 0,
            context,
            failed: false,
            logits: vec![0.0; self.tokenizer.vocab_size()],
        })
    }
}

enum Forward<'a> {
    Cpu(&'a lfm3::Network<Cpu>, Box<lfm3::Workspace<Cpu>>),
    MellumCpu(&'a mellum::Network<Cpu>, Box<mellum::Workspace<Cpu>>),
    #[cfg(feature = "cuda")]
    Cuda(&'a lfm3::Network<Cuda>, Option<Box<lfm3::Workspace<Cuda>>>),
    #[cfg(feature = "cuda")]
    MellumCuda(&'a mellum::Network<Cuda>, Box<mellum::Workspace<Cuda>>),
    #[cfg(feature = "cuda")]
    Mixed(&'a mellum::Hybrid, Box<mellum::HybridWorkspace>),
}

#[derive(PartialEq, Eq)]
enum Output {
    State,
    Logits,
    Greedy,
}

/// Incremental, single-sequence context. Invalid input does not advance it;
/// a failed evaluation invalidates the potentially partial layer state.
pub struct Session<'a> {
    forward: Forward<'a>,
    draft: Option<draft::Active<'a>>,
    context: usize,
    position: usize,
    failed: bool,
    logits: Vec<f32>,
}

impl Session<'_> {
    /// Reuse a canonical Mellum text prefix while all KV rows required by
    /// its next query are still present. A zero return starts a fresh causal
    /// sequence in the same allocation. Draft and recurrent state use their
    /// architecture-specific fresh-workspace path.
    pub(crate) fn rewind_mellum(&mut self, prefix: usize) -> Result<Option<usize>> {
        self.check_state()?;
        if prefix > self.position {
            return Err(Error::invalid("rewind exceeds committed position"));
        }
        let kv_only = match self.forward {
            Forward::MellumCpu(..) => true,
            #[cfg(feature = "cuda")]
            Forward::MellumCuda(..) | Forward::Mixed(..) => true,
            _ => false,
        };
        if self.draft.is_some() || !kv_only {
            return Ok(None);
        }
        self.position = mellum::retained_prefix(self.position, prefix, self.context);
        Ok(Some(self.position))
    }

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
        if self.draft.is_some() {
            mellum::require_greedy(sampler.is_greedy())?;
        }
        if sampler.is_greedy() {
            let selected = self.append(tokens, Output::Greedy)?;
            Ok(selected.unwrap_or_else(|| argmax(&self.logits)))
        } else {
            self.append(tokens, Output::Logits)?;
            sampler.sample(&self.logits)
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

    fn validate_append(&self, tokens: &[u32]) -> Result<()> {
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
        match &self.forward {
            Forward::Cpu(_, work) => work.tile_capacity(),
            Forward::MellumCpu(_, work) => work.tile_capacity(),
            #[cfg(feature = "cuda")]
            Forward::MellumCuda(_, work) => work.tile_capacity(),
            #[cfg(feature = "cuda")]
            Forward::Mixed(_, work) => work.tile_capacity(),
            #[cfg(feature = "cuda")]
            Forward::Cuda(_, work) => work.as_deref().expect("live workspace").tile_capacity(),
        }
    }

    fn append(&mut self, tokens: &[u32], output: Output) -> Result<Option<u32>> {
        self.validate_append(tokens)?;
        let wants_logits = output != Output::State;
        let host = wants_logits.then_some(self.logits.as_mut_slice());
        let greedy = output == Output::Greedy;
        let result = if let Some(active) = &mut self.draft {
            active.evaluate(&mut self.forward, tokens, self.position, host, greedy)
        } else {
            match &mut self.forward {
                Forward::Cpu(net, work) => net.evaluate(tokens, self.position, work, host, greedy),
                Forward::MellumCpu(net, work) => {
                    net.evaluate(tokens, self.position, work, host, greedy)
                }
                #[cfg(feature = "cuda")]
                Forward::MellumCuda(net, work) => {
                    net.evaluate(tokens, self.position, work, host, greedy)
                }
                #[cfg(feature = "cuda")]
                Forward::Mixed(net, work) => {
                    net.evaluate(tokens, self.position, work, host, greedy)
                }
                #[cfg(feature = "cuda")]
                Forward::Cuda(net, work) => net.evaluate(
                    tokens,
                    self.position,
                    work.as_deref_mut().expect("live workspace"),
                    host,
                    greedy,
                ),
            }
        };
        let selected = self.complete(result, wants_logits)?;
        self.position += tokens.len();
        Ok(selected)
    }

    fn complete(&mut self, result: Result<Option<u32>>, check_logits: bool) -> Result<Option<u32>> {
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

#[cfg(feature = "cuda")]
impl Drop for Session<'_> {
    fn drop(&mut self) {
        if !self.failed
            && let Forward::Cuda(net, work) = &mut self.forward
            && let Some(work) = work.take()
        {
            net.recycle(work);
        }
    }
}
#[cfg(all(test, feature = "cuda"))]
mod raw_prefill_probe;
