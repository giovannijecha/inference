//! Local model loading and checked, incremental execution sessions.

use std::path::Path;

mod batch;
mod memory;
pub use batch::{DecodeMode, DecodeStep};
pub use memory::WorkspaceMemory;

#[cfg(feature = "cuda")]
use crate::cuda::Cuda;
use crate::{
    CpuConfig, CpuKernel, Device, DeviceMemory, Error, Result, Tokenizer,
    chat_template::ChatTemplate,
    cpu::Cpu,
    gguf::Gguf,
    lfm3,
    sampling::{Sampler, argmax},
};

fn check_architecture(gguf: &Gguf) -> Result<()> {
    if gguf.contains_key("general.type") && gguf.text("general.type")? != "model" {
        return Err(Error::unsupported(
            "expected a GGUF model, not an adapter or vocabulary",
        ));
    }
    match gguf.text("general.architecture")? {
        "lfm3" => Ok(()),
        name => Err(Error::unsupported(format!("architecture {name:?}"))),
    }
}

enum Network {
    Cpu(Box<lfm3::Network<Cpu>>),
    #[cfg(feature = "cuda")]
    Cuda(Box<lfm3::Network<Cuda>>),
}

/// Loaded immutable weights, tokenizer and a verified optional chat profile.
/// Each session owns its sequence state and shares the loaded model.
pub struct Model {
    network: Network,
    tokenizer: Tokenizer,
    chat_template: Option<ChatTemplate>,
}

impl Model {
    /// Loads a supported local GGUF v3 checkpoint with the scalar reference.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_kernel(path, CpuKernel::Scalar)
    }

    /// Loads a supported checkpoint with an explicit CPU projection kernel.
    pub fn load_with_kernel(path: impl AsRef<Path>, kernel: CpuKernel) -> Result<Self> {
        Self::load_on(path, Device::Cpu(kernel))
    }

    /// Loads a CPU model with an explicit bounded compute team.
    pub fn load_cpu(path: impl AsRef<Path>, config: CpuConfig) -> Result<Self> {
        let cpu = Cpu::configured(config)?;
        Self::load_impl(path, Device::Cpu(cpu.kernel()), Some(cpu))
    }

    /// Loads on the selected device. Placement never falls back implicitly.
    pub fn load_on(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_impl(path, device, None)
    }

    fn load_impl(path: impl AsRef<Path>, device: Device, cpu: Option<Cpu>) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        if matches!(device, Device::Cuda { .. }) {
            return Err(Error::unsupported("this build has no CUDA feature"));
        }
        let mut gguf = Gguf::open(path.as_ref())?;
        check_architecture(&gguf)?;
        if let Device::Cpu(kernel) = device
            && !kernel.is_available()
        {
            return Err(Error::unsupported(format!(
                "CPU kernel {kernel:?} on this CPU"
            )));
        }
        let tokenizer = read_tokenizer(&mut gguf)?;
        let chat_template =
            ChatTemplate::recognize(&tokenizer, gguf.text("tokenizer.chat_template").ok());
        let vocab = tokenizer.vocab_size();
        let network = match device {
            Device::Cpu(kernel) => Network::Cpu(Box::new(lfm3::Network::load(
                gguf,
                vocab,
                cpu.unwrap_or_else(|| Cpu::serial(kernel)),
            )?)),
            #[cfg(feature = "cuda")]
            Device::Cuda { ordinal, compute } => Network::Cuda(Box::new(lfm3::Network::load(
                gguf,
                vocab,
                Cuda::open(ordinal, compute)?,
            )?)),
            #[cfg(not(feature = "cuda"))]
            Device::Cuda { .. } => unreachable!("CUDA availability was checked"),
        };
        Ok(Self {
            network,
            tokenizer,
            chat_template,
        })
    }

    /// The byte-BPE tokenizer associated with the loaded weights.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Largest verified session for this checkpoint, subject to the KV budget.
    pub fn context_limit(&self) -> usize {
        match &self.network {
            Network::Cpu(model) => model.context_limit(),
            #[cfg(feature = "cuda")]
            Network::Cuda(model) => model.context_limit(),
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
            _ => Ok(None),
        }
    }

    /// Starts an empty, independent session with a fixed token capacity.
    pub fn session(&self, context: usize) -> Result<Session<'_>> {
        let forward = match &self.network {
            Network::Cpu(net) => Forward::Cpu(net, net.workspace(context)?),
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => Forward::Cuda(net, Some(net.workspace(context)?)),
        };
        Ok(Session {
            forward,
            position: 0,
            context,
            failed: false,
            logits: vec![0.0; self.tokenizer.vocab_size()],
        })
    }
}

impl Tokenizer {
    /// Reads a supported tokenizer and checks GGUF framing without loading
    /// weight payloads. Raw text does not recognize control tokens.
    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Self> {
        let mut gguf = Gguf::open(path.as_ref())?;
        check_architecture(&gguf)?;
        read_tokenizer(&mut gguf)
    }
}

fn read_tokenizer(gguf: &mut Gguf) -> Result<Tokenizer> {
    if gguf.text("tokenizer.ggml.model")? != "gpt2" || gguf.text("tokenizer.ggml.pre")? != "lfm2" {
        return Err(Error::unsupported(
            "expected GPT-2 byte BPE with pre-tokenizer lfm2",
        ));
    }
    if gguf.flag("tokenizer.ggml.add_bos_token")? || gguf.flag("tokenizer.ggml.add_eos_token")? {
        return Err(Error::unsupported("automatic BOS or EOS insertion"));
    }
    Tokenizer::new(
        gguf.take_texts("tokenizer.ggml.tokens")?,
        gguf.take_i32s("tokenizer.ggml.token_type")?,
        gguf.take_texts("tokenizer.ggml.merges")?,
        gguf.u32("tokenizer.ggml.eos_token_id")?,
    )
}

enum Forward<'a> {
    Cpu(&'a lfm3::Network<Cpu>, Box<lfm3::Workspace<Cpu>>),
    #[cfg(feature = "cuda")]
    Cuda(&'a lfm3::Network<Cuda>, Option<Box<lfm3::Workspace<Cuda>>>),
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
    context: usize,
    position: usize,
    failed: bool,
    logits: Vec<f32>,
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
            #[cfg(feature = "cuda")]
            Forward::Cuda(_, work) => work.as_deref().expect("live workspace").tile_capacity(),
        }
    }

    fn append(&mut self, tokens: &[u32], output: Output) -> Result<Option<u32>> {
        self.validate_append(tokens)?;
        let wants_logits = output != Output::State;
        let host = wants_logits.then_some(self.logits.as_mut_slice());
        let greedy = output == Output::Greedy;
        let result = match &mut self.forward {
            Forward::Cpu(net, work) => net.evaluate(tokens, self.position, work, host, greedy),
            #[cfg(feature = "cuda")]
            Forward::Cuda(net, work) => net.evaluate(
                tokens,
                self.position,
                work.as_deref_mut().expect("live workspace"),
                host,
                greedy,
            ),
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
