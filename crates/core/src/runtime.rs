//! Model loading, checked sessions and deterministic greedy continuation.

use std::path::Path;

#[cfg(feature = "cuda")]
use crate::cuda::Cuda;
use crate::{
    CpuKernel, Device, DeviceMemory, Error, Result, Tokenizer, cpu::Cpu, gguf::Gguf, lfm3, qwen3,
    tokenizer::Profile,
};

#[derive(Clone, Copy)]
enum Architecture {
    Qwen3,
    Lfm3,
}

impl Architecture {
    fn read(gguf: &Gguf) -> Result<Self> {
        if gguf.contains_key("general.type") && gguf.text("general.type")? != "model" {
            return Err(Error::unsupported(
                "expected a GGUF model, not an adapter or vocabulary",
            ));
        }
        match gguf.text("general.architecture")? {
            "qwen3" => Ok(Self::Qwen3),
            "lfm3" => Ok(Self::Lfm3),
            name => Err(Error::unsupported(format!("architecture {name:?}"))),
        }
    }
}

enum Network {
    Qwen3(qwen3::Network),
    Lfm3(lfm3::Network<Cpu>),
    #[cfg(feature = "cuda")]
    CudaLfm3(Box<lfm3::Network<Cuda>>),
}

/// A loaded single-file checkpoint. Sessions share its immutable weights.
pub struct Model {
    network: Network,
    tokenizer: Tokenizer,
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

    /// Loads a supported checkpoint on the selected device, or returns an
    /// error. Device selection is never an implicit fallback.
    pub fn load_on(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        if matches!(device, Device::Cuda { .. }) {
            return Err(Error::unsupported("this build has no CUDA feature"));
        }
        let mut gguf = Gguf::open(path.as_ref())?;
        let architecture = Architecture::read(&gguf)?;
        match device {
            Device::Cpu(kernel) => {
                if !kernel.is_available() {
                    return Err(Error::unsupported(format!(
                        "CPU kernel {kernel:?} on this CPU"
                    )));
                }
                if kernel.tile_size().is_some() && !matches!(architecture, Architecture::Lfm3) {
                    return Err(Error::unsupported(
                        "tiled CPU prefill is only verified for LFM3",
                    ));
                }
                gguf.set_kernel(kernel);
            }
            Device::Cuda { .. } if !matches!(architecture, Architecture::Lfm3) => {
                return Err(Error::unsupported(
                    "CUDA execution is only verified for LFM3",
                ));
            }
            Device::Cuda { .. } => (),
        }
        let tokenizer = read_tokenizer(&mut gguf, architecture)?;
        let vocab = tokenizer.vocab_size();
        let network = match (architecture, device) {
            (Architecture::Qwen3, Device::Cpu(_)) => {
                Network::Qwen3(qwen3::Network::load(gguf, vocab)?)
            }
            (Architecture::Lfm3, Device::Cpu(kernel)) => {
                Network::Lfm3(lfm3::Network::load(gguf, vocab, Cpu(kernel))?)
            }
            #[cfg(feature = "cuda")]
            (Architecture::Lfm3, Device::Cuda { ordinal, compute }) => Network::CudaLfm3(Box::new(
                lfm3::Network::load(gguf, vocab, Cuda::open(ordinal, compute)?)?,
            )),
            _ => return Err(Error::unsupported("selected model/device combination")),
        };
        Ok(Self { network, tokenizer })
    }

    /// The byte-BPE tokenizer associated with the loaded weights.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Largest supported session for this checkpoint, subject to the KV budget.
    pub fn context_limit(&self) -> usize {
        match &self.network {
            Network::Qwen3(model) => model.context_limit(),
            Network::Lfm3(model) => model.context_limit(),
            #[cfg(feature = "cuda")]
            Network::CudaLfm3(model) => model.context_limit(),
        }
    }

    /// Native accelerator allocation accounting, when using CUDA.
    pub fn device_memory(&self) -> Result<Option<DeviceMemory>> {
        match &self.network {
            #[cfg(feature = "cuda")]
            Network::CudaLfm3(net) => net.device().memory().map(Some),
            _ => Ok(None),
        }
    }

    /// Starts an empty, independent session with a fixed token capacity.
    pub fn session(&self, context: usize) -> Result<Session<'_>> {
        let forward = match &self.network {
            Network::Qwen3(net) => Forward::Qwen3(net, Box::new(net.workspace(context)?)),
            Network::Lfm3(net) => Forward::Lfm3(net, net.workspace(context)?),
            #[cfg(feature = "cuda")]
            Network::CudaLfm3(net) => Forward::CudaLfm3(net, Some(net.workspace(context)?)),
        };
        Ok(Session {
            forward,
            position: 0,
            context,
            failed: false,
            logits: vec![0.0; self.tokenizer.vocab_size()],
        })
    }

    /// Extends raw UTF-8 text with greedy tokens. The budget counts both prompt
    /// tokens and the requested continuation. End tokens are not returned.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        context: usize,
    ) -> Result<Generation> {
        let prompt = self.tokenizer.encode(prompt)?;
        self.generate_ids(&prompt, max_new_tokens, context, |_| {})
    }

    /// The same greedy path as `generate`, with pre-tokenized input and phase
    /// notifications for callers measuring the actual work.
    pub fn generate_ids(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        context: usize,
        mut observe: impl FnMut(GenerationEvent),
    ) -> Result<Generation> {
        if max_new_tokens == 0 {
            return Err(Error::invalid("maximum new tokens must be positive"));
        }
        if prompt.is_empty() {
            return Err(Error::invalid("empty tokenized prompt"));
        }
        if max_new_tokens > context.saturating_sub(prompt.len()) {
            return Err(Error::invalid(format!(
                "{} prompt tokens plus {max_new_tokens} new tokens exceed context {context}",
                prompt.len()
            )));
        }
        let mut session = self.session(context)?;
        observe(GenerationEvent::PrefillStarted);
        let selected = session.append(prompt, true)?;
        observe(GenerationEvent::PrefillFinished);
        let mut token = selected.unwrap_or_else(|| argmax(&session.logits));
        let mut tokens = Vec::with_capacity(max_new_tokens);
        let stopped_on_eos = loop {
            if self.tokenizer.is_stop(token) {
                break true;
            }
            tokens.push(token);
            observe(GenerationEvent::Token(token));
            if tokens.len() == max_new_tokens {
                break false;
            }
            token = session.step_token(token)?;
        };
        let text = self.tokenizer.decode(&tokens)?;
        Ok(Generation {
            tokens,
            text,
            stopped_on_eos,
        })
    }
}

impl Tokenizer {
    /// Reads a supported tokenizer and checks GGUF tensor framing without
    /// loading weight payloads. Raw text does not recognize control tokens.
    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Self> {
        let mut gguf = Gguf::open(path.as_ref())?;
        let architecture = Architecture::read(&gguf)?;
        read_tokenizer(&mut gguf, architecture)
    }
}

fn read_tokenizer(gguf: &mut Gguf, architecture: Architecture) -> Result<Tokenizer> {
    let (profile, pre) = match architecture {
        Architecture::Qwen3 => (Profile::Qwen2, "qwen2"),
        Architecture::Lfm3 => (Profile::Lfm2, "lfm2"),
    };
    if gguf.text("tokenizer.ggml.model")? != "gpt2" || gguf.text("tokenizer.ggml.pre")? != pre {
        return Err(Error::unsupported(format!(
            "expected GPT-2 byte BPE with pre-tokenizer {pre}"
        )));
    }
    if gguf.flag("tokenizer.ggml.add_bos_token")? || gguf.flag("tokenizer.ggml.add_eos_token")? {
        return Err(Error::unsupported("automatic BOS or EOS insertion"));
    }
    Tokenizer::new(
        profile,
        gguf.take_texts("tokenizer.ggml.tokens")?,
        gguf.take_i32s("tokenizer.ggml.token_type")?,
        gguf.take_texts("tokenizer.ggml.merges")?,
        gguf.u32("tokenizer.ggml.eos_token_id")?,
    )
}

/// Phase boundaries emitted by the shared greedy inference path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerationEvent {
    PrefillStarted,
    PrefillFinished,
    Token(u32),
}

/// Greedy continuation, excluding any end token and the original prompt.
#[derive(Debug)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub text: String,
    pub stopped_on_eos: bool,
}

enum Forward<'a> {
    Qwen3(&'a qwen3::Network, Box<qwen3::Workspace>),
    Lfm3(&'a lfm3::Network<Cpu>, Box<lfm3::Workspace<Cpu>>),
    #[cfg(feature = "cuda")]
    CudaLfm3(&'a lfm3::Network<Cuda>, Option<Box<lfm3::Workspace<Cuda>>>),
}

/// An incremental, single-sequence context.
pub struct Session<'a> {
    forward: Forward<'a>,
    context: usize,
    position: usize,
    failed: bool,
    logits: Vec<f32>,
}

impl Session<'_> {
    /// Appends a prefix, computing logits only after its last token.
    /// A bad input ID or capacity request does not consume any tokens. A
    /// failed evaluation invalidates the session's layer state.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.append(tokens, false)?;
        Ok(&self.logits)
    }

    fn append(&mut self, tokens: &[u32], greedy: bool) -> Result<Option<u32>> {
        self.check_state()?;
        let (&last, rest) = tokens
            .split_last()
            .ok_or_else(|| Error::invalid("empty tokenized prompt"))?;
        if tokens.len() > self.context - self.position {
            return Err(Error::invalid("prefix exceeds remaining session context"));
        }
        if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= self.logits.len()) {
            return Err(Error::invalid(format!(
                "token id {bad} is outside the vocabulary"
            )));
        }
        let result = match &mut self.forward {
            Forward::Lfm3(net, work) => {
                Some(net.evaluate(tokens, self.position, work, Some(&mut self.logits), greedy))
            }
            #[cfg(feature = "cuda")]
            Forward::CudaLfm3(net, work) => Some(net.evaluate(
                tokens,
                self.position,
                work.as_deref_mut().expect("live workspace"),
                Some(&mut self.logits),
                greedy,
            )),
            Forward::Qwen3(..) => None,
        };
        if let Some(result) = result {
            let selected = self.complete(result, true)?;
            self.position += tokens.len();
            return Ok(selected);
        }
        for &token in rest {
            self.advance(token, false, false)?;
        }
        self.advance(last, true, greedy)
    }

    /// Consumes one token and returns next-token logits in vocabulary order.
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        self.advance(token, true, false)?;
        Ok(&self.logits)
    }

    fn step_token(&mut self, token: u32) -> Result<u32> {
        let selected = self.advance(token, true, true)?;
        Ok(selected.unwrap_or_else(|| argmax(&self.logits)))
    }

    fn check_state(&self) -> Result<()> {
        if self.failed {
            return Err(Error::invalid(
                "session cannot be reused after a failed evaluation",
            ));
        }
        Ok(())
    }

    fn advance(&mut self, token: u32, compute_logits: bool, greedy: bool) -> Result<Option<u32>> {
        self.check_state()?;
        if token as usize >= self.logits.len() {
            return Err(Error::invalid(format!(
                "token id {token} is outside the vocabulary"
            )));
        }
        if self.position == self.context {
            return Err(Error::invalid("session context is full"));
        }
        let logits = compute_logits.then_some(self.logits.as_mut_slice());
        let result = match &mut self.forward {
            Forward::Qwen3(net, work) => {
                net.forward(token, self.position, work, logits);
                Ok(None)
            }
            Forward::Lfm3(net, work) => net.evaluate(
                std::slice::from_ref(&token),
                self.position,
                work,
                logits,
                greedy,
            ),
            #[cfg(feature = "cuda")]
            Forward::CudaLfm3(net, work) => net.evaluate(
                std::slice::from_ref(&token),
                self.position,
                work.as_deref_mut().expect("live workspace"),
                logits,
                greedy,
            ),
        };
        let selected = self.complete(result, compute_logits)?;
        self.position += 1;
        Ok(selected)
    }

    fn complete(&mut self, result: Result<Option<u32>>, check_logits: bool) -> Result<Option<u32>> {
        match result {
            Err(error) => {
                self.failed = true;
                Err(error)
            }
            Ok(Some(token)) if token as usize >= self.logits.len() => {
                self.failed = true;
                Err(Error::invalid("device produced an invalid token ID"))
            }
            Ok(None) if check_logits && self.logits.iter().any(|score| !score.is_finite()) => {
                self.failed = true;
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
            && let Forward::CudaLfm3(net, work) = &mut self.forward
            && let Some(work) = work.take()
        {
            net.recycle(work);
        }
    }
}

fn argmax(scores: &[f32]) -> u32 {
    let mut winner = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[winner] {
            winner = i;
        }
    }
    winner as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_ties_keep_the_lowest_id() {
        assert_eq!(argmax(&[-2.0, -1.0, -1.0, -5.0]), 1);
    }
}
