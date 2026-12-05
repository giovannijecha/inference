//! Model loading, checked sessions and deterministic greedy continuation.

use std::path::Path;

use crate::{CpuKernel, Error, Result, Tokenizer, gguf::Gguf, lfm3, qwen3, tokenizer::Profile};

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
    Lfm3(lfm3::Network),
}

/// A loaded single-file checkpoint. Sessions share its immutable weights.
pub struct Model {
    network: Network,
    tokenizer: Tokenizer,
    tile_size: Option<usize>,
    partial_tiles: bool,
}

impl Model {
    /// Loads a supported local GGUF v3 checkpoint with the scalar reference.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_kernel(path, CpuKernel::Scalar)
    }

    /// Loads a supported checkpoint with an explicit CPU projection kernel.
    pub fn load_with_kernel(path: impl AsRef<Path>, kernel: CpuKernel) -> Result<Self> {
        if !kernel.is_available() {
            return Err(Error::unsupported(format!(
                "CPU kernel {kernel:?} on this CPU"
            )));
        }
        let mut gguf = Gguf::open(path.as_ref())?;
        gguf.set_kernel(kernel);
        let architecture = Architecture::read(&gguf)?;
        let tile_size = kernel.tile_size();
        if tile_size.is_some() && !matches!(architecture, Architecture::Lfm3) {
            return Err(Error::unsupported(
                "tiled CPU prefill is only verified for LFM3",
            ));
        }
        let tokenizer = read_tokenizer(&mut gguf, architecture)?;
        let vocab = tokenizer.vocab_size();
        let network = match architecture {
            Architecture::Qwen3 => Network::Qwen3(qwen3::Network::load(gguf, vocab)?),
            Architecture::Lfm3 => Network::Lfm3(lfm3::Network::load(gguf, vocab)?),
        };
        Ok(Self {
            network,
            tokenizer,
            tile_size,
            partial_tiles: kernel.partial_tiles(),
        })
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
        }
    }

    /// Starts an empty, independent session with a fixed token capacity.
    pub fn session(&self, context: usize) -> Result<Session<'_>> {
        let forward = match &self.network {
            Network::Qwen3(net) => Forward::Qwen3(net, Box::new(net.workspace(context)?)),
            Network::Lfm3(net) => {
                let size = self
                    .tile_size
                    .map(|size| {
                        if self.partial_tiles {
                            size.min(context)
                        } else {
                            size
                        }
                    })
                    .filter(|&size| (2..=context).contains(&size));
                Forward::Lfm3(
                    net,
                    Box::new(net.workspace(context, size, self.partial_tiles)?),
                )
            }
        };
        Ok(Session {
            forward,
            position: 0,
            context,
            failed_tile: false,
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
        session.prefill(prompt)?;
        observe(GenerationEvent::PrefillFinished);
        let mut tokens = Vec::with_capacity(max_new_tokens);
        let stopped_on_eos = loop {
            let token = argmax(&session.logits);
            if self.tokenizer.is_stop(token) {
                break true;
            }
            tokens.push(token);
            observe(GenerationEvent::Token(token));
            if tokens.len() == max_new_tokens {
                break false;
            }
            session.step(token)?;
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
    Lfm3(&'a lfm3::Network, Box<lfm3::Workspace>),
}

/// An incremental, single-sequence CPU context.
pub struct Session<'a> {
    forward: Forward<'a>,
    context: usize,
    position: usize,
    failed_tile: bool,
    logits: Vec<f32>,
}

impl Session<'_> {
    /// Appends a prefix, computing logits only after its last token.
    /// A bad input ID or capacity request does not consume any tokens. A
    /// non-finite result in tiled mode invalidates the session's layer state.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.check_tile_state()?;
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
        if let Forward::Lfm3(net, work) = &mut self.forward
            && work.tile_min().is_some_and(|size| tokens.len() >= size)
        {
            net.prefill_tiles(tokens, self.position, work, &mut self.logits);
            if self.logits.iter().any(|score| !score.is_finite()) {
                self.failed_tile = true;
                return Err(Error::invalid("model produced non-finite logits"));
            }
            self.position += tokens.len();
            return Ok(&self.logits);
        }
        for &token in rest {
            self.advance(token, false)?;
        }
        self.step(last)
    }

    /// Consumes one token and returns next-token logits in vocabulary order.
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        self.advance(token, true)?;
        Ok(&self.logits)
    }

    fn check_tile_state(&self) -> Result<()> {
        if self.failed_tile {
            return Err(Error::invalid(
                "session cannot be reused after a failed tiled prefill",
            ));
        }
        Ok(())
    }

    fn advance(&mut self, token: u32, compute_logits: bool) -> Result<()> {
        self.check_tile_state()?;
        if token as usize >= self.logits.len() {
            return Err(Error::invalid(format!(
                "token id {token} is outside the vocabulary"
            )));
        }
        if self.position == self.context {
            return Err(Error::invalid("session context is full"));
        }
        let logits = compute_logits.then_some(self.logits.as_mut_slice());
        match &mut self.forward {
            Forward::Qwen3(net, work) => net.forward(token, self.position, work, logits),
            Forward::Lfm3(net, work) => net.forward(token, self.position, work, logits),
        }
        if compute_logits && self.logits.iter().any(|score| !score.is_finite()) {
            return Err(Error::invalid("model produced non-finite logits"));
        }
        self.position += 1;
        Ok(())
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
