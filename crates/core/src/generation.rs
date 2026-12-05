//! Shared greedy and sampled generation over an incremental session.

use crate::{
    Error, Model, Result, SamplingOptions, Session, Tokenizer, sampling::Sampler,
    stream::Utf8Stream,
};

/// Per-generation output budget and sampling policy. The seed initializes a
/// new sampler for each request or conversation turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerationOptions {
    pub max_new_tokens: usize,
    pub sampling: SamplingOptions,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            sampling: SamplingOptions::default(),
        }
    }
}

/// Why generation finished. End tokens are not included in the emitted IDs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    EndOfSequence,
    TokenLimit,
}

/// Phase and ID notifications, including the device's fast greedy path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerationEvent {
    PrefillStarted,
    PrefillFinished,
    Token(u32),
}

/// Streaming augments the phase/ID notifications with valid UTF-8 chunks.
/// Chunks can span multiple IDs and concatenate to `Generation::text`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamEvent<'a> {
    Generation(GenerationEvent),
    Text(&'a str),
}

/// A continuation, excluding the input, framing and any generated stop ID.
#[derive(Debug)]
pub struct Generation {
    /// Input tokens evaluated by this request, excluding cached history.
    pub input_tokens: usize,
    pub tokens: Vec<u32>,
    pub text: String,
    pub stop_reason: StopReason,
}

impl Model {
    /// Raw greedy continuation, without a conversational template.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        context: usize,
    ) -> Result<Generation> {
        self.generate_with(
            prompt,
            GenerationOptions {
                max_new_tokens,
                ..Default::default()
            },
            context,
        )
    }

    /// Raw continuation with an explicit sampling policy.
    pub fn generate_with(
        &self,
        prompt: &str,
        options: GenerationOptions,
        context: usize,
    ) -> Result<Generation> {
        let prompt = self.tokenizer().encode(prompt)?;
        self.generate_ids_with(&prompt, options, context, |_| {})
    }

    /// Raw greedy continuation from token IDs, with measured phase events.
    pub fn generate_ids(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        context: usize,
        observe: impl FnMut(GenerationEvent),
    ) -> Result<Generation> {
        self.generate_ids_with(
            prompt,
            GenerationOptions {
                max_new_tokens,
                ..Default::default()
            },
            context,
            observe,
        )
    }

    /// Raw generation from token IDs. The same loop drives streaming and chat.
    pub fn generate_ids_with(
        &self,
        prompt: &[u32],
        options: GenerationOptions,
        context: usize,
        mut observe: impl FnMut(GenerationEvent),
    ) -> Result<Generation> {
        let tokenizer = self.tokenizer();
        let sampler = prepare(prompt.len(), options, context, 0, tokenizer.vocab_size())?;
        let mut session = self.session(context)?;
        let output = generate_tokens(
            &mut session,
            tokenizer,
            prompt,
            options.max_new_tokens,
            sampler,
            |event| {
                observe(event);
                Ok(())
            },
        )?;
        let text = tokenizer.decode(&output.tokens)?;
        Ok(output.finish(prompt.len(), text))
    }

    /// Streams a raw continuation. Returning an error from the observer stops
    /// evaluation and discards this one-shot session.
    pub fn generate_stream(
        &self,
        prompt: &str,
        options: GenerationOptions,
        context: usize,
        observe: impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Generation> {
        let tokenizer = self.tokenizer();
        let prompt = tokenizer.encode(prompt)?;
        let sampler = prepare(prompt.len(), options, context, 0, tokenizer.vocab_size())?;
        let mut session = self.session(context)?;
        stream_generation(
            &mut session,
            tokenizer,
            &prompt,
            options.max_new_tokens,
            sampler,
            observe,
        )
    }
}

/// Validates all caller-controlled generation settings before changing state.
/// A conversation reserves its closing frame in addition to the output budget.
pub(crate) fn prepare(
    input: usize,
    options: GenerationOptions,
    remaining: usize,
    reserved: usize,
    vocab: usize,
) -> Result<Sampler> {
    if options.max_new_tokens == 0 {
        return Err(Error::invalid("maximum new tokens must be positive"));
    }
    if input == 0 {
        return Err(Error::invalid("empty tokenized prompt"));
    }
    if input
        .checked_add(options.max_new_tokens)
        .and_then(|n| n.checked_add(reserved))
        .is_none_or(|n| n > remaining)
    {
        return Err(Error::invalid(format!(
            "{input} prompt tokens plus {} new tokens and {reserved} closing tokens exceed context ({remaining} tokens remain)",
            options.max_new_tokens
        )));
    }
    Sampler::new(options.sampling, vocab)
}

struct TokenGeneration {
    tokens: Vec<u32>,
    stop_reason: StopReason,
}

impl TokenGeneration {
    fn finish(self, input_tokens: usize, text: String) -> Generation {
        Generation {
            input_tokens,
            tokens: self.tokens,
            text,
            stop_reason: self.stop_reason,
        }
    }
}

fn generate_tokens(
    session: &mut Session<'_>,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    max_new_tokens: usize,
    mut sampler: Sampler,
    mut observe: impl FnMut(GenerationEvent) -> Result<()>,
) -> Result<TokenGeneration> {
    observe(GenerationEvent::PrefillStarted)?;
    let mut token = session.select(prompt, &mut sampler)?;
    observe(GenerationEvent::PrefillFinished)?;
    let mut tokens = Vec::with_capacity(max_new_tokens);
    let stop_reason = loop {
        if tokenizer.is_stop(token) {
            break StopReason::EndOfSequence;
        }
        tokens.push(token);
        observe(GenerationEvent::Token(token))?;
        if tokens.len() == max_new_tokens {
            // One-shot callers need no extra evaluation of the final ID.
            // Stateful callers retain it with the closing frame afterwards.
            break StopReason::TokenLimit;
        }
        token = session.select(std::slice::from_ref(&token), &mut sampler)?;
    };
    Ok(TokenGeneration {
        tokens,
        stop_reason,
    })
}

pub(crate) fn stream_generation(
    session: &mut Session<'_>,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    max_new_tokens: usize,
    sampler: Sampler,
    mut observe: impl FnMut(StreamEvent<'_>) -> Result<()>,
) -> Result<Generation> {
    let mut decoder = Utf8Stream::default();
    let output = generate_tokens(
        session,
        tokenizer,
        prompt,
        max_new_tokens,
        sampler,
        |event| {
            observe(StreamEvent::Generation(event))?;
            if let GenerationEvent::Token(id) = event
                && let Some(bytes) = tokenizer.token_bytes(id)?
            {
                let chunk = decoder.push(bytes);
                if !chunk.is_empty() {
                    observe(StreamEvent::Text(chunk))?;
                }
            }
            Ok(())
        },
    )?;
    let tail = decoder.finish();
    if !tail.is_empty() {
        observe(StreamEvent::Text(tail))?;
    }
    Ok(output.finish(prompt.len(), decoder.into_text()))
}
