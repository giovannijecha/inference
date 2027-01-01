//! Shared greedy and sampled generation over an incremental session.

use crate::{
    DecodeMode, DecodeStep, Error, Model, Result, SamplingOptions, Session, Tokenizer,
    execution::sampling::Sampler, runtime::stream::Utf8Stream,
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
    /// Prompt tokens satisfied from the Radix prefix cache (`0` on cold prefill).
    pub cached_tokens: usize,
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
        self.check_sampler(&sampler)?;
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
        self.check_sampler(&sampler)?;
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

    /// Generates from pre-framed token IDs with optional JSON Schema
    /// constrained decoding and caller-specified text stop sequences.
    pub fn generate_ids_constrained(
        &self,
        prompt: &[u32],
        options: GenerationOptions,
        context: usize,
        constraint: Option<crate::JsonConstraint>,
        stop_sequences: &[String],
        mut observe: impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Generation> {
        let mut turn = self.start_constrained_turn(
            prompt.to_vec(),
            options,
            context,
            constraint,
            stop_sequences.to_vec(),
        )?;
        loop {
            if let Some(generation) = turn.advance(usize::MAX, &mut observe)? {
                return Ok(generation);
            }
        }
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

pub(crate) struct TokenCursor {
    tokens: Vec<u32>,
    stop_reason: Option<StopReason>,
    budget: usize,
    sampler: Sampler,
}

impl TokenCursor {
    pub(crate) fn new(budget: usize, sampler: Sampler) -> Self {
        Self {
            tokens: Vec::with_capacity(budget),
            stop_reason: None,
            budget,
            sampler,
        }
    }

    pub(crate) fn select(
        &mut self,
        session: &mut Session<'_>,
        tokens: &[u32],
        tokenizer: &Tokenizer,
    ) -> Result<u32> {
        session.set_speculation_budget(self.budget.saturating_sub(self.tokens.len()));
        session.select_with_tokenizer(tokens, &mut self.sampler, tokenizer)
    }

    pub(crate) fn decode_mode(&mut self) -> DecodeMode {
        if self.sampler.is_greedy() {
            DecodeMode::Greedy
        } else {
            let draw = self.sampler.draw_unit();
            DecodeMode::Sampled(self.sampler.options(), draw)
        }
    }

    pub(crate) fn read_decoded(&mut self, step: &DecodeStep<'_, '_>) -> Result<u32> {
        match step.mode() {
            DecodeMode::Greedy => step
                .selected()
                .ok_or_else(|| Error::invalid("missing greedy cohort result")),
            DecodeMode::Sampled(_, draw) => {
                if let Some(id) = step.selected() {
                    Ok(id)
                } else {
                    self.sampler.sample_with_draw(
                        step.scores()
                            .ok_or_else(|| Error::invalid("missing cohort logits"))?,
                        draw,
                    )
                }
            }
            DecodeMode::Logits => self.sampler.sample(
                step.scores()
                    .ok_or_else(|| Error::invalid("missing cohort logits"))?,
            ),
        }
    }

    pub(crate) fn pending(&self) -> Option<u32> {
        self.stop_reason
            .is_none()
            .then(|| self.tokens.last().copied())
            .flatten()
    }

    pub(crate) fn accept(
        &mut self,
        tokenizer: &Tokenizer,
        token: u32,
        mut observe: impl FnMut(GenerationEvent) -> Result<()>,
    ) -> Result<()> {
        debug_assert!(self.stop_reason.is_none());
        if tokenizer.is_stop(token) {
            self.stop_reason = Some(StopReason::EndOfSequence);
        } else {
            self.tokens.push(token);
            observe(GenerationEvent::Token(token))?;
            if self.tokens.len() == self.budget {
                // A stateful turn retains the final emitted but unevaluated
                // token with its closing frame before it commits history.
                self.stop_reason = Some(StopReason::TokenLimit);
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self, input_tokens: usize, text: String) -> Generation {
        Generation {
            input_tokens,
            cached_tokens: 0,
            tokens: self.tokens,
            text,
            stop_reason: self.stop_reason.expect("completed token generation"),
        }
    }
}

fn generate_tokens(
    session: &mut Session<'_>,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    max_new_tokens: usize,
    sampler: Sampler,
    mut observe: impl FnMut(GenerationEvent) -> Result<()>,
) -> Result<TokenCursor> {
    let mut cursor = TokenCursor::new(max_new_tokens, sampler);
    observe(GenerationEvent::PrefillStarted)?;
    let token = cursor.select(session, prompt, tokenizer)?;
    observe(GenerationEvent::PrefillFinished)?;
    cursor.accept(tokenizer, token, &mut observe)?;
    while let Some(pending) = cursor.pending() {
        let token = cursor.select(session, std::slice::from_ref(&pending), tokenizer)?;
        cursor.accept(tokenizer, token, &mut observe)?;
    }
    Ok(cursor)
}

pub(crate) fn stream_event(
    tokenizer: &Tokenizer,
    decoder: &mut Utf8Stream,
    event: GenerationEvent,
    plain_chat: bool,
    observe: &mut impl FnMut(StreamEvent<'_>) -> Result<()>,
) -> Result<()> {
    if let GenerationEvent::Token(id) = event {
        let bytes = tokenizer.token_bytes(id)?;
        if plain_chat && bytes.is_none() {
            return Err(Error::unsupported(format!(
                "plain chat cannot emit non-text token id {id}"
            )));
        }
        observe(StreamEvent::Generation(event))?;
        if let Some(bytes) = bytes {
            let chunk = decoder.push(bytes);
            if !chunk.is_empty() {
                observe(StreamEvent::Text(chunk))?;
            }
        }
    } else {
        observe(StreamEvent::Generation(event))?;
    }
    Ok(())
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
        |event| stream_event(tokenizer, &mut decoder, event, false, &mut observe),
    )?;
    let tail = decoder.finish();
    if !tail.is_empty() {
        observe(StreamEvent::Text(tail))?;
    }
    Ok(output.finish(prompt.len(), decoder.into_text()))
}
