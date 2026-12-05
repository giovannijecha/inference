//! One text conversation over a loaded model and a persistent causal session.

use crate::{
    Error, Generation, GenerationEvent, GenerationOptions, Model, Result, Session, StopReason,
    StreamEvent,
    chat_template::ChatTemplate,
    generation::{prepare, stream_generation},
};

/// A token-native conversation. Completed turns, including their generated IDs
/// and closing frames, stay in the same KV and convolution state. No history
/// is silently truncated or re-tokenized.
pub struct Conversation<'a> {
    model: &'a Model,
    template: &'a ChatTemplate,
    session: Option<Session<'a>>,
    context: usize,
    initial: Vec<u32>,
    closing: Vec<u32>,
    history: Vec<u32>,
}

impl Model {
    /// Starts an empty conversation with an optional text system message.
    /// Only verified text chat profiles are accepted.
    pub fn conversation(&self, context: usize, system: Option<&str>) -> Result<Conversation<'_>> {
        let template = self.chat_template()?;
        Conversation::new(self, template, context, system)
    }
}

impl<'a> Conversation<'a> {
    fn new(
        model: &'a Model,
        template: &'a ChatTemplate,
        context: usize,
        system: Option<&str>,
    ) -> Result<Self> {
        let initial = template.initial(model.tokenizer(), system)?;
        let closing = template.finish(model.tokenizer())?;
        if initial
            .len()
            .checked_add(closing.len())
            .is_none_or(|n| n >= context)
        {
            return Err(Error::invalid(
                "system and closing frames leave no conversation context",
            ));
        }
        Ok(Self {
            model,
            template,
            session: Some(model.session(context)?),
            context,
            initial,
            closing,
            history: Vec::new(),
        })
    }

    /// Exact committed transcript IDs, including framing and generated tokens.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Number of committed transcript tokens. In a valid conversation this
    /// equals the live session position. Rejected requests do not change it.
    pub fn position(&self) -> usize {
        self.history.len()
    }

    pub fn capacity(&self) -> usize {
        self.context
    }

    pub fn remaining(&self) -> usize {
        self.context - self.position()
    }

    /// Whether this conversation can accept another reply without a reset.
    pub fn is_valid(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|session| session.check_state().is_ok())
    }

    /// Streams a response using only the new input suffix. The requested output
    /// and closing frame must fit before evaluation starts. On evaluation or
    /// observer failure, reset explicitly before using this conversation again.
    pub fn reply(
        &mut self,
        user: &str,
        options: GenerationOptions,
        observe: impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Generation> {
        self.reply_with_history(&[], user, options, observe)
    }

    /// Replays complete prior plain-text user/assistant turns into a fresh
    /// conversation, then streams one reply. The supplied text is encoded once
    /// before evaluation; subsequent replies reuse its committed token IDs.
    /// A nonempty history requires an empty conversation. On evaluation or
    /// observer failure, reset explicitly before using it again.
    pub fn reply_with_history(
        &mut self,
        history: &[(&str, &str)],
        user: &str,
        options: GenerationOptions,
        mut observe: impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Generation> {
        let tokenizer = self.model.tokenizer();
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| Error::invalid("conversation has no live session; reset it"))?;
        session.check_state()?;
        if !history.is_empty() && (!self.history.is_empty() || session.position() != 0) {
            return Err(Error::invalid(
                "text history requires a fresh empty conversation; reset it",
            ));
        }
        let mut prompt = if self.history.is_empty() {
            self.initial.clone()
        } else {
            Vec::new()
        };
        for &(prior_user, prior_assistant) in history {
            append_bounded(
                &mut prompt,
                self.template.turn(tokenizer, prior_user)?,
                session.remaining(),
            )?;
            append_bounded(
                &mut prompt,
                tokenizer.encode(prior_assistant)?,
                session.remaining(),
            )?;
            append_bounded(&mut prompt, self.closing.clone(), session.remaining())?;
        }
        append_bounded(
            &mut prompt,
            self.template.turn(tokenizer, user)?,
            session.remaining(),
        )?;
        let sampler = prepare(
            prompt.len(),
            options,
            session.remaining(),
            self.closing.len(),
            tokenizer.vocab_size(),
        )?;
        let result = match stream_generation(
            session,
            tokenizer,
            &prompt,
            options.max_new_tokens,
            sampler,
            |event| {
                if let StreamEvent::Generation(GenerationEvent::Token(id)) = event
                    && tokenizer.token_bytes(id)?.is_none()
                {
                    return Err(Error::unsupported(format!(
                        "plain chat cannot emit non-text token id {id}"
                    )));
                }
                observe(event)
            },
        ) {
            Ok(result) => result,
            Err(error) => {
                session.invalidate();
                return Err(error);
            }
        };

        // The token-limit path has one emitted ID not yet evaluated. Include
        // it before the canonical end-of-turn marker, even on a capped reply.
        let mut tail = Vec::with_capacity(self.closing.len() + 1);
        if result.stop_reason == StopReason::TokenLimit {
            tail.push(*result.tokens.last().expect("positive token budget"));
        }
        tail.extend_from_slice(&self.closing);
        if let Err(error) = session.retain(&tail) {
            session.invalidate();
            return Err(error);
        }
        self.history.extend(prompt);
        self.history.extend_from_slice(&result.tokens);
        self.history.extend_from_slice(&self.closing);
        debug_assert_eq!(self.history.len(), session.position());
        Ok(result)
    }

    /// Discards the transcript, retaining the loaded weights, capacity and
    /// system message. Healthy idle CUDA workspace storage can be recycled.
    pub fn reset(&mut self) -> Result<()> {
        self.session.take();
        self.history.clear();
        self.session = Some(self.model.session(self.context)?);
        Ok(())
    }
}

fn append_bounded(prompt: &mut Vec<u32>, piece: Vec<u32>, limit: usize) -> Result<()> {
    if prompt
        .len()
        .checked_add(piece.len())
        .is_none_or(|len| len > limit)
    {
        return Err(Error::invalid(
            "text history exceeds remaining session context",
        ));
    }
    prompt.extend(piece);
    Ok(())
}

#[cfg(test)]
mod tests;
