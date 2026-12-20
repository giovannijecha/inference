//! One text conversation over a loaded model and a persistent causal session.

use crate::{
    Error, Generation, GenerationOptions, Model, Result, Session, StreamEvent,
    prompt::template::ChatTemplate, runtime::generation::prepare,
};

mod turn;
use turn::Turn;
pub use turn::TurnPhase;

/// A token-native conversation. Completed turns stay in causal state unless
/// a template explicitly requests historical replay when stripping thinking.
pub struct Conversation<'a> {
    model: &'a Model,
    template: &'a ChatTemplate,
    session: Option<Session<'a>>,
    context: usize,
    initial: Vec<u32>,
    closing: Vec<u32>,
    history: Vec<u32>,
    turns: Vec<(String, String)>,
    active: Option<Turn>,
    pending_prefix: Option<usize>,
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
            turns: Vec::new(),
            active: None,
            pending_prefix: None,
        })
    }

    /// Exact committed transcript IDs, including framing and generated tokens.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Number of committed transcript tokens. In a valid idle conversation
    /// this equals the live session position. Rejected requests do not change it.
    pub fn position(&self) -> usize {
        self.history.len()
    }

    /// Committed prefix reused by the active turn after canonical framing.
    /// A replay that changes prior reasoning may reuse only part of history.
    pub fn turn_cached_tokens(&self) -> usize {
        self.active.as_ref().map_or(0, |turn| turn.cached_tokens())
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
        self.start_turn(history, user, options)?;
        loop {
            if let Some(result) = self.advance_turn(usize::MAX, &mut observe)? {
                return Ok(result);
            }
        }
    }

    /// Start a transient service request. Only a fresh session can import
    /// shared state. Framing and context validation precede the cache lookup.
    pub fn start_cached_turn(
        &mut self,
        history: &[(&str, &str)],
        user: &str,
        options: GenerationOptions,
    ) -> Result<()> {
        if !self.history.is_empty() {
            return Err(Error::invalid(
                "shared prefix requires a fresh conversation",
            ));
        }
        self.start_turn(history, user, options)?;
        self.active
            .as_mut()
            .expect("started turn")
            .share_prefix(self.model);
        Ok(())
    }

    /// Submit only the committed input prefix. This runs after reply delivery.
    pub fn flush_pending_disk_cache(&mut self) {
        if let Some(end) = self.pending_prefix.take()
            && let Some(prefix) = self.history.get(..end)
            && let Some(session) = self.session.as_mut()
            && let Err(err) = session.flush_to_disk(prefix)
        {
            eprintln!("inference: deferred disk prefix cache handoff failed: {err}");
        }
    }

    /// Validate and frame a new turn without evaluating any model state.
    /// Until the turn commits or is cancelled, no other turn may start.
    pub fn start_turn(
        &mut self,
        history: &[(&str, &str)],
        user: &str,
        options: GenerationOptions,
    ) -> Result<()> {
        if self.active.is_some() {
            return Err(Error::invalid("conversation already has an active turn"));
        }
        let tokenizer = self.model.tokenizer();
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| Error::invalid("conversation has no live session; reset it"))?;
        session.check_state()?;
        if !history.is_empty() && (!self.history.is_empty() || session.position() != 0) {
            return Err(Error::invalid(
                "text history requires a fresh empty conversation; reset it",
            ));
        }
        let replay = self.template.requires_replay()
            && self
                .turns
                .iter()
                .any(|(_, answer)| self.template.historical_assistant(answer) != answer);
        let available = if replay {
            self.context
        } else {
            session.remaining()
        };
        let mut prior = if self.template.requires_replay() {
            self.turns.clone()
        } else {
            Vec::new()
        };
        prior.extend(history.iter().map(|&(u, a)| (u.to_owned(), a.to_owned())));
        if self.template.requires_replay() {
            for (_, answer) in &mut prior {
                *answer = self.template.historical_assistant(answer).to_owned();
            }
        }
        let mut prompt = if self.history.is_empty() || replay {
            self.initial.clone()
        } else {
            Vec::new()
        };
        if self.history.is_empty() || replay {
            for (prior_user, prior_assistant) in &prior {
                append_bounded(
                    &mut prompt,
                    self.template.turn(tokenizer, prior_user)?,
                    available,
                )?;
                append_bounded(&mut prompt, tokenizer.encode(prior_assistant)?, available)?;
                append_bounded(&mut prompt, self.closing.clone(), available)?;
            }
        }
        append_bounded(&mut prompt, self.template.turn(tokenizer, user)?, available)?;
        let sampler = prepare(
            prompt.len(),
            options,
            available,
            self.closing.len(),
            tokenizer.vocab_size(),
        )?;
        self.model.check_sampler(&sampler)?;
        let cached = if replay {
            self.session = Some(self.model.session(self.context)?);
            0
        } else {
            self.history.len()
        };
        if replay {
            prompt.drain(..cached);
        }
        self.pending_prefix = None;
        self.active = Some(Turn::new(
            prompt,
            options.max_new_tokens,
            sampler,
            user.to_owned(),
            prior,
            replay,
            cached,
        ));
        Ok(())
    }

    /// Discards the transcript, retaining the loaded weights, capacity and
    /// system message. Healthy idle CUDA workspace storage can be recycled.
    pub fn reset(&mut self) -> Result<()> {
        self.active.take();
        self.session.take();
        self.pending_prefix = None;
        self.history.clear();
        self.turns.clear();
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
