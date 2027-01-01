//! Resumable text generation with an atomic committed transcript.

use super::Conversation;
use crate::{
    DecodeStep, Error, Generation, GenerationEvent, Model, Result, StopReason, StreamEvent,
    Tokenizer,
    execution::sampling::Sampler,
    runtime::generation::{TokenCursor, stream_event},
    runtime::stream::Utf8Stream,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TurnPhase {
    Prefill,
    Decode,
    Commit,
}

pub(super) struct Turn {
    prompt: Vec<u32>,
    user: String,
    prior: Vec<(String, String)>,
    replace_history: bool,
    cached_tokens: usize,
    evaluated: usize,
    shared: Option<Vec<usize>>,
    cursor: TokenCursor,
    decoder: Utf8Stream,
}

impl Turn {
    pub(super) fn new(
        prompt: Vec<u32>,
        budget: usize,
        sampler: Sampler,
        user: String,
        prior: Vec<(String, String)>,
        replace_history: bool,
        cached_tokens: usize,
    ) -> Self {
        Self {
            prompt,
            user,
            prior,
            replace_history,
            cached_tokens,
            evaluated: 0,
            shared: None,
            cursor: TokenCursor::new(budget, sampler),
            decoder: Utf8Stream::default(),
        }
    }

    pub(super) fn share_prefix(&mut self, model: &Model) {
        self.shared = Some(model.prefix_checkpoints(self.prompt.len()));
    }

    fn phase(&self) -> TurnPhase {
        if self.evaluated < self.prompt.len() {
            TurnPhase::Prefill
        } else if self.cursor.pending().is_some() {
            TurnPhase::Decode
        } else {
            TurnPhase::Commit
        }
    }

    pub(super) fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    fn accept(
        &mut self,
        tokenizer: &Tokenizer,
        token: u32,
        observe: &mut impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        let decoder = &mut self.decoder;
        self.cursor.accept(tokenizer, token, |event| {
            stream_event(tokenizer, decoder, event, true, observe)
        })
    }
}

impl<'a> Conversation<'a> {
    /// Current uncommitted work, if the conversation is generating a reply.
    pub fn turn_phase(&self) -> Option<TurnPhase> {
        self.active.as_ref().map(Turn::phase)
    }

    /// Native maximum causal tile; a scheduler can yield after this work.
    pub fn prefill_quantum(&self) -> usize {
        self.session
            .as_ref()
            .map_or(1, |session| session.prefill_quantum())
    }

    /// Cancel a turn whose state/output may be partial. A retained
    /// conversation requires explicit reset before another turn.
    pub fn cancel_turn(&mut self) {
        if self.active.take().is_some()
            && let Some(session) = self.session.as_mut()
        {
            session.invalidate();
        }
    }

    pub(crate) fn belongs_to(&self, model: &Model) -> bool {
        std::ptr::eq(self.model, model)
    }

    pub(crate) fn decode_parts(
        &mut self,
    ) -> (
        &mut crate::Session<'a>,
        u32,
        crate::DecodeMode,
        &mut TokenCursor,
    ) {
        let session = self.session.as_mut().expect("active live session");
        let cursor = &mut self.active.as_mut().expect("active turn").cursor;
        let token = cursor.pending().expect("ready for decode");
        let mode = cursor.decode_mode();
        (session, token, mode, cursor)
    }

    pub(crate) fn accept_decoded(
        &mut self,
        token: u32,
        observe: &mut impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        let tokenizer = self.model.tokenizer();
        self.active
            .as_mut()
            .expect("active turn")
            .accept(tokenizer, token, observe)
    }

    /// Perform one prefill quantum, decode step, or closing-frame commit.
    /// The result appears only after the entire transcript has committed.
    pub fn advance_turn(
        &mut self,
        prefill_limit: usize,
        mut observe: impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Option<Generation>> {
        if prefill_limit == 0 || self.active.is_none() {
            return Err(Error::invalid(
                "advance requires an active turn and positive prefill budget",
            ));
        }
        let result = self.advance_inner(prefill_limit, &mut observe);
        if result.is_err() {
            self.active.take();
            if let Some(session) = self.session.as_mut() {
                session.invalidate();
            }
        }
        result
    }

    fn advance_inner(
        &mut self,
        prefill_limit: usize,
        observe: &mut impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Option<Generation>> {
        let phase = self.active.as_ref().expect("active turn").phase();
        let tokenizer = self.model.tokenizer();
        let session = self.session.as_mut().expect("active live session");
        let turn = self.active.as_mut().expect("active turn");
        match phase {
            TurnPhase::Prefill => {
                if turn.evaluated == 0 {
                    observe(StreamEvent::Generation(GenerationEvent::PrefillStarted))?;
                    if turn.shared.is_some() {
                        let hit = session.prefill_cached(&turn.prompt)?;
                        turn.evaluated = hit;
                        turn.cached_tokens = hit;
                    }
                }
                if let Some(points) = turn.shared.as_deref()
                    && session.retain_checkpoint(
                        &turn.prompt,
                        points,
                        &mut turn.evaluated,
                        prefill_limit,
                        &mut self.pending_prefix,
                    )?
                {
                    return Ok(None);
                }
                let count = (turn.prompt.len() - turn.evaluated).min(prefill_limit);
                let end = turn.evaluated + count;
                let tokens = &turn.prompt[turn.evaluated..end];
                if end == turn.prompt.len() {
                    let token = turn.cursor.select(session, tokens, tokenizer)?;
                    turn.evaluated = end;
                    observe(StreamEvent::Generation(GenerationEvent::PrefillFinished))?;
                    turn.accept(tokenizer, token, observe)?;
                } else {
                    session.retain(tokens)?;
                    turn.evaluated = end;
                }
                Ok(None)
            }
            TurnPhase::Decode => {
                let token = turn.cursor.pending().expect("decode pending token");
                let selected =
                    turn.cursor
                        .select(session, std::slice::from_ref(&token), tokenizer)?;
                turn.accept(tokenizer, selected, observe)?;
                Ok(None)
            }
            TurnPhase::Commit => {
                let Turn {
                    prompt,
                    user,
                    prior,
                    replace_history,
                    shared,
                    cached_tokens,
                    cursor,
                    mut decoder,
                    ..
                } = self.active.take().expect("active turn");
                let tail = decoder.finish();
                if !tail.is_empty() {
                    observe(StreamEvent::Text(tail))?;
                }
                let hit = if shared.is_some() { cached_tokens } else { 0 };
                let mut result = cursor.finish(prompt.len() - hit, decoder.into_text());
                result.cached_tokens = hit;
                let mut closing = Vec::with_capacity(self.closing.len() + 1);
                if result.stop_reason == StopReason::TokenLimit {
                    closing.push(*result.tokens.last().expect("positive token budget"));
                }
                closing.extend_from_slice(&self.closing);
                session.retain(&closing)?;
                if replace_history {
                    self.history.truncate(cached_tokens);
                }
                self.history.extend(prompt);
                self.history.extend_from_slice(&result.tokens);
                self.history.extend_from_slice(&self.closing);
                if self.template.requires_replay() {
                    self.turns = prior;
                    self.turns.push((user, result.text.clone()));
                }
                debug_assert_eq!(self.history.len(), session.position());
                Ok(Some(result))
            }
        }
    }
}

impl Model {
    /// Advance independent conversations by a single decode evaluation.
    /// A device failure invalidates the uncertain cohort. A sampler or
    /// observer failure after successful compute invalidates only its lane.
    pub fn decode_turn_batch(
        &self,
        conversations: &mut [&mut Conversation<'_>],
        mut observe: impl FnMut(usize, StreamEvent<'_>) -> Result<()>,
    ) -> Result<Vec<Result<()>>> {
        if conversations.is_empty()
            || conversations.len() > self.max_decode_batch()
            || conversations.iter().any(|conversation| {
                !std::ptr::eq(self, conversation.model)
                    || conversation.turn_phase() != Some(TurnPhase::Decode)
            })
        {
            return Err(Error::invalid(
                "cohort requires owned conversations ready for decode",
            ));
        }
        let selected = (|| {
            let mut steps = Vec::with_capacity(conversations.len());
            let mut cursors = Vec::with_capacity(conversations.len());
            for conversation in conversations.iter_mut() {
                let session = conversation.session.as_mut().expect("active live session");
                let cursor = &mut conversation.active.as_mut().expect("active turn").cursor;
                let token = cursor.pending().expect("ready for decode");
                steps.push(DecodeStep::new(session, token, cursor.decode_mode()));
                cursors.push(cursor);
            }
            self.decode_batch(&mut steps)?;
            Ok(steps
                .iter()
                .zip(cursors)
                .map(|(step, cursor)| cursor.read_decoded(step))
                .collect::<Vec<_>>())
        })();
        let selected = match selected {
            Ok(selected) => selected,
            Err(error) => {
                for conversation in conversations.iter_mut() {
                    conversation.cancel_turn();
                }
                return Err(error);
            }
        };
        let mut results = Vec::with_capacity(selected.len());
        for (lane, (conversation, token)) in conversations.iter_mut().zip(selected).enumerate() {
            let result = token.and_then(|token| {
                conversation.active.as_mut().expect("active turn").accept(
                    self.tokenizer(),
                    token,
                    &mut |event| observe(lane, event),
                )
            });
            if result.is_err() {
                conversation.cancel_turn();
            }
            results.push(result);
        }
        Ok(results)
    }
}
