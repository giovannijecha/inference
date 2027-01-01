//! Resumable, chunked-prefill and batch-decodable turn for constrained
//! `/v1/chat/completions` generation, with automatic Radix prefix caching and
//! unified mixed-lane batching alongside `Conversation`.

use crate::{
    Conversation, DecodeMode, DecodeStep, Error, Generation, GenerationEvent, GenerationOptions,
    JsonConstraint, Model, Result, Session, StopReason, StreamEvent, TurnPhase,
    execution::sampling::Sampler,
    kv::BLOCK_TOKENS,
    runtime::{generation::prepare, stream::Utf8Stream},
};

/// Resumable constrained generation turn supporting chunked prefill, automatic
/// Radix prefix caching, stop sequences, JSON Schema constraints, and GPU
/// continuous-batching decode.
pub struct ConstrainedTurn<'a> {
    pub(super) model: &'a Model,
    pub(super) session: Session<'a>,
    pub(super) prompt: Vec<u32>,
    pub(super) cached_tokens: usize,
    pub(super) evaluated: usize,
    pub(super) checkpoints: Vec<usize>,
    pub(super) pending_disk_save: Option<usize>,
    pub(super) prefill_started: bool,
    pub(super) constraint: Option<JsonConstraint>,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    pub(super) sampler: Sampler,
    budget: usize,
    pending: Option<u32>,
    tokens: Vec<u32>,
    stop_reason: Option<StopReason>,
    decoder: Utf8Stream,
    pending_text: String,
    full_text: String,
    emitted_any: bool,
}

impl<'a> ConstrainedTurn<'a> {
    /// Registers a caller-supplied shared prefix boundary (e.g., end of system
    /// prompt and prior conversation turns) so the Radix prefix cache saves a
    /// synchronized KV/recurrent checkpoint at the block boundary right before
    /// the final message diverges (skipped for tiny `< 64`-token prefixes).
    pub fn with_prefix_hint(mut self, prefix_tokens: usize) -> Self {
        let hint = (prefix_tokens / BLOCK_TOKENS) * BLOCK_TOKENS;
        if hint >= 64 && hint < self.prompt.len() && !self.checkpoints.contains(&hint) {
            self.checkpoints.push(hint);
            self.checkpoints.sort_unstable();
        }
        self
    }

    /// Current scheduling phase of this turn.
    pub fn turn_phase(&self) -> TurnPhase {
        if self.evaluated < self.prompt.len() {
            TurnPhase::Prefill
        } else if self.pending.is_some() {
            TurnPhase::Decode
        } else {
            TurnPhase::Commit
        }
    }

    /// Native maximum prefill tile size for chunked prefill scheduling.
    pub fn prefill_quantum(&self) -> usize {
        self.session.prefill_quantum()
    }

    /// Whether any output text or token has been emitted to the caller yet.
    /// A turn with `false` can be preempted cleanly back to the pending queue.
    pub fn has_emitted_output(&self) -> bool {
        self.emitted_any
    }

    /// Invalidates the underlying session so partial state cannot be reused.
    pub fn cancel(&mut self) {
        self.pending = None;
        self.pending_disk_save = None;
        self.session.invalidate();
    }

    /// Cancels any deferred post-response SSD prefix save for this turn
    /// (e.g., while other concurrent lanes are actively decoding).
    pub fn skip_pending_disk_cache(&mut self) {
        self.pending_disk_save = None;
    }

    /// Submits any deferred SSD prefix save to the background writer thread.
    /// Runs only after prefill and token generation have completed so it never
    /// blocks TTFT or token streaming.
    pub fn flush_pending_disk_cache(&mut self) {
        let Some(end) = self.pending_disk_save.take() else {
            return;
        };
        if let Err(err) = self.session.flush_to_disk(&self.prompt[..end]) {
            eprintln!("inference: deferred disk prefix cache handoff failed: {err}");
        }
    }

    /// Advances one prefill chunk, one decode token, or final commit.
    pub fn advance(
        &mut self,
        prefill_limit: usize,
        mut observe: impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Option<Generation>> {
        if prefill_limit == 0 {
            return Err(Error::invalid("prefill limit must be positive"));
        }
        let result = self.advance_inner(prefill_limit, &mut observe);
        if result.is_err() {
            self.cancel();
        }
        result
    }

    fn advance_inner(
        &mut self,
        prefill_limit: usize,
        observe: &mut impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<Option<Generation>> {
        let tokenizer = self.model.tokenizer();
        match self.turn_phase() {
            TurnPhase::Prefill => {
                if !self.prefill_started {
                    self.prefill_started = true;
                    observe(StreamEvent::Generation(GenerationEvent::PrefillStarted))?;
                    self.session.observe_speculation_prompt(&self.prompt);
                    let hit = self.session.prefill_cached(&self.prompt)?;
                    self.cached_tokens = hit;
                    self.evaluated = hit;
                }
                if self.session.retain_checkpoint(
                    &self.prompt,
                    &self.checkpoints,
                    &mut self.evaluated,
                    prefill_limit,
                    &mut self.pending_disk_save,
                )? {
                    return Ok(None);
                }
                let end = self
                    .evaluated
                    .saturating_add(prefill_limit)
                    .min(self.prompt.len());
                if end == self.prompt.len() {
                    let token = self.session.select_constrained(
                        &self.prompt[self.evaluated..end],
                        &mut self.sampler,
                        self.constraint.as_ref(),
                        tokenizer,
                    )?;
                    self.evaluated = end;
                    observe(StreamEvent::Generation(GenerationEvent::PrefillFinished))?;
                    self.accept_token(token, observe)?;
                } else {
                    self.session.retain(&self.prompt[self.evaluated..end])?;
                    self.evaluated = end;
                }
                Ok(None)
            }
            TurnPhase::Decode => {
                let prev = self.pending.take().expect("decode pending token");
                self.session
                    .set_speculation_budget(self.budget.saturating_sub(self.tokens.len()));
                let token = self.session.select_constrained(
                    std::slice::from_ref(&prev),
                    &mut self.sampler,
                    self.constraint.as_ref(),
                    tokenizer,
                )?;
                self.accept_token(token, observe)?;
                Ok(None)
            }
            TurnPhase::Commit => {
                let tail = self.decoder.finish();
                if !tail.is_empty() {
                    self.pending_text.push_str(tail);
                }
                if !self.pending_text.is_empty() {
                    let cut = find_earliest_stop(&self.pending_text, &self.stop_sequences)
                        .unwrap_or(self.pending_text.len());
                    if cut > 0 {
                        let safe = self.pending_text[..cut].to_owned();
                        self.full_text.push_str(&safe);
                        self.emitted_any = true;
                        observe(StreamEvent::Text(&safe))?;
                    }
                    self.pending_text.clear();
                }
                Ok(Some(Generation {
                    input_tokens: self.prompt.len(),
                    cached_tokens: self.cached_tokens,
                    tokens: std::mem::take(&mut self.tokens),
                    text: std::mem::take(&mut self.full_text),
                    stop_reason: self.stop_reason.unwrap_or(StopReason::EndOfSequence),
                }))
            }
        }
    }

    pub(super) fn decode_mode(&mut self) -> DecodeMode {
        if self.constraint.is_some() {
            DecodeMode::Logits
        } else if self.sampler.is_greedy() {
            DecodeMode::Greedy
        } else {
            let draw = self.sampler.draw_unit();
            DecodeMode::Sampled(self.sampler.options(), draw)
        }
    }

    pub(super) fn accept_token(
        &mut self,
        token: u32,
        observe: &mut impl FnMut(StreamEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        let tokenizer = self.model.tokenizer();
        if tokenizer.is_stop(token) {
            self.stop_reason = Some(StopReason::EndOfSequence);
            self.pending = None;
            return Ok(());
        }
        if let Some(grammar) = self.constraint.as_mut() {
            grammar.advance_token(token, tokenizer)?;
        }
        self.tokens.push(token);
        self.emitted_any = true;
        observe(StreamEvent::Generation(GenerationEvent::Token(token)))?;
        if let Some(bytes) = tokenizer.token_bytes(token)? {
            let chunk = self.decoder.push(bytes);
            if !chunk.is_empty() {
                self.pending_text.push_str(chunk);
                if let Some(cut) = find_earliest_stop(&self.pending_text, &self.stop_sequences) {
                    if cut > 0 {
                        let before = self.pending_text[..cut].to_owned();
                        self.full_text.push_str(&before);
                        observe(StreamEvent::Text(&before))?;
                    }
                    self.pending_text.clear();
                    self.stop_reason = Some(StopReason::EndOfSequence);
                    self.pending = None;
                    return Ok(());
                }
                let keep = self.max_stop_len.saturating_sub(1);
                if self.pending_text.len() > keep {
                    let mut split = self.pending_text.len() - keep;
                    while split > 0 && !self.pending_text.is_char_boundary(split) {
                        split -= 1;
                    }
                    if split > 0 {
                        let safe = self.pending_text[..split].to_owned();
                        self.full_text.push_str(&safe);
                        observe(StreamEvent::Text(&safe))?;
                        self.pending_text.drain(..split);
                    }
                }
            }
        }
        if self.tokens.len() == self.budget {
            self.stop_reason = Some(StopReason::TokenLimit);
            self.pending = None;
        } else {
            self.pending = Some(token);
        }
        Ok(())
    }
}

impl Drop for ConstrainedTurn<'_> {
    fn drop(&mut self) {
        self.flush_pending_disk_cache();
    }
}

/// Continuous batching for conversations and constrained turns in one decode call.
pub enum BatchLane<'a, 'b> {
    Conversation(&'b mut Conversation<'a>),
    Constrained(&'b mut ConstrainedTurn<'a>),
}

impl Model {
    pub(super) fn prefix_checkpoints(&self, length: usize) -> Vec<usize> {
        let save_boundary = ((length.saturating_sub(1)) / BLOCK_TOKENS) * BLOCK_TOKENS;
        let mut checkpoints = Vec::with_capacity(2);
        // Only split prefill to save a full-prompt checkpoint when long enough
        // to benefit multi-turn prefix reuse; short prompts finish in one pass.
        if save_boundary >= 128 {
            checkpoints.push(save_boundary);
            if self.has_disk_cache() {
                super::disk_prefix::periodic_disk_checkpoints(save_boundary, &mut checkpoints);
            }
        }

        checkpoints
    }

    /// Opens a resumable constrained generation turn for `/v1/chat/completions`.
    pub fn start_constrained_turn(
        &self,
        prompt: Vec<u32>,
        options: GenerationOptions,
        context: usize,
        constraint: Option<JsonConstraint>,
        stop_sequences: Vec<String>,
    ) -> Result<ConstrainedTurn<'_>> {
        let tokenizer = self.tokenizer();
        let sampler = prepare(prompt.len(), options, context, 0, tokenizer.vocab_size())?;
        self.check_sampler(&sampler)?;
        let session = self.session(context)?;
        let checkpoints = self.prefix_checkpoints(prompt.len());
        let max_stop_len = stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .map(String::len)
            .max()
            .unwrap_or(0);
        Ok(ConstrainedTurn {
            model: self,
            session,
            prompt,
            cached_tokens: 0,
            evaluated: 0,
            checkpoints,
            pending_disk_save: None,
            prefill_started: false,
            constraint,
            stop_sequences,
            max_stop_len,
            sampler,
            budget: options.max_new_tokens,
            pending: None,
            tokens: Vec::with_capacity(options.max_new_tokens),
            stop_reason: None,
            decoder: Utf8Stream::default(),
            pending_text: String::new(),
            full_text: String::new(),
            emitted_any: false,
        })
    }

    /// Advances a heterogeneous cohort of `Conversation` and `ConstrainedTurn`
    /// lanes by one decode step in a single shared `decode_batch` forward pass.
    pub fn decode_mixed_batch(
        &self,
        lanes: &mut [BatchLane<'_, '_>],
        mut observe: impl FnMut(usize, StreamEvent<'_>) -> Result<()>,
    ) -> Result<Vec<Result<()>>> {
        if lanes.is_empty() || lanes.len() > self.max_decode_batch() {
            return Err(Error::invalid(
                "mixed cohort size outside device batch limit",
            ));
        }
        for lane in lanes.iter() {
            let valid = match lane {
                BatchLane::Conversation(c) => {
                    c.belongs_to(self) && c.turn_phase() == Some(TurnPhase::Decode)
                }
                BatchLane::Constrained(t) => {
                    std::ptr::eq(self, t.model) && t.turn_phase() == TurnPhase::Decode
                }
            };
            if !valid {
                return Err(Error::invalid("mixed cohort requires decode-ready lanes"));
            }
        }
        enum LaneToken {
            Conv(Result<u32>),
            Constrained(Result<u32>),
        }
        let tokens: Result<Vec<LaneToken>> = (|| {
            let mut steps = Vec::with_capacity(lanes.len());
            let mut decoders: Vec<LaneDecode<'_>> = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                match lane {
                    BatchLane::Conversation(c) => {
                        let (session, token, mode, cursor) = c.decode_parts();
                        steps.push(DecodeStep::new(session, token, mode));
                        decoders.push(LaneDecode::Conv(cursor));
                    }
                    BatchLane::Constrained(t) => {
                        let token = t.pending.take().expect("ready for decode");
                        let mode = t.decode_mode();
                        steps.push(DecodeStep::new(&mut t.session, token, mode));
                        decoders.push(LaneDecode::Constrained {
                            model: t.model,
                            constraint: t.constraint.as_ref(),
                            sampler: &mut t.sampler,
                        });
                    }
                }
            }
            self.decode_batch(&mut steps)?;
            Ok(steps
                .iter_mut()
                .zip(decoders)
                .map(|(step, dec)| match dec {
                    LaneDecode::Conv(cursor) => LaneToken::Conv(cursor.read_decoded(step)),
                    LaneDecode::Constrained {
                        model,
                        constraint,
                        sampler,
                    } => LaneToken::Constrained(read_constrained_step(
                        model, constraint, sampler, step,
                    )),
                })
                .collect())
        })();
        let tokens = match tokens {
            Ok(tokens) => tokens,
            Err(error) => {
                for lane in lanes.iter_mut() {
                    match lane {
                        BatchLane::Conversation(c) => c.cancel_turn(),
                        BatchLane::Constrained(t) => t.cancel(),
                    }
                }
                return Err(error);
            }
        };
        let mut results = Vec::with_capacity(tokens.len());
        for (idx, (lane, tok)) in lanes.iter_mut().zip(tokens).enumerate() {
            let res = match (lane, tok) {
                (BatchLane::Conversation(c), LaneToken::Conv(tok)) => {
                    let r = tok.and_then(|t| c.accept_decoded(t, &mut |ev| observe(idx, ev)));
                    if r.is_err() {
                        c.cancel_turn();
                    }
                    r
                }
                (BatchLane::Constrained(t), LaneToken::Constrained(tok)) => {
                    let r = tok.and_then(|tk| t.accept_token(tk, &mut |ev| observe(idx, ev)));
                    if r.is_err() {
                        t.cancel();
                    }
                    r
                }
                _ => unreachable!("matched lane variants"),
            };
            results.push(res);
        }
        Ok(results)
    }
}

enum LaneDecode<'a> {
    Conv(&'a mut crate::runtime::generation::TokenCursor),
    Constrained {
        model: &'a Model,
        constraint: Option<&'a JsonConstraint>,
        sampler: &'a mut Sampler,
    },
}

fn read_constrained_step(
    model: &Model,
    constraint: Option<&JsonConstraint>,
    sampler: &mut Sampler,
    step: &mut DecodeStep<'_, '_>,
) -> Result<u32> {
    if let Some(grammar) = constraint {
        let logits = step
            .scores_mut()
            .ok_or_else(|| Error::invalid("missing logits for constrained batch lane"))?;
        grammar.apply_mask(logits, model.tokenizer())?;
        return sampler.sample_masked(logits);
    }
    match step.mode() {
        DecodeMode::Greedy => step
            .selected()
            .ok_or_else(|| Error::invalid("missing greedy cohort result")),
        DecodeMode::Sampled(_, draw) => {
            if let Some(id) = step.selected() {
                Ok(id)
            } else {
                sampler.sample_with_draw(
                    step.scores()
                        .ok_or_else(|| Error::invalid("missing cohort logits"))?,
                    draw,
                )
            }
        }
        DecodeMode::Logits => sampler.sample(
            step.scores()
                .ok_or_else(|| Error::invalid("missing cohort logits"))?,
        ),
    }
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}
