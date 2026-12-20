//! Shared execution, resumable job state, and OpenAI wire serialization (JSON
//! and SSE) for `POST /v1/chat/completions` in both serial and concurrent modes.

use std::{
    io,
    net::TcpStream,
    time::{SystemTime, UNIX_EPOCH},
};

use inference_engine::json;
use inference_engine::{
    CompiledSchema, ConstrainedTurn, Generation, JsonConstraint, Model, StopReason, StreamEvent,
    WorkspaceMemory,
    tools::{ToolDefinition, format_chat_prompt_with_prefix, parse_assistant_output},
};

use super::wire::{format_completion_json, format_sse_chunk, format_sse_usage_chunk};
use crate::api::messages::emit::MessagesState;
use crate::{
    ModelView,
    chat_completions::{ChatCompletionRequest, ResponseFormat},
    connection::KeepAliveSink,
    error::{ApiError, Result},
    frames::{Frame, Sink},
};

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum ChatProtocol {
    OpenAi,
    Messages,
}

/// Metadata and rendering options for one `/v1/chat/completions` response.
pub(crate) struct ChatMeta {
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model_id: String,
    pub(crate) profile: &'static str,
    pub(crate) tools: Vec<ToolDefinition>,
    pub(crate) is_json_constrained: bool,
    pub(crate) streaming: bool,
    pub(crate) include_usage: bool,
    pub(crate) protocol: ChatProtocol,
    pub(crate) input_tokens: usize,
}

/// Prepared resumable `/v1/chat/completions` job with reserved workspace memory.
pub(crate) struct ChatJob<'a> {
    pub(crate) turn: ConstrainedTurn<'a>,
    pub(crate) reservation: WorkspaceMemory,
    pub(crate) meta: ChatMeta,
}

pub(crate) fn prepare_input(
    model: &Model,
    req: &ChatCompletionRequest,
) -> Result<(Vec<u32>, usize, Option<JsonConstraint>)> {
    let constrained = matches!(
        req.response_format,
        ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. }
    );
    let (prompt_ids, prefix_boundary) = format_chat_prompt_with_prefix(
        model,
        &req.messages,
        &req.tools,
        &req.tool_choice,
        !constrained && req.enable_thinking,
    )?;
    let constraint = match &req.response_format {
        ResponseFormat::Text => None,
        ResponseFormat::JsonObject => Some(JsonConstraint::new(
            CompiledSchema::any_json_object(),
            model.tokenizer(),
        )?),
        ResponseFormat::JsonSchema { schema } => {
            Some(JsonConstraint::new(schema.clone(), model.tokenizer())?)
        }
    };
    Ok((prompt_ids, prefix_boundary, constraint))
}

/// Prepares a `/v1/chat/completions` job: reserves workspace budget, formats
/// the chat prompt, compiles any JSON Schema constraint, and opens a resumable
/// `ConstrainedTurn`.
pub(crate) fn prepare_chat_job<'a>(
    server: &mut ModelView<'a, '_>,
    req: ChatCompletionRequest,
) -> Result<ChatJob<'a>> {
    let serial = server.next_serial()?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let is_json_constrained = matches!(
        req.response_format,
        ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. }
    );
    let (prompt_ids, prefix_boundary, constraint) = prepare_input(server.model, &req)?;
    let input_tokens = prompt_ids.len();
    let reservation = server.state.budget.reserve(
        &server.config.model_id,
        server.model,
        server.config.context,
    )?;
    let turn = match server.model.start_constrained_turn(
        prompt_ids,
        req.options,
        server.config.context,
        constraint,
        req.stop,
    ) {
        Ok(turn) => turn.with_prefix_hint(prefix_boundary),
        Err(err) => {
            server
                .state
                .budget
                .release(&server.config.model_id, reservation);
            return Err(err.into());
        }
    };
    Ok(ChatJob {
        turn,
        reservation,
        meta: ChatMeta {
            id: format!("chatcmpl-{serial}"),
            created,
            model_id: server.config.model_id.clone(),
            profile: server.model.profile().name(),
            tools: req.tools,
            is_json_constrained,
            streaming: req.stream,
            include_usage: req.include_usage,
            protocol: ChatProtocol::OpenAi,
            input_tokens,
        },
    })
}

/// Sink-abstracted OpenAI `/v1/chat/completions` JSON / SSE emitter shared by
/// serial and concurrent execution paths.
pub(crate) struct ChatEmitter<S: Sink> {
    sink: S,
    meta: ChatMeta,
    started: bool,
    queue_wait_us: Option<u64>,
    messages: MessagesState,
}

impl<S: Sink> ChatEmitter<S> {
    pub(crate) fn new(sink: S, meta: ChatMeta) -> Self {
        Self {
            sink,
            meta,
            started: false,
            queue_wait_us: None,
            messages: MessagesState::default(),
        }
    }

    pub(crate) fn set_queue_wait(&mut self, us: u64) {
        self.queue_wait_us = Some(us);
    }

    fn live_text_stream(&self) -> bool {
        self.meta.streaming && self.meta.tools.is_empty()
    }

    fn ensure_started(&mut self) -> io::Result<()> {
        if self.meta.protocol == ChatProtocol::Messages {
            return self
                .messages
                .start(&mut self.sink, &self.meta, self.queue_wait_us);
        }
        if self.started {
            return Ok(());
        }
        self.sink.send(Frame::Start {
            profile: Some(self.meta.profile),
            queue_wait_us: self.queue_wait_us,
        })?;
        let role_chunk = format_sse_chunk(
            &self.meta.id,
            self.meta.created,
            &self.meta.model_id,
            self.meta.profile,
            r#"{"role":"assistant","content":""}"#,
            None,
            None,
        );
        self.sink.send(Frame::Event {
            name: None,
            body: role_chunk,
        })?;
        self.started = true;
        Ok(())
    }

    pub(crate) fn text(&mut self, chunk: &str) -> io::Result<()> {
        if self.meta.protocol == ChatProtocol::Messages {
            return self
                .messages
                .text(&mut self.sink, &self.meta, self.queue_wait_us, chunk);
        }
        if !self.live_text_stream() || chunk.is_empty() {
            return Ok(());
        }
        self.ensure_started()?;
        let delta = format!(r#"{{"content":{}}}"#, json::quote(chunk));
        let frame = format_sse_chunk(
            &self.meta.id,
            self.meta.created,
            &self.meta.model_id,
            self.meta.profile,
            &delta,
            None,
            None,
        );
        self.sink.send(Frame::Event {
            name: None,
            body: frame,
        })
    }

    pub(crate) fn complete(&mut self, output: &Generation) -> io::Result<()> {
        if self.meta.protocol == ChatProtocol::Messages {
            return self
                .messages
                .complete(&mut self.sink, &self.meta, self.queue_wait_us, output);
        }
        if !self.meta.streaming {
            let body = format_completion_json(
                &self.meta.id,
                self.meta.created,
                &self.meta.model_id,
                self.meta.profile,
                output,
                &self.meta.tools,
                self.meta.is_json_constrained,
            );
            return self.sink.send(Frame::Json {
                status: 200,
                body,
                profile: Some(self.meta.profile),
                queue_wait_us: self.queue_wait_us,
            });
        }
        self.ensure_started()?;
        let parsed = if self.meta.is_json_constrained {
            inference_engine::tools::ParsedAssistantOutput {
                content: output.text.clone(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            }
        } else {
            parse_assistant_output(&output.text, &self.meta.tools)
        };
        if !self.live_text_stream() {
            if let Some(ref reasoning) = parsed.reasoning_content {
                let delta = format!(r#"{{"reasoning_content":{}}}"#, json::quote(reasoning));
                let frame = format_sse_chunk(
                    &self.meta.id,
                    self.meta.created,
                    &self.meta.model_id,
                    self.meta.profile,
                    &delta,
                    None,
                    None,
                );
                self.sink.send(Frame::Event {
                    name: None,
                    body: frame,
                })?;
            }
            if !parsed.content.is_empty() {
                let delta = format!(r#"{{"content":{}}}"#, json::quote(&parsed.content));
                let frame = format_sse_chunk(
                    &self.meta.id,
                    self.meta.created,
                    &self.meta.model_id,
                    self.meta.profile,
                    &delta,
                    None,
                    None,
                );
                self.sink.send(Frame::Event {
                    name: None,
                    body: frame,
                })?;
            }
            for (idx, tc) in parsed.tool_calls.iter().enumerate() {
                let delta = format!(
                    r#"{{"tool_calls":[{{"index":{idx},"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}]}}"#,
                    json::quote(&tc.id),
                    json::quote(&tc.name),
                    json::quote(&tc.arguments_json),
                );
                let frame = format_sse_chunk(
                    &self.meta.id,
                    self.meta.created,
                    &self.meta.model_id,
                    self.meta.profile,
                    &delta,
                    None,
                    None,
                );
                self.sink.send(Frame::Event {
                    name: None,
                    body: frame,
                })?;
            }
        }
        let finish_reason = if !parsed.tool_calls.is_empty() {
            "tool_calls"
        } else if output.stop_reason == StopReason::TokenLimit {
            "length"
        } else {
            "stop"
        };
        let final_chunk = format_sse_chunk(
            &self.meta.id,
            self.meta.created,
            &self.meta.model_id,
            self.meta.profile,
            "{}",
            Some(finish_reason),
            None,
        );
        self.sink.send(Frame::Event {
            name: None,
            body: final_chunk,
        })?;
        if self.meta.include_usage {
            let usage_chunk = format_sse_usage_chunk(
                &self.meta.id,
                self.meta.created,
                &self.meta.model_id,
                self.meta.profile,
                output.input_tokens,
                output.cached_tokens,
                output.tokens.len(),
            );
            self.sink.send(Frame::Event {
                name: None,
                body: usage_chunk,
            })?;
        }
        self.sink.send(Frame::Event {
            name: None,
            body: "[DONE]".to_owned(),
        })?;
        self.sink.send(Frame::Finish)
    }

    pub(crate) fn fail(&mut self, error: ApiError) -> io::Result<()> {
        if self.meta.protocol == ChatProtocol::Messages {
            return self.messages.fail(&mut self.sink, &self.meta, error);
        }
        if !self.started {
            return self.sink.send(Frame::json_profiled(
                error.status,
                error.json(),
                self.meta.profile,
            ));
        }
        self.sink.send(Frame::Finish)
    }
}

/// Runs a prepared `ChatJob` synchronously on one connection (serial fast path).
pub(crate) fn execute_chat_job(
    server: &mut ModelView<'_, '_>,
    mut job: ChatJob<'_>,
    stream: &mut TcpStream,
    keep_alive: bool,
) -> io::Result<()> {
    let mut emitter = ChatEmitter::new(
        KeepAliveSink::new(stream, keep_alive && !job.meta.streaming),
        job.meta,
    );
    let started = std::time::Instant::now();
    let written = drive_turn(&mut job.turn, &mut emitter, usize::MAX, |g| {
        server.record(g, started.elapsed())
    });
    drop(job.turn);
    server
        .state
        .budget
        .release(&server.config.model_id, job.reservation);
    written
}

pub(crate) fn drive_turn<S: Sink>(
    turn: &mut ConstrainedTurn<'_>,
    emitter: &mut ChatEmitter<S>,
    quantum: usize,
    record: impl FnOnce(&Generation),
) -> io::Result<()> {
    let result = loop {
        match turn.advance(quantum, |event| {
            if let StreamEvent::Text(chunk) = event {
                emitter.text(chunk)?;
            }
            Ok(())
        }) {
            Ok(None) => (),
            other => break other,
        }
    };
    match result {
        Ok(Some(generation)) => {
            record(&generation);
            emitter.complete(&generation)
        }
        Err(err) => emitter.fail(err.into()),
        Ok(None) => unreachable!("serial chat completion finished"),
    }
}
