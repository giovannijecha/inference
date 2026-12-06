//! Wire representations of native and Responses API generation events.

use std::{
    io,
    time::{SystemTime, UNIX_EPOCH},
};

use inference_core::{Generation, GenerationOptions, StopReason};
use inference_wire::json;

use super::{
    error::ApiError,
    frames::{Frame, Sink},
};

pub(super) struct ResponsesInfo {
    model: String,
    id: String,
    item_id: String,
    created_at: u64,
    options: GenerationOptions,
}

impl ResponsesInfo {
    pub(super) fn new(model: &str, serial: u64, options: GenerationOptions) -> Self {
        Self {
            model: model.to_owned(),
            id: format!("resp_{serial}"),
            item_id: format!("msg_{serial}"),
            created_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            options,
        }
    }

    fn part(text: &str) -> String {
        format!(
            "{{\"type\":\"output_text\",\"text\":{},\"annotations\":[],\"logprobs\":[]}}",
            json::quote(text)
        )
    }

    fn item(&self, status: &str, text: Option<&str>) -> String {
        let content = text.map(Self::part).unwrap_or_default();
        format!(
            "{{\"id\":\"{}\",\"type\":\"message\",\"status\":\"{status}\",\"role\":\"assistant\",\"content\":[{content}]}}",
            self.item_id
        )
    }

    fn object(
        &self,
        status: &str,
        generation: Option<&Generation>,
        error: Option<&ApiError>,
    ) -> String {
        let (output, usage, details) = if let Some(g) = generation {
            (
                self.item(status, Some(&g.text)),
                usage(g),
                if g.stop_reason == StopReason::TokenLimit {
                    r#"{"reason":"max_output_tokens"}"#
                } else {
                    "null"
                },
            )
        } else {
            (String::new(), "null".into(), "null")
        };
        let error = error.map(ApiError::object).unwrap_or_else(|| "null".into());
        format!(
            concat!(
                "{{\"id\":\"{}\",\"object\":\"response\",\"created_at\":{},\"model\":{},",
                "\"status\":\"{status}\",\"error\":{error},\"incomplete_details\":{details},\"output\":[{output}],",
                "\"usage\":{usage},\"store\":false,\"tools\":[],\"tool_choice\":\"none\",\"parallel_tool_calls\":false,",
                "\"max_output_tokens\":{},\"temperature\":{},\"top_p\":{},\"text\":{{\"format\":{{\"type\":\"text\"}}}}}}"
            ),
            self.id,
            self.created_at,
            json::quote(&self.model),
            self.options.max_new_tokens,
            self.options.sampling.temperature,
            self.options.sampling.top_p,
            status = status,
            error = error,
            details = details,
            output = output,
            usage = usage
        )
    }
}

fn usage(g: &Generation) -> String {
    format!(
        concat!(
            "{{\"input_tokens\":{},\"output_tokens\":{},\"total_tokens\":{},",
            "\"input_tokens_details\":{{\"cached_tokens\":0}},\"output_tokens_details\":{{\"reasoning_tokens\":0}}}}"
        ),
        g.input_tokens,
        g.tokens.len(),
        g.input_tokens + g.tokens.len()
    )
}

pub(super) fn native_session(
    id: &str,
    model: &str,
    capacity: usize,
    position: usize,
    valid: bool,
) -> String {
    format!(
        "{{\"id\":{},\"model\":{},\"context\":{capacity},\"position\":{position},\"remaining\":{},\"valid\":{valid}}}",
        json::quote(id),
        json::quote(model),
        capacity - position
    )
}

fn native_reply(
    id: &str,
    cached: usize,
    position: usize,
    capacity: usize,
    g: &Generation,
) -> String {
    let reason = match g.stop_reason {
        StopReason::EndOfSequence => "end_of_sequence",
        StopReason::TokenLimit => "token_limit",
    };
    format!(
        concat!(
            "{{\"session_id\":{},\"text\":{},\"token_ids\":{:?},\"input_tokens\":{},\"output_tokens\":{},",
            "\"cached_tokens\":{cached},\"position\":{position},\"remaining\":{},\"stop_reason\":\"{reason}\"}}"
        ),
        json::quote(id),
        json::quote(&g.text),
        g.tokens,
        g.input_tokens,
        g.tokens.len(),
        capacity - position,
        cached = cached,
        position = position,
        reason = reason
    )
}

pub(super) enum ReplyKind {
    Native {
        id: String,
        cached: usize,
        capacity: usize,
    },
    Responses(ResponsesInfo),
}

pub(super) struct Emitter<S: Sink> {
    sink: S,
    kind: ReplyKind,
    streaming: bool,
    started: bool,
    sequence: u64,
    queue_wait_us: Option<u64>,
}

impl<S: Sink> Emitter<S> {
    pub(super) fn new(sink: S, kind: ReplyKind, streaming: bool) -> Self {
        Self {
            sink,
            kind,
            streaming,
            started: false,
            sequence: 0,
            queue_wait_us: None,
        }
    }

    pub(super) fn set_queue_wait(&mut self, us: u64) {
        self.queue_wait_us = Some(us);
    }

    fn event(&mut self, name: &'static str, fields: &str) -> io::Result<()> {
        let seq = self.sequence;
        let body = format!("{{\"type\":\"{name}\",\"sequence_number\":{seq}{fields}}}");
        self.sink.send(Frame::Event { name, body })?;
        self.sequence += 1;
        Ok(())
    }

    pub(super) fn start(&mut self) -> io::Result<()> {
        if !self.streaming {
            return Ok(());
        }
        self.sink.send(Frame::Start {
            queue_wait_us: self.queue_wait_us,
        })?;
        self.started = true;
        match &self.kind {
            ReplyKind::Native { id, .. } => self.event(
                "session.started",
                &format!(",\"session_id\":{}", json::quote(id)),
            ),
            ReplyKind::Responses(info) => {
                let response = format!(",\"response\":{}", info.object("in_progress", None, None));
                let item = format!(
                    ",\"output_index\":0,\"item\":{}",
                    info.item("in_progress", None)
                );
                let part = format!(
                    ",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"part\":{}",
                    info.item_id,
                    ResponsesInfo::part("")
                );
                self.event("response.created", &response)?;
                self.event("response.in_progress", &response)?;
                self.event("response.output_item.added", &item)?;
                self.event("response.content_part.added", &part)
            }
        }
    }

    pub(super) fn text(&mut self, text: &str) -> io::Result<()> {
        if !self.streaming {
            return Ok(());
        }
        match &self.kind {
            ReplyKind::Native { .. } => self.event("text.delta", &format!(",\"delta\":{}", json::quote(text))),
            ReplyKind::Responses(info) => self.event("response.output_text.delta", &format!(",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"delta\":{},\"logprobs\":[]", info.item_id, json::quote(text))),
        }
    }

    pub(super) fn complete(&mut self, generation: &Generation, position: usize) -> io::Result<()> {
        match &self.kind {
            ReplyKind::Native {
                id,
                cached,
                capacity,
            } => {
                let body = native_reply(id, *cached, position, *capacity, generation);
                if self.streaming {
                    self.event("session.completed", &format!(",\"result\":{body}"))?;
                } else {
                    return self.sink.send(Frame::Json {
                        status: 200,
                        body,
                        queue_wait_us: self.queue_wait_us,
                    });
                }
            }
            ReplyKind::Responses(info) => {
                let status = if generation.stop_reason == StopReason::TokenLimit {
                    "incomplete"
                } else {
                    "completed"
                };
                let response = info.object(status, Some(generation), None);
                if !self.streaming {
                    return self.sink.send(Frame::Json {
                        status: 200,
                        body: response,
                        queue_wait_us: self.queue_wait_us,
                    });
                }
                let done = format!(
                    ",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"text\":{},\"logprobs\":[]",
                    info.item_id,
                    json::quote(&generation.text)
                );
                let part = format!(
                    ",\"item_id\":\"{}\",\"output_index\":0,\"content_index\":0,\"part\":{}",
                    info.item_id,
                    ResponsesInfo::part(&generation.text)
                );
                let item = format!(
                    ",\"output_index\":0,\"item\":{}",
                    info.item(status, Some(&generation.text))
                );
                self.event("response.output_text.done", &done)?;
                self.event("response.content_part.done", &part)?;
                self.event("response.output_item.done", &item)?;
                self.event(
                    if status == "completed" {
                        "response.completed"
                    } else {
                        "response.incomplete"
                    },
                    &format!(",\"response\":{response}"),
                )?;
            }
        }
        self.sink.send(Frame::Finish)
    }

    pub(super) fn fail(&mut self, error: ApiError) -> io::Result<()> {
        if !self.started {
            return self.sink.send(Frame::json(error.status, error.json()));
        }
        match &self.kind {
            ReplyKind::Native { .. } => {
                self.event("session.failed", &format!(",\"error\":{}", error.object()))?
            }
            ReplyKind::Responses(info) => self.event(
                "response.failed",
                &format!(
                    ",\"response\":{}",
                    info.object("failed", None, Some(&error))
                ),
            )?,
        }
        self.sink.send(Frame::Finish)
    }
}
