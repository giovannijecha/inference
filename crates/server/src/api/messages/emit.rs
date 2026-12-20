//! Anthropic Messages JSON and named SSE events over the shared chat lane.

use std::io;

use inference_engine::{
    Generation, StopReason, json,
    tools::{ToolCall, parse_assistant_output},
};

use crate::{
    api::chat::execute::ChatMeta,
    error::ApiError,
    frames::{Frame, Sink},
};

#[derive(Default)]
pub(crate) struct MessagesState {
    started: bool,
    text_open: bool,
}

impl MessagesState {
    pub(crate) fn start<S: Sink>(
        &mut self,
        sink: &mut S,
        meta: &ChatMeta,
        queue_wait_us: Option<u64>,
    ) -> io::Result<()> {
        if self.started {
            return Ok(());
        }
        sink.send(Frame::Start {
            profile: Some(meta.profile),
            queue_wait_us,
        })?;
        event(
            sink,
            "message_start",
            format!(
                r#"{{"type":"message_start","message":{{"id":{},"type":"message","role":"assistant","content":[],"model":{},"stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{},"output_tokens":0}}}}}}"#,
                json::quote(&meta.id),
                json::quote(&meta.model_id),
                meta.input_tokens,
            ),
        )?;
        self.started = true;
        Ok(())
    }

    pub(crate) fn text<S: Sink>(
        &mut self,
        sink: &mut S,
        meta: &ChatMeta,
        queue_wait_us: Option<u64>,
        chunk: &str,
    ) -> io::Result<()> {
        if !meta.streaming || !meta.tools.is_empty() || chunk.is_empty() {
            return Ok(());
        }
        self.start(sink, meta, queue_wait_us)?;
        if !self.text_open {
            event(sink, "content_block_start", r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#.to_owned())?;
            self.text_open = true;
        }
        event(
            sink,
            "content_block_delta",
            format!(
                r#"{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":{}}}}}"#,
                json::quote(chunk),
            ),
        )
    }

    pub(crate) fn complete<S: Sink>(
        &mut self,
        sink: &mut S,
        meta: &ChatMeta,
        queue_wait_us: Option<u64>,
        output: &Generation,
    ) -> io::Result<()> {
        let parsed = if meta.tools.is_empty() {
            inference_engine::tools::ParsedAssistantOutput {
                content: output.text.clone(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            }
        } else {
            parse_assistant_output(&output.text, &meta.tools)
        };
        let content = if meta.tools.is_empty() {
            &output.text
        } else {
            &parsed.content
        };
        let stop_reason = if !parsed.tool_calls.is_empty() {
            "tool_use"
        } else if output.stop_reason == StopReason::TokenLimit {
            "max_tokens"
        } else {
            "end_turn"
        };
        // Constrained turns include cached tokens in the full prompt count.
        let input_tokens = output.input_tokens;
        let output_tokens = output.tokens.len();
        let tool_blocks: Vec<_> = parsed
            .tool_calls
            .iter()
            .enumerate()
            .map(|(index, call)| tool_block(call, meta, index))
            .collect::<io::Result<_>>()?;
        if !meta.streaming {
            let mut blocks = Vec::new();
            if !content.is_empty() {
                blocks.push(format!(
                    r#"{{"type":"text","text":{}}}"#,
                    json::quote(content)
                ));
            }
            blocks.extend(tool_blocks);
            let body = format!(
                r#"{{"id":{},"type":"message","role":"assistant","content":[{}],"model":{},"stop_reason":"{stop_reason}","stop_sequence":null,"usage":{{"input_tokens":{input_tokens},"output_tokens":{output_tokens}}}}}"#,
                json::quote(&meta.id),
                blocks.join(","),
                json::quote(&meta.model_id),
            );
            return sink.send(Frame::Json {
                status: 200,
                body,
                profile: Some(meta.profile),
                queue_wait_us,
            });
        }
        self.start(sink, meta, queue_wait_us)?;
        if self.text_open {
            event(
                sink,
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#.to_owned(),
            )?;
        } else if !content.is_empty() {
            event(sink, "content_block_start", r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#.to_owned())?;
            event(
                sink,
                "content_block_delta",
                format!(
                    r#"{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":{}}}}}"#,
                    json::quote(content),
                ),
            )?;
            event(
                sink,
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#.to_owned(),
            )?;
        }
        let offset = usize::from(self.text_open || !content.is_empty());
        for (index, call) in parsed.tool_calls.iter().enumerate() {
            let block_index = index + offset;
            let id = tool_id(meta, index);
            event(
                sink,
                "content_block_start",
                format!(
                    r#"{{"type":"content_block_start","index":{block_index},"content_block":{{"type":"tool_use","id":{},"name":{},"input":{{}}}}}}"#,
                    json::quote(&id),
                    json::quote(&call.name),
                ),
            )?;
            event(
                sink,
                "content_block_delta",
                format!(
                    r#"{{"type":"content_block_delta","index":{block_index},"delta":{{"type":"input_json_delta","partial_json":{}}}}}"#,
                    json::quote(&call.arguments_json),
                ),
            )?;
            event(
                sink,
                "content_block_stop",
                format!(r#"{{"type":"content_block_stop","index":{block_index}}}"#,),
            )?;
        }
        event(
            sink,
            "message_delta",
            format!(
                r#"{{"type":"message_delta","delta":{{"stop_reason":"{stop_reason}","stop_sequence":null}},"usage":{{"output_tokens":{output_tokens}}}}}"#,
            ),
        )?;
        event(
            sink,
            "message_stop",
            r#"{"type":"message_stop"}"#.to_owned(),
        )?;
        sink.send(Frame::Finish)
    }

    pub(crate) fn fail<S: Sink>(
        &mut self,
        sink: &mut S,
        meta: &ChatMeta,
        error: ApiError,
    ) -> io::Result<()> {
        if !self.started {
            return sink.send(Frame::json_profiled(
                error.status,
                error.messages_json(),
                meta.profile,
            ));
        }
        event(sink, "error", error.messages_json())?;
        sink.send(Frame::Finish)
    }
}

fn tool_block(call: &ToolCall, meta: &ChatMeta, index: usize) -> io::Result<String> {
    if json::parse(&call.arguments_json)
        .ok()
        .and_then(|v| v.as_object().map(|_| ()))
        .is_none()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "model emitted non-object tool input",
        ));
    }
    Ok(format!(
        r#"{{"type":"tool_use","id":{},"name":{},"input":{}}}"#,
        json::quote(&tool_id(meta, index)),
        json::quote(&call.name),
        call.arguments_json,
    ))
}

fn tool_id(meta: &ChatMeta, index: usize) -> String {
    format!("toolu_{}_{}", meta.id.trim_start_matches("msg_"), index + 1)
}

fn event<S: Sink>(sink: &mut S, name: &'static str, body: String) -> io::Result<()> {
    sink.send(Frame::Event {
        name: Some(name),
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::chat::execute::ChatProtocol;
    use inference_engine::tools::ToolDefinition;

    #[derive(Default)]
    struct Capture(Vec<Frame>);

    impl Sink for Capture {
        fn send(&mut self, frame: Frame) -> io::Result<()> {
            self.0.push(frame);
            Ok(())
        }
    }

    fn meta(streaming: bool, tools: Vec<ToolDefinition>) -> ChatMeta {
        ChatMeta {
            id: "msg_7".into(),
            created: 0,
            model_id: "local".into(),
            profile: "test",
            tools,
            is_json_constrained: false,
            streaming,
            include_usage: true,
            protocol: ChatProtocol::Messages,
            input_tokens: 5,
        }
    }

    fn output(text: &str) -> Generation {
        Generation {
            input_tokens: 5,
            cached_tokens: 2,
            tokens: vec![1, 2],
            text: text.into(),
            stop_reason: StopReason::EndOfSequence,
        }
    }

    #[test]
    fn nonstream_text_uses_message_shape_and_total_prompt_tokens() {
        let mut capture = Capture::default();
        MessagesState::default()
            .complete(&mut capture, &meta(false, vec![]), None, &output("Hello"))
            .unwrap();
        let Frame::Json { body, .. } = &capture.0[0] else {
            panic!("expected JSON");
        };
        let doc = json::parse(body).unwrap();
        assert_eq!(doc.get("type").and_then(|v| v.as_str()), Some("message"));
        assert_eq!(
            doc.get("usage")
                .unwrap()
                .get("input_tokens")
                .and_then(|v| v.as_usize()),
            Some(5)
        );
        assert_eq!(doc.get("content").unwrap().as_array().unwrap().len(), 1);
    }

    #[test]
    fn streaming_text_has_named_events_and_no_done_sentinel() {
        let mut capture = Capture::default();
        let mut state = MessagesState::default();
        let meta = meta(true, vec![]);
        state.text(&mut capture, &meta, None, "Hel").unwrap();
        state.text(&mut capture, &meta, None, "lo").unwrap();
        state
            .complete(&mut capture, &meta, None, &output("Hello"))
            .unwrap();
        let names: Vec<_> = capture
            .0
            .iter()
            .filter_map(|f| match f {
                Frame::Event { name, .. } => *name,
                _ => None,
            })
            .collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
    }

    #[test]
    fn tool_stream_emits_object_input_and_tool_use_stop() {
        let tool = ToolDefinition {
            name: "weather".into(),
            description: "".into(),
            parameters_json: r#"{"type":"object"}"#.into(),
        };
        let meta = meta(true, vec![tool]);
        let mut capture = Capture::default();
        let mut state = MessagesState::default();
        let result =
            output(r#"<tool_call>{"name":"weather","arguments":{"city":"Rome"}}</tool_call>"#);
        state.complete(&mut capture, &meta, None, &result).unwrap();
        let frames: Vec<_> = capture
            .0
            .iter()
            .filter_map(|f| match f {
                Frame::Event {
                    name: Some(name),
                    body,
                } => Some((*name, body.as_str())),
                _ => None,
            })
            .collect();
        assert!(
            frames
                .iter()
                .any(|(name, body)| *name == "content_block_start" && body.contains("toolu_7_1"))
        );
        assert!(frames.iter().any(
            |(name, body)| *name == "content_block_delta" && body.contains("input_json_delta")
        ));
        assert!(
            frames
                .iter()
                .any(|(name, body)| *name == "message_delta" && body.contains("tool_use"))
        );
    }

    #[test]
    fn failure_after_start_is_an_error_event() {
        let mut capture = Capture::default();
        let mut state = MessagesState::default();
        let meta = meta(true, vec![]);
        state.text(&mut capture, &meta, None, "partial").unwrap();
        state
            .fail(&mut capture, &meta, ApiError::new(500, "failed", "failure"))
            .unwrap();
        assert!(capture.0.iter().any(|f| matches!(
            f,
            Frame::Event {
                name: Some("error"),
                ..
            }
        )));
    }
}
