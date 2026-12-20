//! Message-based structured chat framing, XML/JSON tool declarations, and model
//! output parsing (`<|message_model|>`, `<|content_thinking|>`,
//! `<|content_text|>`, `<|content_invoke_tool_json|>`, `<|end_message|>`).

use std::collections::BTreeMap;

use crate::json::{self, Value};

use crate::{Error, Result, Tokenizer};

use super::{ChatMessage, ChatRole, ParsedAssistantOutput, ToolCall, ToolChoice, ToolDefinition};

pub(super) const MSG_SYSTEM: &str = "<|message_system|>";
pub(super) const MSG_USER: &str = "<|message_user|>";
pub(super) const MSG_MODEL: &str = "<|message_model|>";
pub(super) const MSG_TOOL: &str = "<|message_tool|>";
pub(super) const CONTENT_TEXT: &str = "<|content_text|>";
pub(super) const CONTENT_THINKING: &str = "<|content_thinking|>";
pub(super) const CONTENT_XML: &str = "<|content_xml|>";
pub(super) const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub(super) const END_MESSAGE: &str = "<|end_message|>";
pub(super) const END_SAMPLING: &str = "<|content_model_end_sampling|>";

pub(super) struct MessageControls {
    pub(super) msg_system: u32,
    pub(super) msg_user: u32,
    pub(super) msg_model: u32,
    pub(super) msg_tool: u32,
    pub(super) content_text: u32,
    pub(super) content_xml: u32,
    pub(super) content_invoke_tool_json: u32,
    pub(super) end_message: u32,
    pub(super) end_sampling: u32,
}

impl MessageControls {
    pub(super) fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        Some(Self {
            msg_system: tokenizer.control_id(MSG_SYSTEM)?,
            msg_user: tokenizer.control_id(MSG_USER)?,
            msg_model: tokenizer.control_id(MSG_MODEL)?,
            msg_tool: tokenizer.control_id(MSG_TOOL)?,
            content_text: tokenizer.control_id(CONTENT_TEXT)?,
            content_xml: tokenizer.control_id(CONTENT_XML)?,
            content_invoke_tool_json: tokenizer.control_id(CONTENT_INVOKE_TOOL_JSON)?,
            end_message: tokenizer.control_id(END_MESSAGE)?,
            end_sampling: tokenizer.control_id(END_SAMPLING)?,
        })
    }
}

pub(super) fn format_message_prompt(
    tokenizer: &Tokenizer,
    ctrl: &MessageControls,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
    enable_thinking: bool,
) -> Result<(Vec<u32>, usize)> {
    let mut ids = Vec::new();
    let active_tools = match tool_choice {
        ToolChoice::None => &[][..],
        _ => tools,
    };

    if !active_tools.is_empty() {
        ids.push(ctrl.msg_system);
        ids.extend(tokenizer.encode("tool_declare")?);
        ids.push(ctrl.content_xml);
        ids.extend(tokenizer.encode(&render_message_tools_json(active_tools))?);
        ids.push(ctrl.end_message);
        match tool_choice {
            ToolChoice::Required => {
                ids.push(ctrl.msg_system);
                ids.push(ctrl.content_text);
                ids.extend(tokenizer.encode(
                    "You MUST invoke at least one of the declared tools in your response.",
                )?);
                ids.push(ctrl.end_message);
            }
            ToolChoice::Function(name) => {
                ids.push(ctrl.msg_system);
                ids.push(ctrl.content_text);
                ids.extend(tokenizer.encode(&format!(
                    "You MUST invoke the tool `{name}` in your response."
                ))?);
                ids.push(ctrl.end_message);
            }
            ToolChoice::Auto | ToolChoice::None => {}
        }
    }

    let effort_str = if enable_thinking { "0.9" } else { "0" };
    let mut effort_emitted = false;
    let mut prefix_boundary = ids.len();

    for (msg_idx, msg) in messages.iter().enumerate() {
        if !effort_emitted && msg.role != ChatRole::System {
            emit_thinking_effort(tokenizer, ctrl, effort_str, &mut ids)?;
            effort_emitted = true;
        }
        prefix_boundary = ids.len();
        match msg.role {
            ChatRole::System => {
                ids.push(ctrl.msg_system);
                ids.push(ctrl.content_text);
                ids.extend(tokenizer.encode(&msg.content)?);
                ids.push(ctrl.end_message);
            }
            ChatRole::User => {
                ids.push(ctrl.msg_user);
                ids.push(ctrl.content_text);
                ids.extend(tokenizer.encode(&msg.content)?);
                ids.push(ctrl.end_message);
            }
            ChatRole::Tool => {
                ids.push(ctrl.msg_tool);
                if let Some(name) = resolve_tool_name(msg, &messages[..msg_idx]) {
                    ids.extend(tokenizer.encode(name)?);
                }
                ids.push(ctrl.content_text);
                ids.extend(tokenizer.encode(&msg.content)?);
                ids.push(ctrl.end_message);
            }
            ChatRole::Assistant => {
                if !msg.content.is_empty() || msg.tool_calls.is_empty() {
                    ids.push(ctrl.msg_model);
                    if let Some(name) = msg.name.as_deref().filter(|s| !s.is_empty()) {
                        ids.extend(tokenizer.encode(name)?);
                    }
                    ids.push(ctrl.content_text);
                    ids.extend(tokenizer.encode(&msg.content)?);
                    ids.push(ctrl.end_message);
                }
                for tc in &msg.tool_calls {
                    ids.push(ctrl.msg_model);
                    ids.extend(tokenizer.encode(&tc.name)?);
                    ids.push(ctrl.content_invoke_tool_json);
                    let call_json = render_message_tool_call_json(tc)?;
                    ids.extend(tokenizer.encode(&call_json)?);
                    ids.push(ctrl.end_message);
                }
                ids.push(ctrl.end_sampling);
            }
        }
    }

    if !effort_emitted {
        emit_thinking_effort(tokenizer, ctrl, effort_str, &mut ids)?;
        prefix_boundary = ids.len();
    }

    if !enable_thinking {
        ids.push(ctrl.msg_model);
        if active_tools.is_empty() {
            ids.push(ctrl.content_text);
        }
    }

    Ok((ids, prefix_boundary))
}

fn emit_thinking_effort(
    tokenizer: &Tokenizer,
    ctrl: &MessageControls,
    effort: &str,
    ids: &mut Vec<u32>,
) -> Result<()> {
    ids.push(ctrl.msg_system);
    ids.push(ctrl.content_text);
    ids.extend(tokenizer.encode(&format!("Thinking effort level: {effort}"))?);
    ids.push(ctrl.end_message);
    Ok(())
}

fn resolve_tool_name<'a>(msg: &'a ChatMessage, prior: &'a [ChatMessage]) -> Option<&'a str> {
    if let Some(name) = msg.name.as_deref().filter(|s| !s.is_empty()) {
        return Some(name);
    }
    let id = msg.tool_call_id.as_deref()?;
    for prev in prior.iter().rev() {
        if prev.role == ChatRole::Assistant {
            for tc in &prev.tool_calls {
                if tc.id == id && !tc.name.is_empty() {
                    return Some(tc.name.as_str());
                }
            }
        }
    }
    None
}

fn render_message_tools_json(tools: &[ToolDefinition]) -> String {
    let mut out = String::from("[");
    for (idx, tool) in tools.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let params = canonicalize_json(&tool.parameters_json).unwrap_or_else(|_| "{}".to_string());
        out.push_str(&format!(
            r#"{{"description":{},"name":{},"parameters":{},"type":"function"}}"#,
            json::quote(&tool.description),
            json::quote(&tool.name),
            params,
        ));
    }
    out.push(']');
    out
}

fn render_message_tool_call_json(tc: &ToolCall) -> Result<String> {
    let args = canonicalize_json(&tc.arguments_json)
        .map_err(|e| Error::invalid(format!("invalid tool call arguments JSON: {e}")))?;
    Ok(format!(
        r#"{{"name":{},"args":{}}}"#,
        json::quote(&tc.name),
        args
    ))
}

fn canonicalize_json(raw: &str) -> Result<String> {
    let val = json::parse(raw).map_err(|e| Error::invalid(format!("invalid JSON: {e}")))?;
    serialize_sorted_json(&val)
}

fn serialize_sorted_json(val: &Value) -> Result<String> {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let mut out = String::from("{");
            for (i, (k, v)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json::quote(k));
                out.push(':');
                out.push_str(&serialize_sorted_json(v)?);
            }
            out.push('}');
            Ok(out)
        }
        Value::Array(items) => {
            let mut out = String::from("[");
            for (i, v) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serialize_sorted_json(v)?);
            }
            out.push(']');
            Ok(out)
        }
        other => crate::prompt::grammar::serialize_json_value(other),
    }
}

/// Parses Message-based model output containing `<|message_model|>`,
/// `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`,
/// and `<|end_message|>` delimiters. Returns `None` if no message tags appear.
pub(super) fn parse_message_output(raw: &str) -> Option<ParsedAssistantOutput> {
    let has_tag = [
        MSG_MODEL,
        CONTENT_THINKING,
        CONTENT_TEXT,
        CONTENT_INVOKE_TOOL_JSON,
        END_MESSAGE,
    ]
    .iter()
    .any(|tag| raw.contains(tag));
    if !has_tag {
        return None;
    }

    let mut reasoning_parts = Vec::new();
    let mut content_parts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut next_id = 1usize;

    for segment in raw.split(END_MESSAGE) {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        let body = seg.strip_prefix(MSG_MODEL).unwrap_or(seg);
        if let Some((_, thought)) = body.split_once(CONTENT_THINKING) {
            let t = thought.trim();
            if !t.is_empty() {
                reasoning_parts.push(t.to_string());
            }
        } else if let Some((prefix, payload)) = body.split_once(CONTENT_INVOKE_TOOL_JSON) {
            let payload = payload.trim();
            if let Ok(doc) = json::parse(payload) {
                let name = doc
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| {
                        let p = prefix.trim();
                        (!p.is_empty()).then(|| p.to_string())
                    });
                if let Some(name) = name {
                    let args_val = doc.get("args").or_else(|| doc.get("arguments"));
                    let args_json = match args_val {
                        Some(Value::String(s)) if json::parse(s).is_ok() => s.clone(),
                        Some(v) => serialize_sorted_json(v).unwrap_or_else(|_| "{}".to_string()),
                        None => "{}".to_string(),
                    };
                    tool_calls.push(ToolCall {
                        id: format!("call_{next_id}"),
                        name,
                        arguments_json: args_json,
                    });
                    next_id += 1;
                }
            }
        } else if let Some((_, text)) = body.split_once(CONTENT_TEXT) {
            let t = text.trim();
            if !t.is_empty() {
                content_parts.push(t.to_string());
            }
        } else if !body.is_empty() {
            content_parts.push(body.trim().to_string());
        }
    }

    Some(ParsedAssistantOutput {
        content: content_parts.join("\n"),
        reasoning_content: (!reasoning_parts.is_empty()).then(|| reasoning_parts.join("\n")),
        tool_calls,
    })
}
