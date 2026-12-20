//! Structured chat message framing, ChatML tool-calling template rendering,
//! and assistant `<think>` / `<tool_call>` output parsing.

use crate::json::{self, Value};

mod messages;
mod parse;
pub use parse::parse_assistant_output;

use crate::{Error, Model, Result};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    /// Raw JSON Schema string for `function.parameters`.
    pub parameters_json: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Function(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Canonical JSON object string for `function.arguments`.
    pub arguments_json: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ParsedAssistantOutput {
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Formats an OpenAI-style message list (including optional tools and
/// `tool_choice`) into exact model token IDs using the loaded model's verified
/// ChatML or Messages framing.
pub fn format_chat_prompt(
    model: &Model,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
    enable_thinking: bool,
) -> Result<Vec<u32>> {
    Ok(format_chat_prompt_with_prefix(model, messages, tools, tool_choice, enable_thinking)?.0)
}

/// Same as `format_chat_prompt`, also returning the token index right before
/// the final user/tool turn (exact shared system+tools+history prefix boundary
/// for Radix prefix-cache checkpointing).
pub fn format_chat_prompt_with_prefix(
    model: &Model,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
    enable_thinking: bool,
) -> Result<(Vec<u32>, usize)> {
    if messages.is_empty() {
        return Err(Error::invalid("chat messages must not be empty"));
    }
    let tokenizer = model.tokenizer();
    if let Some(ctrl) = messages::MessageControls::from_tokenizer(tokenizer) {
        return messages::format_message_prompt(
            tokenizer,
            &ctrl,
            messages,
            tools,
            tool_choice,
            enable_thinking,
        );
    }
    let im_start = tokenizer
        .control_id(IM_START)
        .ok_or_else(|| Error::unsupported("model tokenizer lacks <|im_start|> control token"))?;
    let im_end = tokenizer
        .control_id(IM_END)
        .ok_or_else(|| Error::unsupported("model tokenizer lacks <|im_end|> control token"))?;

    let mut ids = Vec::new();
    if let Some(bos) = tokenizer.control_id("<|startoftext|>") {
        ids.push(bos);
    }

    let active_tools = match tool_choice {
        ToolChoice::None => &[][..],
        _ => tools,
    };

    // Merge optional leading system prompt with tool declarations (ChatML spec).
    let mut start_idx = 0;
    let leading_sys = if messages[0].role == ChatRole::System {
        start_idx = 1;
        Some(messages[0].content.as_str())
    } else {
        None
    };

    if leading_sys.is_some() || !active_tools.is_empty() {
        let mut sys = String::new();
        if let Some(text) = leading_sys {
            sys.push_str(text);
        }
        if !active_tools.is_empty() {
            if !sys.is_empty() {
                sys.push_str("\n\n");
            }
            sys.push_str(&render_tools_block(active_tools, tool_choice));
            push_structural_frame(tokenizer, &mut ids, im_start, im_end, "system", &sys)?;
        } else {
            push_frame(tokenizer, &mut ids, im_start, im_end, "system", &sys)?;
        }
    }

    let mut prefix_boundary = ids.len();
    let rest = &messages[start_idx..];
    let mut idx = 0;
    while idx < rest.len() {
        prefix_boundary = ids.len();
        let msg = &rest[idx];
        match msg.role {
            ChatRole::System => {
                push_frame(
                    tokenizer,
                    &mut ids,
                    im_start,
                    im_end,
                    "system",
                    &msg.content,
                )?;
                idx += 1;
            }
            ChatRole::User => {
                push_frame(tokenizer, &mut ids, im_start, im_end, "user", &msg.content)?;
                idx += 1;
            }
            ChatRole::Assistant => {
                let mut body = msg.content.clone();
                for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                    if tc_idx == 0 {
                        if !body.trim().is_empty() {
                            body.push_str("\n\n");
                        }
                    } else {
                        body.push('\n');
                    }
                    body.push_str(&render_tool_call_xml(tc));
                }
                if msg.tool_calls.is_empty() {
                    push_frame(tokenizer, &mut ids, im_start, im_end, "assistant", &body)?;
                } else {
                    push_structural_frame(
                        tokenizer,
                        &mut ids,
                        im_start,
                        im_end,
                        "assistant",
                        &body,
                    )?;
                }
                idx += 1;
            }
            ChatRole::Tool => {
                // Consecutive tool responses share one user frame in ChatML.
                let mut body = String::new();
                while idx < rest.len() && rest[idx].role == ChatRole::Tool {
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str("<tool_response>\n");
                    body.push_str(&rest[idx].content);
                    body.push_str("\n</tool_response>");
                    idx += 1;
                }
                push_structural_frame(tokenizer, &mut ids, im_start, im_end, "user", &body)?;
            }
        }
    }

    // Generation prefix
    ids.push(im_start);
    if model.chat_template().is_ok_and(|t| t.literal_thinking()) {
        let prefix = if enable_thinking {
            "assistant\n<think>\n"
        } else {
            "assistant\n<think>\n\n</think>\n\n"
        };
        ids.extend(tokenizer.encode_after_special(prefix)?);
    } else if let Some(think_start) = tokenizer.control_id("<think>")
        && let Some(think_end) = tokenizer.control_id("</think>")
    {
        ids.extend(tokenizer.encode_after_special("assistant\n")?);
        if enable_thinking {
            ids.push(think_start);
            ids.extend(tokenizer.encode_after_special("\n")?);
        } else {
            let nl2 = tokenizer.encode_after_special("\n\n")?;
            ids.push(think_start);
            ids.extend(&nl2);
            ids.push(think_end);
            ids.extend(&nl2);
        }
    } else if let Some(think_start) = tokenizer.user_defined_id("<think>")
        && let Some(think_end) = tokenizer.user_defined_id("</think>")
        && !enable_thinking
    {
        ids.extend(tokenizer.encode_after_special("assistant\n")?);
        ids.extend([think_start, think_end]);
    } else {
        ids.extend(tokenizer.encode_after_special("assistant\n")?);
    }
    Ok((ids, prefix_boundary))
}

fn push_frame(
    tokenizer: &crate::Tokenizer,
    ids: &mut Vec<u32>,
    im_start: u32,
    im_end: u32,
    role: &str,
    content: &str,
) -> Result<()> {
    ids.push(im_start);
    ids.extend(tokenizer.encode_after_special(&format!("{role}\n{content}"))?);
    ids.push(im_end);
    ids.extend(tokenizer.encode_after_special("\n")?);
    Ok(())
}

/// Encodes a template-controlled tool/system frame, resolving `<tool_call>` /
/// `<tool_response>` delimiters to their `CONTROL` token IDs when the loaded
/// checkpoint marks them as control tokens (e.g. the sparse profile). Never used on raw
/// user messages.
fn push_structural_frame(
    tokenizer: &crate::Tokenizer,
    ids: &mut Vec<u32>,
    im_start: u32,
    im_end: u32,
    role: &str,
    content: &str,
) -> Result<()> {
    const TAGS: [&str; 4] = [
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];
    let controls: Vec<(&str, u32)> = TAGS
        .iter()
        .filter_map(|&tag| tokenizer.control_id(tag).map(|id| (tag, id)))
        .collect();
    if controls.is_empty() {
        return push_frame(tokenizer, ids, im_start, im_end, role, content);
    }
    ids.push(im_start);
    let owned = format!("{role}\n{content}");
    let mut rest = owned.as_str();
    while !rest.is_empty() {
        let next = controls
            .iter()
            .filter_map(|&(tag, id)| rest.find(tag).map(|pos| (pos, tag.len(), id)))
            .min_by_key(|&(pos, _, _)| pos);
        match next {
            Some((pos, len, id)) => {
                if pos > 0 {
                    ids.extend(tokenizer.encode_after_special(&rest[..pos])?);
                }
                ids.push(id);
                rest = &rest[pos + len..];
            }
            None => {
                ids.extend(tokenizer.encode_after_special(rest)?);
                break;
            }
        }
    }
    ids.push(im_end);
    ids.extend(tokenizer.encode_after_special("\n")?);
    Ok(())
}

fn render_tools_block(tools: &[ToolDefinition], choice: &ToolChoice) -> String {
    let mut out = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools {
        out.push('\n');
        out.push_str(&format!(
            r#"{{"type":"function","function":{{"name":{},"description":{},"parameters":{}}}}}"#,
            json::quote(&tool.name),
            json::quote(&tool.description),
            tool.parameters_json
        ));
    }
    out.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
    out.push_str("<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>");
    match choice {
        ToolChoice::Required => {
            out.push_str("\n\nYou MUST call at least one of the provided functions in your reply.");
        }
        ToolChoice::Function(name) => {
            out.push_str(&format!(
                "\n\nYou MUST call the function `{name}` using the exact <tool_call> format above."
            ));
        }
        ToolChoice::Auto | ToolChoice::None => {}
    }
    out
}

fn render_tool_call_xml(tc: &ToolCall) -> String {
    let mut out = format!("<tool_call>\n<function={}>\n", tc.name);
    if let Ok(Value::Object(map)) = json::parse(&tc.arguments_json) {
        for (k, v) in map {
            out.push_str(&format!("<parameter={k}>\n"));
            match v {
                Value::String(s) => out.push_str(&s),
                other => {
                    if let Ok(raw) = crate::prompt::grammar::serialize_json_value(&other) {
                        out.push_str(&raw);
                    }
                }
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

#[cfg(test)]
mod tests;
