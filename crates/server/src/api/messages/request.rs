//! Strict, text-only translation from Anthropic Messages to the shared chat turn.

use inference_engine::json::{self, Value};
use inference_engine::{
    GenerationOptions,
    tools::{ChatMessage, ChatRole, ToolCall, ToolChoice, ToolDefinition},
};

use crate::{
    api::chat::request::{ChatCompletionRequest, ResponseFormat, serialize_value},
    error::{ApiError, Result},
};

pub(crate) struct MessagesRequest {
    pub(crate) chat: ChatCompletionRequest,
}

pub(crate) fn parse_messages(
    body: &str,
    expected_model: &str,
    defaults: GenerationOptions,
    vocab_size: usize,
) -> Result<MessagesRequest> {
    let doc = json::parse(body).map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| bad("request body must be an object"))?;
    fields(
        obj,
        &[
            "model",
            "max_tokens",
            "messages",
            "system",
            "tools",
            "tool_choice",
            "stream",
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
        ],
    )?;
    let model = required_str(&doc, "model")?;
    if model != expected_model {
        return Err(ApiError::new(
            404,
            "model_not_found",
            format!("model {model:?} is not loaded"),
        ));
    }
    let mut options = defaults;
    options.max_new_tokens = doc
        .get("max_tokens")
        .and_then(Value::as_usize)
        .filter(|&n| n > 0)
        .ok_or_else(|| bad("max_tokens must be a positive integer"))?;
    if let Some(value) = doc.get("temperature") {
        options.sampling.temperature = number(value, "temperature")?;
    }
    if let Some(value) = doc.get("top_p") {
        options.sampling.top_p = number(value, "top_p")?;
    }
    if let Some(value) = doc.get("top_k") {
        options.sampling.top_k = value
            .as_usize()
            .ok_or_else(|| bad("top_k must be a non-negative integer"))?;
    }
    options
        .sampling
        .validate(vocab_size)
        .map_err(|e| bad(e.to_string()))?;
    if doc.get("stop_sequences").is_some() {
        return Err(unsupported(
            "stop_sequences cannot be reported precisely by this engine",
        ));
    }
    let stream = match doc.get("stream") {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| bad("stream must be a boolean"))?,
    };
    let tools = match doc.get("tools") {
        Some(value) => parse_tools(value)?,
        None => Vec::new(),
    };
    let tool_choice = match doc.get("tool_choice") {
        Some(value) => parse_choice(value, &tools)?,
        None => ToolChoice::Auto,
    };
    let messages = doc
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("messages must be an array"))?;
    if messages.is_empty() || messages.len() > 512 {
        return Err(bad("messages must contain 1..=512 entries"));
    }
    let mut translated = Vec::new();
    if let Some(system) = doc.get("system") {
        let text = text_content(system, "system")?;
        if !text.is_empty() {
            translated.push(ChatMessage::text(ChatRole::System, text));
        }
    }
    for (index, message) in messages.iter().enumerate() {
        let map = message
            .as_object()
            .ok_or_else(|| bad("each message must be an object"))?;
        fields(map, &["role", "content"])?;
        let role = match required_str(message, "role")? {
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            _ => return Err(bad("message role must be user or assistant")),
        };
        if index + 1 == messages.len() && role != ChatRole::User {
            return Err(unsupported("assistant prefill is not supported"));
        }
        let content = message
            .get("content")
            .ok_or_else(|| bad("message content is required"))?;
        parse_content(content, role, &mut translated)?;
    }
    Ok(MessagesRequest {
        chat: ChatCompletionRequest {
            messages: translated,
            tools,
            tool_choice,
            response_format: ResponseFormat::Text,
            options,
            stop: Vec::new(),
            stream,
            include_usage: true,
            enable_thinking: false,
        },
    })
}

fn parse_content(value: &Value<'_>, role: ChatRole, out: &mut Vec<ChatMessage>) -> Result<()> {
    if let Some(text) = value.as_str() {
        out.push(ChatMessage::text(role, text));
        return Ok(());
    }
    let blocks = value
        .as_array()
        .ok_or_else(|| bad("content must be a string or array"))?;
    let mut message = ChatMessage::text(role, "");
    let mut results = Vec::new();
    for block in blocks {
        let map = block
            .as_object()
            .ok_or_else(|| bad("content block must be an object"))?;
        match required_str(block, "type")? {
            "text" => {
                fields(map, &["type", "text"])?;
                message.content.push_str(required_str(block, "text")?);
            }
            "tool_use" if role == ChatRole::Assistant => {
                fields(map, &["type", "id", "name", "input"])?;
                let input = block
                    .get("input")
                    .and_then(Value::as_object)
                    .ok_or_else(|| bad("tool_use input must be an object"))?;
                let _ = input;
                message.tool_calls.push(ToolCall {
                    id: required_str(block, "id")?.to_owned(),
                    name: required_str(block, "name")?.to_owned(),
                    arguments_json: serialize_value(block.get("input").unwrap()),
                });
            }
            "tool_result" if role == ChatRole::User => {
                fields(map, &["type", "tool_use_id", "content", "is_error"])?;
                if block
                    .get("is_error")
                    .is_some_and(|v| v.as_bool() != Some(false))
                {
                    return Err(unsupported("tool_result is_error=true is not supported"));
                }
                let text = text_content(
                    block
                        .get("content")
                        .ok_or_else(|| bad("tool_result content is required"))?,
                    "tool_result content",
                )?;
                let mut result = ChatMessage::text(ChatRole::Tool, text);
                result.tool_call_id = Some(required_str(block, "tool_use_id")?.to_owned());
                results.push(result);
            }
            other => {
                return Err(unsupported(format!(
                    "content block type {other:?} is not supported"
                )));
            }
        }
    }
    if !message.content.is_empty() || !message.tool_calls.is_empty() || results.is_empty() {
        out.push(message);
    }
    out.extend(results);
    Ok(())
}

fn parse_tools(value: &Value<'_>) -> Result<Vec<ToolDefinition>> {
    let items = value
        .as_array()
        .ok_or_else(|| bad("tools must be an array"))?;
    if items.len() > 64 {
        return Err(bad("at most 64 tools are supported"));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let map = item
            .as_object()
            .ok_or_else(|| bad("tool must be an object"))?;
        fields(map, &["name", "description", "input_schema"])?;
        let name = required_str(item, "name")?;
        if name.is_empty() || out.iter().any(|t: &ToolDefinition| t.name == name) {
            return Err(bad("tool names must be nonempty and unique"));
        }
        let schema = item
            .get("input_schema")
            .and_then(Value::as_object)
            .ok_or_else(|| bad("input_schema must be an object"))?;
        let _ = schema;
        let description = match item.get("description") {
            None => "",
            Some(v) => v
                .as_str()
                .ok_or_else(|| bad("description must be a string"))?,
        };
        out.push(ToolDefinition {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters_json: serialize_value(item.get("input_schema").unwrap()),
        });
    }
    Ok(out)
}

fn parse_choice(value: &Value<'_>, tools: &[ToolDefinition]) -> Result<ToolChoice> {
    let map = value
        .as_object()
        .ok_or_else(|| bad("tool_choice must be an object"))?;
    fields(map, &["type", "name", "disable_parallel_tool_use"])?;
    if value.get("disable_parallel_tool_use").is_some() {
        return Err(unsupported("disable_parallel_tool_use is not supported"));
    }
    match required_str(value, "type")? {
        "auto" => Ok(ToolChoice::Auto),
        "none" => Ok(ToolChoice::None),
        "any" if !tools.is_empty() => Ok(ToolChoice::Required),
        "tool" => {
            let name = required_str(value, "name")?;
            if tools.iter().any(|t| t.name == name) {
                Ok(ToolChoice::Function(name.to_owned()))
            } else {
                Err(bad("tool_choice references an undeclared tool"))
            }
        }
        "any" => Err(bad("tool_choice any requires tools")),
        _ => Err(bad("unsupported tool_choice type")),
    }
}

fn text_content(value: &Value<'_>, label: &str) -> Result<String> {
    if let Some(s) = value.as_str() {
        return Ok(s.to_owned());
    }
    let blocks = value
        .as_array()
        .ok_or_else(|| bad(format!("{label} must be text")))?;
    let mut out = String::new();
    for block in blocks {
        let map = block
            .as_object()
            .ok_or_else(|| bad(format!("{label} block must be an object")))?;
        fields(map, &["type", "text"])?;
        if required_str(block, "type")? != "text" {
            return Err(unsupported(format!("{label} supports text blocks only")));
        }
        out.push_str(required_str(block, "text")?);
    }
    Ok(out)
}

fn required_str<'a>(value: &'a Value<'_>, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| bad(format!("{key} must be a string")))
}

fn number(value: &Value<'_>, label: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| bad(format!("{label} must be a finite number")))
}

fn fields(map: &std::collections::BTreeMap<String, Value<'_>>, allowed: &[&str]) -> Result<()> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(unsupported(format!("field {key:?} is not supported")));
        }
    }
    Ok(())
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::bad(message)
}
fn unsupported(message: impl Into<String>) -> ApiError {
    ApiError::unsupported(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "local";

    fn parse(body: &str) -> Result<MessagesRequest> {
        parse_messages(body, MODEL, GenerationOptions::default(), 1000)
    }

    #[test]
    fn translates_text_system_and_sampling() {
        let request = parse(r#"{"model":"local","max_tokens":32,"system":[{"type":"text","text":"Be clear."}],"messages":[{"role":"user","content":[{"type":"text","text":"Hello"}]}],"temperature":0.4,"stream":true}"#).unwrap();
        assert_eq!(request.chat.messages.len(), 2);
        assert_eq!(request.chat.messages[0].role, ChatRole::System);
        assert_eq!(request.chat.messages[1].content, "Hello");
        assert_eq!(request.chat.options.max_new_tokens, 32);
        assert!(request.chat.stream);
    }

    #[test]
    fn translates_client_tool_round_trip() {
        let request = parse(r#"{"model":"local","max_tokens":64,"tools":[{"name":"weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],"tool_choice":{"type":"tool","name":"weather"},"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":[{"type":"text","text":"Checking"},{"type":"tool_use","id":"toolu_1_1","name":"weather","input":{"city":"Rome"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1_1","content":"Sunny"}]}]}"#).unwrap();
        assert_eq!(
            request.chat.tool_choice,
            ToolChoice::Function("weather".into())
        );
        assert_eq!(
            request.chat.messages[1].tool_calls[0].arguments_json,
            r#"{"city":"Rome"}"#
        );
        assert_eq!(request.chat.messages[2].role, ChatRole::Tool);
        assert_eq!(
            request.chat.messages[2].tool_call_id.as_deref(),
            Some("toolu_1_1")
        );
    }

    #[test]
    fn rejects_unsupported_without_silent_loss() {
        for body in [
            r#"{"model":"local","messages":[{"role":"user","content":"Hi"}]}"#,
            r#"{"model":"local","max_tokens":1,"messages":[{"role":"user","content":[{"type":"image","source":{}}]}]}"#,
            r#"{"model":"local","max_tokens":1,"messages":[{"role":"assistant","content":"prefill"}]}"#,
            r#"{"model":"local","max_tokens":1,"stop_sequences":["END"],"messages":[{"role":"user","content":"Hi"}]}"#,
        ] {
            assert!(parse(body).is_err(), "accepted {body}");
        }
    }
}
