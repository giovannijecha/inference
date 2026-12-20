//! Request parsing and strict validation for OpenAI `POST /v1/chat/completions`.

use inference_engine::json::{self, Value};
use inference_engine::{
    CompiledSchema, GenerationOptions,
    tools::{ChatMessage, ChatRole, ToolCall, ToolChoice, ToolDefinition},
};

use crate::api::error::{ApiError, Result};

const MAX_STOP_SEQUENCES: usize = 8;
const MAX_TOOLS: usize = 64;
const MAX_MESSAGES: usize = 512;

pub(crate) enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { schema: CompiledSchema },
}

pub(crate) struct ChatCompletionRequest {
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) tools: Vec<ToolDefinition>,
    pub(crate) tool_choice: ToolChoice,
    pub(crate) response_format: ResponseFormat,
    pub(crate) options: GenerationOptions,
    pub(crate) stop: Vec<String>,
    pub(crate) stream: bool,
    pub(crate) include_usage: bool,
    pub(crate) enable_thinking: bool,
}

pub(crate) fn parse_chat_completion(
    body: &str,
    expected_model: &str,
    defaults: GenerationOptions,
    vocab_size: usize,
) -> Result<ChatCompletionRequest> {
    let doc = json::parse(body).map_err(|e| bad(format!("invalid JSON body: {e}")))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| bad("chat completion request body must be a JSON object"))?;

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("missing string field `model`"))?;
    if model != expected_model {
        return Err(ApiError::new(
            404,
            "model_not_found",
            format!("model {model:?} is not loaded; active model is {expected_model:?}"),
        ));
    }

    if let Some(n_val) = obj.get("n") {
        let n = n_val
            .as_u64()
            .ok_or_else(|| bad("`n` must be an integer"))?;
        if n != 1 {
            return Err(ApiError::new(
                400,
                "unsupported_parameter",
                "only n=1 is supported",
            ));
        }
    }
    if obj.get("logprobs").and_then(Value::as_bool) == Some(true) {
        return Err(ApiError::new(
            400,
            "unsupported_parameter",
            "logprobs are not supported in Phase 1a",
        ));
    }

    let messages_val = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("missing array field `messages`"))?;
    if messages_val.is_empty() || messages_val.len() > MAX_MESSAGES {
        return Err(bad("`messages` must contain 1..=512 entries"));
    }
    let mut messages = Vec::with_capacity(messages_val.len());
    for entry in messages_val {
        messages.push(parse_message(entry)?);
    }

    let tools = if let Some(tools_val) = obj.get("tools") {
        parse_tools(tools_val)?
    } else {
        Vec::new()
    };

    let tool_choice = if let Some(choice_val) = obj.get("tool_choice") {
        parse_tool_choice(choice_val, &tools)?
    } else {
        ToolChoice::Auto
    };

    let response_format = if let Some(rf_val) = obj.get("response_format") {
        parse_response_format(rf_val)?
    } else {
        ResponseFormat::Text
    };

    let mut options = defaults;
    if let Some(max_tok) = obj
        .get("max_completion_tokens")
        .or_else(|| obj.get("max_tokens"))
        && !matches!(max_tok, Value::Null)
    {
        let n = max_tok
            .as_usize()
            .filter(|&v| v > 0)
            .ok_or_else(|| bad("max_tokens must be a positive integer"))?;
        options.max_new_tokens = n;
    }
    if let Some(temp) = obj.get("temperature")
        && !matches!(temp, Value::Null)
    {
        options.sampling.temperature = temp
            .as_f64()
            .ok_or_else(|| bad("temperature must be a finite number"))?;
    }
    if let Some(top_p) = obj.get("top_p")
        && !matches!(top_p, Value::Null)
    {
        options.sampling.top_p = top_p
            .as_f64()
            .ok_or_else(|| bad("top_p must be a finite number"))?;
    }
    if let Some(top_k) = obj.get("top_k")
        && !matches!(top_k, Value::Null)
    {
        options.sampling.top_k = top_k
            .as_usize()
            .ok_or_else(|| bad("top_k must be a non-negative integer"))?;
    }
    if let Some(seed) = obj.get("seed")
        && !matches!(seed, Value::Null)
    {
        options.sampling.seed = seed
            .as_u64()
            .ok_or_else(|| bad("seed must be a non-negative integer"))?;
    }
    options
        .sampling
        .validate(vocab_size)
        .map_err(|e| bad(e.to_string()))?;

    let stop = if let Some(stop_val) = obj.get("stop")
        && !matches!(stop_val, Value::Null)
    {
        parse_stop(stop_val)?
    } else {
        Vec::new()
    };

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = obj
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let enable_thinking = obj
        .get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    Ok(ChatCompletionRequest {
        messages,
        tools,
        tool_choice,
        response_format,
        options,
        stop,
        stream,
        include_usage,
        enable_thinking,
    })
}

fn parse_message(val: &Value<'_>) -> Result<ChatMessage> {
    let obj = val
        .as_object()
        .ok_or_else(|| bad("each message must be a JSON object"))?;
    let role_str = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("message missing string `role`"))?;
    let role = match role_str {
        "system" | "developer" => ChatRole::System,
        "user" => ChatRole::User,
        "assistant" => ChatRole::Assistant,
        "tool" => ChatRole::Tool,
        other => return Err(bad(format!("unsupported message role {other:?}"))),
    };
    let content = match obj.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                if ptype != "text" {
                    return Err(ApiError::new(
                        400,
                        "unsupported_content",
                        format!("only text content parts are supported (got {ptype:?})"),
                    ));
                }
                let text = part
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad("text content part missing string `text`"))?;
                out.push_str(text);
            }
            out
        }
        _ => return Err(bad("message `content` must be string, array, or null")),
    };
    let mut tool_calls = Vec::new();
    if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("call_0")
                .to_string();
            let func = tc
                .get("function")
                .ok_or_else(|| bad("tool_call missing `function`"))?;
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("tool_call function missing `name`"))?
                .to_string();
            let arguments_json = match func.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => serialize_value(other),
                None => "{}".to_string(),
            };
            tool_calls.push(ToolCall {
                id,
                name,
                arguments_json,
            });
        }
    }
    let tool_call_id = obj
        .get("tool_call_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let name = obj.get("name").and_then(Value::as_str).map(str::to_owned);
    Ok(ChatMessage {
        role,
        content,
        tool_calls,
        tool_call_id,
        name,
    })
}

fn parse_tools(val: &Value<'_>) -> Result<Vec<ToolDefinition>> {
    if matches!(val, Value::Null) {
        return Ok(Vec::new());
    }
    let arr = val
        .as_array()
        .ok_or_else(|| bad("`tools` must be an array"))?;
    if arr.len() > MAX_TOOLS {
        return Err(bad("too many tool definitions (max 64)"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
        if ty != "function" {
            return Err(bad(format!("unsupported tool type {ty:?}")));
        }
        let func = item
            .get("function")
            .ok_or_else(|| bad("tool missing `function` object"))?;
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| bad("tool function missing nonempty `name`"))?
            .to_string();
        let description = func
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let parameters_json = match func.get("parameters") {
            Some(p) => serialize_value(p),
            None => r#"{"type":"object","properties":{}}"#.to_string(),
        };
        out.push(ToolDefinition {
            name,
            description,
            parameters_json,
        });
    }
    Ok(out)
}

fn parse_tool_choice(val: &Value<'_>, tools: &[ToolDefinition]) -> Result<ToolChoice> {
    if let Some(s) = val.as_str() {
        return match s {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => {
                if tools.is_empty() {
                    return Err(bad("tool_choice `required` requires non-empty `tools`"));
                }
                Ok(ToolChoice::Required)
            }
            other => Err(bad(format!("unsupported tool_choice {other:?}"))),
        };
    }
    if let Some(obj) = val.as_object() {
        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if ty != "function" {
            return Err(bad("tool_choice object must have type `function`"));
        }
        let name = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .ok_or_else(|| bad("tool_choice missing function.name"))?;
        if !tools.iter().any(|t| t.name == name) {
            return Err(bad(format!(
                "tool_choice references undeclared function {name:?}"
            )));
        }
        return Ok(ToolChoice::Function(name.to_string()));
    }
    Err(bad("invalid `tool_choice` value"))
}

fn parse_response_format(val: &Value<'_>) -> Result<ResponseFormat> {
    let obj = val
        .as_object()
        .ok_or_else(|| bad("`response_format` must be a JSON object"))?;
    let ty = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("`response_format` missing string `type`"))?;
    match ty {
        "text" => Ok(ResponseFormat::Text),
        "json_object" => Ok(ResponseFormat::JsonObject),
        "json_schema" => {
            let js = obj
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or_else(|| bad("`response_format.json_schema` must be an object"))?;
            let schema_val = js
                .get("schema")
                .ok_or_else(|| bad("`response_format.json_schema` missing `schema`"))?;
            let schema = CompiledSchema::from_value(schema_val).map_err(|e| bad(e.to_string()))?;
            Ok(ResponseFormat::JsonSchema { schema })
        }
        other => Err(bad(format!("unsupported response_format type {other:?}"))),
    }
}

fn parse_stop(val: &Value<'_>) -> Result<Vec<String>> {
    if let Some(s) = val.as_str() {
        return Ok(vec![s.to_string()]);
    }
    if let Some(arr) = val.as_array() {
        if arr.len() > MAX_STOP_SEQUENCES {
            return Err(bad("at most 8 stop sequences are supported"));
        }
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| bad("stop sequences must be strings"))?;
            out.push(s.to_string());
        }
        return Ok(out);
    }
    Err(bad("`stop` must be a string or array of strings"))
}

pub(crate) fn serialize_value(val: &Value<'_>) -> String {
    match val {
        Value::Null => "null".to_string(),
        Value::Bool(true) => "true".to_string(),
        Value::Bool(false) => "false".to_string(),
        Value::Number(n) => (*n).to_string(),
        Value::String(s) => json::quote(s),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(serialize_value).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}:{}", json::quote(k), serialize_value(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::new(400, "invalid_request", message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tools_and_json_schema_and_rejects_untrusted_fields() {
        let body = r#"{
          "model": "nanbeige4.3-3b",
          "messages": [{"role":"user","content":"List files"}],
          "tools": [{"type":"function","function":{"name":"ls","description":"List dir","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],
          "tool_choice": {"type":"function","function":{"name":"ls"}},
          "response_format": {"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}},
          "max_tokens": 64,
          "stop": ["END"]
        }"#;
        let req = parse_chat_completion(body, "nanbeige4.3-3b", GenerationOptions::default(), 1000)
            .unwrap();
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tool_choice, ToolChoice::Function("ls".into()));
        assert_eq!(req.options.max_new_tokens, 64);
        assert_eq!(req.stop, vec!["END".to_string()]);

        // Reject wrong model, n!=1, undeclared function, deep schema
        assert!(parse_chat_completion(body, "other", GenerationOptions::default(), 1000).is_err());
        assert!(
            parse_chat_completion(
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"n":2}"#,
                "m",
                GenerationOptions::default(),
                1000
            )
            .is_err()
        );
        assert!(
            parse_chat_completion(
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":"nope"}}}"#,
                "m",
                GenerationOptions::default(),
                1000
            )
            .is_err()
        );
    }
}
