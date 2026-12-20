//! Assistant `<think>` and XML/JSON `<tool_call>` output parsing.

use std::collections::BTreeMap;

use crate::json::{self, Value};

use super::{ParsedAssistantOutput, ToolCall, ToolDefinition};

/// Parses ChatML / the sparse profile assistant text into visible content, optional
/// `<think>` reasoning, and structured OpenAI `ToolCall` entries.
/// Supports both XML-style `<tool_call><function=...>...</function></tool_call>`
/// and JSON-style `<tool_call>{"name":...,"arguments":...}</tool_call>`.
pub fn parse_assistant_output(raw: &str, tools: &[ToolDefinition]) -> ParsedAssistantOutput {
    if let Some(parsed) = super::messages::parse_message_output(raw) {
        return parsed;
    }
    let (reasoning, remainder) = extract_thinking(raw);
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut rest = remainder;
    let mut next_id = 1usize;

    while let Some(start) = rest.find("<tool_call>") {
        content.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            content.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = after_open[..end].trim();
        if let Some((name, args_json)) = parse_tool_call_inner(inner, tools) {
            tool_calls.push(ToolCall {
                id: format!("call_{next_id}"),
                name,
                arguments_json: args_json,
            });
            next_id += 1;
        } else {
            content
                .push_str(&rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()]);
        }
        rest = &after_open[end + "</tool_call>".len()..];
    }
    content.push_str(rest);

    ParsedAssistantOutput {
        content: content.trim().to_string(),
        reasoning_content: reasoning,
        tool_calls,
    }
}

fn extract_thinking(raw: &str) -> (Option<String>, &str) {
    let trimmed = raw.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("<think>")
        && let Some(end) = after_open.find("</think>")
    {
        let thought = after_open[..end].trim();
        let rest = &after_open[end + "</think>".len()..];
        let reasoning = (!thought.is_empty()).then(|| thought.to_string());
        return (reasoning, rest);
    }
    if let Some(end) = trimmed.find("</think>") {
        let thought = trimmed[..end].trim();
        let rest = &trimmed[end + "</think>".len()..];
        let reasoning = (!thought.is_empty()).then(|| thought.to_string());
        return (reasoning, rest);
    }
    (None, raw)
}

fn parse_tool_call_inner(inner: &str, tools: &[ToolDefinition]) -> Option<(String, String)> {
    if inner.starts_with('{') {
        let doc = json::parse(inner).ok()?;
        let name = doc.get("name")?.as_str()?.to_string();
        let args_val = doc.get("arguments");
        let args_json = match args_val {
            Some(Value::String(s)) => {
                if json::parse(s).is_ok() {
                    s.clone()
                } else {
                    "{}".to_string()
                }
            }
            Some(other) => crate::prompt::grammar::serialize_json_value(other).ok()?,
            None => "{}".to_string(),
        };
        return Some((name, args_json));
    }

    let fn_start = inner.find("<function=")?;
    let after_fn = &inner[fn_start + "<function=".len()..];
    let gt = after_fn.find('>')?;
    let name = after_fn[..gt].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let body_end = after_fn.find("</function>").unwrap_or(after_fn.len());
    let mut body = &after_fn[gt + 1..body_end];
    let param_types = tool_param_types(&name, tools);

    let mut args = BTreeMap::<String, String>::new();
    while let Some(p_start) = body.find("<parameter=") {
        let after_p = &body[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            break;
        };
        let key = after_p[..p_gt].trim().to_string();
        let val_start = &after_p[p_gt + 1..];
        let Some(p_end) = val_start.find("</parameter>") else {
            break;
        };
        let raw_val = val_start[..p_end].trim_matches(|c| c == '\r' || c == '\n');
        let typed = format_param_json(raw_val, param_types.get(&key).map(String::as_str));
        args.insert(key, typed);
        body = &val_start[p_end + "</parameter>".len()..];
    }

    let mut json_out = String::from("{");
    for (i, (k, v)) in args.iter().enumerate() {
        if i > 0 {
            json_out.push(',');
        }
        json_out.push_str(&json::quote(k));
        json_out.push(':');
        json_out.push_str(v);
    }
    json_out.push('}');
    Some((name, json_out))
}

fn tool_param_types(name: &str, tools: &[ToolDefinition]) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Some(tool) = tools.iter().find(|t| t.name == name) else {
        return map;
    };
    let Ok(doc) = json::parse(&tool.parameters_json) else {
        return map;
    };
    if let Some(props) = doc.get("properties").and_then(Value::as_object) {
        for (k, v) in props {
            if let Some(ty) = v.get("type").and_then(Value::as_str) {
                map.insert(k.clone(), ty.to_string());
            }
        }
    }
    map
}

fn format_param_json(raw: &str, declared_type: Option<&str>) -> String {
    let trimmed = raw.trim();
    match declared_type {
        Some("integer" | "number" | "boolean" | "object" | "array" | "null") => {
            if json::parse(trimmed).is_ok() {
                trimmed.to_string()
            } else {
                json::quote(raw)
            }
        }
        Some("string") => json::quote(raw),
        _ => {
            if (trimmed.starts_with('{') || trimmed.starts_with('['))
                && json::parse(trimmed).is_ok()
            {
                trimmed.to_string()
            } else {
                json::quote(raw)
            }
        }
    }
}
