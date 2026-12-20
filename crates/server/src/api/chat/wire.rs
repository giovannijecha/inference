//! OpenAI Chat Completions wire shapes.

use inference_engine::{
    Generation, StopReason, json,
    tools::{ToolCall, ToolDefinition, parse_assistant_output},
};

pub(super) fn format_completion_json(
    id: &str,
    created: u64,
    model: &str,
    profile: &str,
    output: &Generation,
    tools: &[ToolDefinition],
    is_json_constrained: bool,
) -> String {
    let parsed = if is_json_constrained {
        inference_engine::tools::ParsedAssistantOutput {
            content: output.text.clone(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    } else {
        parse_assistant_output(&output.text, tools)
    };
    let finish_reason = if !parsed.tool_calls.is_empty() {
        "tool_calls"
    } else if output.stop_reason == StopReason::TokenLimit {
        "length"
    } else {
        "stop"
    };
    let content_field = if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
        "null".to_string()
    } else {
        json::quote(&parsed.content)
    };
    let reasoning_field = match &parsed.reasoning_content {
        Some(r) => format!(r#","reasoning_content":{}"#, json::quote(r)),
        None => String::new(),
    };
    let tool_calls_field = if parsed.tool_calls.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = parsed.tool_calls.iter().map(format_tool_call).collect();
        format!(r#","tool_calls":[{}]"#, items.join(","))
    };
    let prompt_tokens = output.input_tokens;
    let cached_tokens = output.cached_tokens;
    let completion_tokens = output.tokens.len();
    let total_tokens = prompt_tokens + completion_tokens;
    format!(
        r#"{{"id":{},"object":"chat.completion","created":{created},"model":{},"profile":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{content_field}{reasoning_field}{tool_calls_field}}},"finish_reason":"{finish_reason}"}}],"usage":{{"prompt_tokens":{prompt_tokens},"completion_tokens":{completion_tokens},"total_tokens":{total_tokens},"prompt_tokens_details":{{"cached_tokens":{cached_tokens}}}}}}}"#,
        json::quote(id),
        json::quote(model),
        json::quote(profile),
    )
}

fn format_tool_call(tc: &ToolCall) -> String {
    format!(
        r#"{{"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
        json::quote(&tc.id),
        json::quote(&tc.name),
        json::quote(&tc.arguments_json),
    )
}

pub(super) fn format_sse_chunk(
    id: &str,
    created: u64,
    model: &str,
    profile: &str,
    delta_json: &str,
    finish_reason: Option<&str>,
    usage_json: Option<&str>,
) -> String {
    let fr = match finish_reason {
        Some(r) => json::quote(r),
        None => "null".to_string(),
    };
    let usage = match usage_json {
        Some(u) => format!(r#","usage":{u}"#),
        None => String::new(),
    };
    format!(
        r#"{{"id":{},"object":"chat.completion.chunk","created":{created},"model":{},"profile":{},"choices":[{{"index":0,"delta":{delta_json},"finish_reason":{fr}}}]{usage}}}"#,
        json::quote(id),
        json::quote(model),
        json::quote(profile),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_sse_usage_chunk(
    id: &str,
    created: u64,
    model: &str,
    profile: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
) -> String {
    let total_tokens = prompt_tokens + completion_tokens;
    format!(
        r#"{{"id":{},"object":"chat.completion.chunk","created":{created},"model":{},"profile":{},"choices":[],"usage":{{"prompt_tokens":{prompt_tokens},"completion_tokens":{completion_tokens},"total_tokens":{total_tokens},"prompt_tokens_details":{{"cached_tokens":{cached_tokens}}}}}}}"#,
        json::quote(id),
        json::quote(model),
        json::quote(profile),
    )
}
