//! Model-based chat prompt formatting and tool calling.

pub use crate::prompt::tools::{
    ChatMessage, ChatRole, ParsedAssistantOutput, ToolCall, ToolChoice, ToolDefinition,
    parse_assistant_output,
};
use crate::{Model, Result};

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
    crate::prompt::tools::format_chat_prompt_with_prefix(
        model.tokenizer(),
        model.chat_template().ok(),
        messages,
        tools,
        tool_choice,
        enable_thinking,
    )
}
