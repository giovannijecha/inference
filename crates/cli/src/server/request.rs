//! Strict request decoding. Unsupported capabilities are not silently mapped
//! to text generation.

use std::collections::BTreeMap;

use inference_core::GenerationOptions;
use inference_wire::json::{self, Value};

use super::error::{ApiError, Result};

struct Fields<'a>(BTreeMap<String, Value<'a>>);

impl<'a> Fields<'a> {
    fn body(body: &'a str) -> Result<Self> {
        Self::from(json::parse(body).map_err(|e| ApiError::bad(e.to_string()))?)
    }

    fn from(value: Value<'a>) -> Result<Self> {
        match value {
            Value::Object(fields) => Ok(Self(fields)),
            _ => Err(ApiError::bad("expected a JSON object")),
        }
    }

    fn take(&mut self, name: &str) -> Option<Value<'a>> {
        self.0.remove(name).filter(|v| !matches!(v, Value::Null))
    }

    fn require(&mut self, name: &str) -> Result<Value<'a>> {
        self.take(name)
            .ok_or_else(|| ApiError::bad(format!("missing {name}")))
    }

    fn text(&mut self, name: &str) -> Result<Option<String>> {
        self.take(name).map(|v| text(v, name)).transpose()
    }

    fn required_text(&mut self, name: &str) -> Result<String> {
        text(self.require(name)?, name)
    }

    fn boolean(&mut self, name: &str) -> Result<Option<bool>> {
        self.take(name)
            .map(|v| match v {
                Value::Bool(flag) => Ok(flag),
                _ => Err(ApiError::bad(format!("{name} must be a boolean"))),
            })
            .transpose()
    }

    fn number<T: std::str::FromStr>(&mut self, name: &str) -> Result<Option<T>> {
        self.take(name)
            .map(|v| match v {
                Value::Number(n) => n
                    .parse()
                    .map_err(|_| ApiError::bad(format!("invalid {name}"))),
                _ => Err(ApiError::bad(format!("{name} must be a number"))),
            })
            .transpose()
    }

    fn finish(self) -> Result<()> {
        if let Some(name) = self.0.keys().next() {
            return Err(ApiError::unsupported(format!("unsupported field {name}")));
        }
        Ok(())
    }
}

fn text(value: Value<'_>, name: &str) -> Result<String> {
    match value {
        Value::String(value) => Ok(value),
        _ => Err(ApiError::bad(format!("{name} must be text"))),
    }
}

fn model(fields: &mut Fields<'_>, expected: &str) -> Result<()> {
    if fields.required_text("model")? != expected {
        return Err(ApiError::new(404, "model_not_found", "model is not loaded"));
    }
    Ok(())
}

fn generation(
    fields: &mut Fields<'_>,
    mut options: GenerationOptions,
    native: bool,
) -> Result<GenerationOptions> {
    if let Some(n) = fields.number("max_output_tokens")? {
        options.max_new_tokens = n;
    }
    if let Some(t) = fields.number("temperature")? {
        options.sampling.temperature = t;
    }
    if let Some(p) = fields.number("top_p")? {
        options.sampling.top_p = p;
    }
    if native {
        if let Some(k) = fields.number("top_k")? {
            options.sampling.top_k = k;
        }
        if let Some(seed) = fields.number("seed")? {
            options.sampling.seed = seed;
        }
    }
    if options.max_new_tokens == 0
        || !options.sampling.temperature.is_finite()
        || options.sampling.temperature < 0.0
        || !options.sampling.top_p.is_finite()
        || options.sampling.top_p <= 0.0
        || options.sampling.top_p > 1.0
    {
        return Err(ApiError::bad("invalid generation options"));
    }
    Ok(options)
}

pub(super) struct CreateSession {
    pub context: usize,
    pub system: Option<String>,
}

pub(super) fn create_session(
    body: &str,
    expected_model: &str,
    cap: usize,
) -> Result<CreateSession> {
    let mut fields = Fields::body(body)?;
    model(&mut fields, expected_model)?;
    let context = fields.number("context")?.unwrap_or(cap);
    if context == 0 || context > cap {
        return Err(ApiError::bad("session context exceeds server capacity"));
    }
    let system = fields.text("system")?;
    fields.finish()?;
    Ok(CreateSession { context, system })
}

pub(super) struct Turn {
    pub user: String,
    pub stream: bool,
    pub options: GenerationOptions,
}

pub(super) fn turn(body: &str, defaults: GenerationOptions) -> Result<Turn> {
    let mut fields = Fields::body(body)?;
    let user = fields.required_text("user")?;
    let stream = fields.boolean("stream")?.unwrap_or(false);
    let options = generation(&mut fields, defaults, true)?;
    fields.finish()?;
    Ok(Turn {
        user,
        stream,
        options,
    })
}

pub(super) fn empty(body: &str) -> Result<()> {
    Fields::body(body)?.finish()
}

pub(super) struct Responses {
    pub system: Option<String>,
    pub history: Vec<(String, String)>,
    pub turn: Turn,
}

pub(super) fn responses(
    body: &str,
    expected_model: &str,
    defaults: GenerationOptions,
) -> Result<Responses> {
    let mut fields = Fields::body(body)?;
    model(&mut fields, expected_model)?;
    let instructions = fields.text("instructions")?;
    let (system, history, user) = input(fields.require("input")?, instructions)?;
    let stream = fields.boolean("stream")?.unwrap_or(false);
    let options = generation(&mut fields, defaults, false)?;
    text_only(&mut fields)?;
    fields.finish()?;
    Ok(Responses {
        system,
        history,
        turn: Turn {
            user,
            stream,
            options,
        },
    })
}

fn text_only(fields: &mut Fields<'_>) -> Result<()> {
    if fields.boolean("store")? == Some(true) {
        return Err(ApiError::unsupported(
            "Responses storage is not supported; use native sessions",
        ));
    }
    if let Some(tools) = fields.take("tools")
        && !matches!(tools, Value::Array(items) if items.is_empty())
    {
        return Err(ApiError::unsupported("tool calling is not supported"));
    }
    if let Some(choice) = fields.text("tool_choice")?
        && !matches!(choice.as_str(), "auto" | "none")
    {
        return Err(ApiError::unsupported("tool calling is not supported"));
    }
    // With no tools, parallel tool calls have no effect.
    fields.boolean("parallel_tool_calls")?;
    if let Some(reasoning) = fields.take("reasoning") {
        let mut reasoning = Fields::from(reasoning)?;
        for key in ["effort", "summary"] {
            if reasoning.text(key)?.is_some_and(|value| value != "none") {
                return Err(ApiError::unsupported("reasoning mode is not supported"));
            }
        }
        reasoning.finish()?;
    }
    if let Some(include) = fields.take("include") {
        let Value::Array(include) = include else {
            return Err(ApiError::bad("include must be an array"));
        };
        for field in include {
            // There are no reasoning items to include in a plain text reply.
            if text(field, "include")? != "reasoning.encrypted_content" {
                return Err(ApiError::unsupported("unsupported response inclusion"));
            }
        }
    }
    if let Some(format) = fields.take("text") {
        let mut format = Fields::from(format)?;
        if let Some(value) = format.take("format") {
            let mut value = Fields::from(value)?;
            if value.required_text("type")? != "text" {
                return Err(ApiError::unsupported("only plain text output is supported"));
            }
            value.finish()?;
        }
        format.finish()?;
    }
    // Cache affinity and client metadata are optional routing hints, not
    // session identifiers. This transient path neither stores nor logs them.
    fields.text("prompt_cache_key")?;
    if let Some(metadata) = fields.take("client_metadata") {
        for (_, value) in Fields::from(metadata)?.0 {
            text(value, "client_metadata value")?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
}

type TextInput = (Option<String>, Vec<(String, String)>, String);

fn input(value: Value<'_>, mut system: Option<String>) -> Result<TextInput> {
    if let Value::String(user) = value {
        return Ok((system, Vec::new(), user));
    }
    let Value::Array(items) = value else {
        return Err(ApiError::bad(
            "input must be text or an array of text messages",
        ));
    };
    let mut messages: Vec<(Role, String)> = Vec::new();
    for item in items {
        let (role, content) = message(item)?;
        if role == Role::System {
            if !messages.is_empty() {
                return Err(ApiError::unsupported(
                    "instructions must precede conversation turns",
                ));
            }
            join(&mut system, content);
        } else if let Some((last_role, last)) = messages.last_mut()
            && *last_role == role
        {
            // Adjacent text messages of the same role are one logical turn.
            join_text(last, &content);
        } else {
            messages.push((role, content));
        }
    }
    let (Role::User, user) = messages
        .pop()
        .ok_or_else(|| ApiError::bad("input has no user message"))?
    else {
        return Err(ApiError::bad("input must end with a user message"));
    };
    if !messages.len().is_multiple_of(2) {
        return Err(ApiError::bad(
            "input must contain complete prior user/assistant turns",
        ));
    }
    let mut history = Vec::with_capacity(messages.len() / 2);
    let mut messages = messages.into_iter();
    while let Some(pair) = messages.next() {
        let (Role::User, user) = pair else {
            return Err(ApiError::bad(
                "input must alternate user and assistant turns",
            ));
        };
        let Some((Role::Assistant, assistant)) = messages.next() else {
            return Err(ApiError::bad(
                "input must alternate user and assistant turns",
            ));
        };
        history.push((user, assistant));
    }
    Ok((system, history, user))
}

fn message(value: Value<'_>) -> Result<(Role, String)> {
    let mut fields = Fields::from(value)?;
    if fields.text("type")?.is_some_and(|kind| kind != "message") {
        return Err(ApiError::unsupported(
            "only text message input items are supported",
        ));
    }
    let role = match fields.required_text("role")?.as_str() {
        "system" | "developer" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        _ => return Err(ApiError::unsupported("unsupported message role")),
    };
    let content = content(fields.require("content")?, role)?;
    fields.text("id")?;
    if fields
        .text("status")?
        .is_some_and(|status| !matches!(status.as_str(), "completed" | "incomplete"))
    {
        return Err(ApiError::unsupported(
            "only finalized text history messages are supported",
        ));
    }
    fields.finish()?;
    Ok((role, content))
}

fn content(value: Value<'_>, role: Role) -> Result<String> {
    if let Value::String(value) = value {
        return Ok(value);
    }
    let Value::Array(parts) = value else {
        return Err(ApiError::bad(
            "message content must be text or an array of text parts",
        ));
    };
    let mut out = String::new();
    for part in parts {
        let mut part = Fields::from(part)?;
        let kind = part.required_text("type")?;
        if kind != "input_text" && !(role == Role::Assistant && kind == "output_text") {
            return Err(ApiError::unsupported(
                "only plain text content parts are supported",
            ));
        }
        out.push_str(&part.required_text("text")?);
        for metadata in ["annotations", "logprobs"] {
            if let Some(value) = part.take(metadata)
                && !matches!(value, Value::Array(items) if items.is_empty())
            {
                return Err(ApiError::unsupported(
                    "text annotations and logprobs are not supported",
                ));
            }
        }
        part.finish()?;
    }
    Ok(out)
}

fn join(target: &mut Option<String>, content: String) {
    if let Some(target) = target {
        join_text(target, &content);
    } else {
        *target = Some(content);
    }
}

fn join_text(target: &mut String, content: &str) {
    target.push_str("\n\n");
    target.push_str(content);
}

#[cfg(test)]
mod tests;
