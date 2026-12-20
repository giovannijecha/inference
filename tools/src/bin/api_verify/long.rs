//! A populated long Responses request with caller-supplied history.

use super::{VerifyResult, http, options, require};
use inference_engine::{Model, json};
use inference_server::Server;

pub(super) fn run(
    model: &Model,
    server: &mut Server,
    listener: &std::net::TcpListener,
) -> VerifyResult<()> {
    let mut prompt = String::new();
    let sentence = "The archive contains numbered drawers with letters, maps, and notes. ";
    while model.tokenizer().encode(&prompt)?.len() < 3_800 {
        prompt.push_str(sentence);
    }
    let history = [("Start a numbered list.", "1. one")];
    let mut direct = model.conversation(4_096, None)?;
    let expected = direct.reply_with_history(&history, &prompt, options(12), |_| Ok(()))?;
    let body = format!(
        "{{\"model\":\"api-long\",\"input\":[{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}],\"max_output_tokens\":12}}",
        json::quote(history[0].0),
        json::quote(history[0].1),
        json::quote(&prompt),
    );
    for pass in 0..2 {
        let response = http::served(server, listener, "POST", "/v1/responses", Some(&body))?;
        require(
            response.status == 200,
            format!(
                "long Responses returned {}: {}",
                response.status, response.body
            ),
        )?;
        let value = response.json()?;
        let json::Value::Array(output) = value.field("output")? else {
            return Err("missing long output".into());
        };
        let json::Value::Array(content) = output
            .first()
            .ok_or("empty long output")?
            .field("content")?
        else {
            return Err("missing long content".into());
        };
        let actual = http::string(content.first().ok_or("empty long content")?.field("text")?)?;
        require(
            actual == expected.text,
            "long Responses text differs from direct generation",
        )?;
        let usage = value.field("usage")?;
        let input = http::number(usage.field("input_tokens")?)?;
        let cached = http::number(
            usage
                .field("input_tokens_details")?
                .field("cached_tokens")?,
        )?;
        require(
            cached <= input && input == expected.input_tokens + expected.cached_tokens,
            "long input occupancy differs",
        )?;
        require(
            http::number(usage.field("output_tokens")?)? == expected.tokens.len(),
            "long output usage differs",
        )?;
        if pass == 1 && model.device_memory()?.is_some() {
            require(
                cached > 0,
                "repeated long Responses did not import a shared prefix",
            )?;
        }
    }
    Ok(())
}
