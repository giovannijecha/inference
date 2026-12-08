//! Populated native HTTP session against the independently checked 4096 limit.

use std::net::TcpListener;

use inference_cli::server::Server;
use inference_core::{Generation, Model, Tokenizer};
use inference_wire::json::{self, Value};

use super::{VerifyResult, http, options, require};

const CONTEXT: usize = 4096;
const START: u32 = 124_899;
const END: u32 = 124_900;
const THINK: u32 = 124_901;
const END_THINK: u32 = 124_902;

// Independent framing for the pinned profile, matching the prior long-chat
// verifier rather than consulting the conversation's committed history.
fn turn(tokenizer: &Tokenizer, user: &str) -> VerifyResult<Vec<u32>> {
    let mut ids = vec![START];
    ids.extend(tokenizer.encode(&format!("user\n{user}"))?);
    ids.push(END);
    ids.extend(tokenizer.encode("\n")?);
    ids.push(START);
    ids.extend(tokenizer.encode("assistant\n")?);
    ids.extend([THINK, END_THINK]);
    Ok(ids)
}

fn closing(tokenizer: &Tokenizer) -> VerifyResult<Vec<u32>> {
    let mut ids = vec![END];
    ids.extend(tokenizer.encode("\n")?);
    Ok(ids)
}

fn filling_message(tokenizer: &Tokenizer, target: usize) -> VerifyResult<String> {
    let message =
        |count: usize| format!("Additional notes:{}\nReply only OK.", " note".repeat(count));
    let base = turn(tokenizer, &message(0))?.len();
    let estimate = target
        .checked_sub(base)
        .ok_or("insufficient space for final user frame")?;
    for count in estimate.saturating_sub(16)..=estimate + 16 {
        let text = message(count);
        if turn(tokenizer, &text)?.len() == target {
            return Ok(text);
        }
    }
    Err("could not construct exact final-turn input budget".into())
}

fn reply_body(user: &str, max_output_tokens: usize, stream: bool) -> String {
    format!(
        "{{\"user\":{},\"max_output_tokens\":{max_output_tokens},\"stream\":{stream}}}",
        json::quote(user),
    )
}

fn number(value: &Value<'_>, name: &str) -> VerifyResult<usize> {
    http::number(value.field(name)?)
}

fn verify_result(
    value: &Value<'_>,
    expected: &Generation,
    cached: usize,
    position: usize,
) -> VerifyResult<()> {
    require(
        value.field("token_ids")?.ids()? == expected.tokens,
        "native IDs differ",
    )?;
    require(
        http::string(value.field("text")?)? == expected.text,
        "native text differs",
    )?;
    require(
        number(value, "input_tokens")? == expected.input_tokens,
        "new input usage differs",
    )?;
    require(
        number(value, "output_tokens")? == expected.tokens.len(),
        "output usage differs",
    )?;
    require(
        number(value, "cached_tokens")? == cached,
        "cached input usage differs",
    )?;
    require(
        number(value, "position")? == position,
        "native position differs",
    )?;
    require(
        number(value, "remaining")? == CONTEXT - position,
        "native remaining differs",
    )?;
    Ok(())
}

fn verify_reply(
    response: &http::Response,
    expected: &Generation,
    cached: usize,
    position: usize,
    stream: bool,
) -> VerifyResult<()> {
    if stream {
        let frames = response.frames()?;
        require(
            frames
                .first()
                .is_some_and(|(name, _)| name == "session.started"),
            "missing stream start",
        )?;
        require(
            frames
                .last()
                .is_some_and(|(name, _)| name == "session.completed"),
            "missing stream terminal",
        )?;
        let mut text = String::new();
        for (index, (name, data)) in frames.iter().enumerate() {
            let event = json::parse(data)?;
            require(
                number(&event, "sequence_number")? == index,
                "stream sequence gap",
            )?;
            if name == "text.delta" {
                text.push_str(http::string(event.field("delta")?)?);
            }
        }
        require(text == expected.text, "stream deltas differ")?;
        let last = json::parse(&frames.last().ok_or("missing terminal")?.1)?;
        verify_result(last.field("result")?, expected, cached, position)
    } else {
        require(
            response.status == 200 && response.content_type.starts_with("application/json"),
            "expected successful JSON reply",
        )?;
        verify_result(&response.json()?, expected, cached, position)
    }
}

pub(super) fn run(
    model: &Model,
    server: &mut Server<'_>,
    listener: &TcpListener,
) -> VerifyResult<()> {
    require(
        model.context_limit() >= CONTEXT,
        "verified context is below the 4096-token API regression",
    )?;
    let tokenizer = model.tokenizer();
    let created = http::served(
        server,
        listener,
        "POST",
        "/v1/sessions",
        Some(r#"{"model":"api-long","context":4096,"system":"Answer briefly."}"#),
    )?;
    require(created.status == 201, "long session creation failed")?;
    let created = created.json()?;
    let id = http::string(created.field("id")?)?.to_owned();
    require(
        number(&created, "position")? == 0,
        "long session is not empty",
    )?;
    let path = format!("/v1/sessions/{id}/turns");
    let metadata_path = format!("/v1/sessions/{id}");
    let mut direct = model.conversation(CONTEXT, Some("Answer briefly."))?;

    let mut first =
        String::from("The project codeword is plum. The following notes are unrelated.\n");
    for index in 0..100 {
        first.push_str(&format!(
            "Note {index}: an archive contains maps, letters and records.\n"
        ));
    }
    first.push_str("Remember the codeword. Reply only OK.");
    let first_result = direct.reply(&first, options(12), |_| Ok(()))?;
    require(
        direct.position() > 1024 && direct.position() < 3072,
        "first turn did not populate context",
    )?;
    let first_http = http::served(
        server,
        listener,
        "POST",
        &path,
        Some(&reply_body(&first, 12, false)),
    )?;
    verify_reply(&first_http, &first_result, 0, direct.position(), false)?;
    println!(
        "first_position={} first_input={}",
        direct.position(),
        first_result.input_tokens
    );

    let user = "What is the project codeword? Reply with one word.";
    let cached = direct.position();
    let second_result = direct.reply(user, options(12), |_| Ok(()))?;
    require(
        second_result.input_tokens == turn(tokenizer, user)?.len(),
        "cached suffix input differs",
    )?;
    let second_http = http::served(
        server,
        listener,
        "POST",
        &path,
        Some(&reply_body(user, 12, true)),
    )?;
    verify_reply(
        &second_http,
        &second_result,
        cached,
        direct.position(),
        true,
    )?;
    println!(
        "cached_before={} second_input={} second_position={}",
        cached,
        second_result.input_tokens,
        direct.position()
    );

    let close = closing(tokenizer)?;
    let input_budget = direct
        .remaining()
        .checked_sub(close.len() + 1)
        .ok_or("no final-turn capacity")?;
    let final_user = filling_message(tokenizer, input_budget)?;
    let final_cached = direct.position();
    let final_result = direct.reply(&final_user, options(1), |_| Ok(()))?;
    require(
        final_result.input_tokens == input_budget && direct.remaining() <= 1,
        "final turn did not fill context",
    )?;
    let final_http = http::served(
        server,
        listener,
        "POST",
        &path,
        Some(&reply_body(&final_user, 1, false)),
    )?;
    verify_reply(
        &final_http,
        &final_result,
        final_cached,
        direct.position(),
        false,
    )?;
    let full_position = direct.position();
    println!(
        "final_position={} remaining={} final_output={}",
        full_position,
        direct.remaining(),
        final_result.tokens.len()
    );

    let rejected = http::served(
        server,
        listener,
        "POST",
        &path,
        Some(&reply_body("Next", 1, true)),
    )?;
    require(
        rejected.status == 400 && rejected.content_type.starts_with("application/json"),
        "full context was not rejected before SSE",
    )?;
    let rejected = rejected.json()?;
    require(
        http::string(rejected.field("error")?.field("code")?)? == "invalid_request",
        "wrong full-context error",
    )?;
    let metadata = http::served(server, listener, "GET", &metadata_path, None)?;
    require(
        metadata.status == 200,
        "metadata unavailable after rejection",
    )?;
    let metadata = metadata.json()?;
    require(
        number(&metadata, "position")? == full_position && metadata.field("valid")?.boolean()?,
        "rejection changed session",
    )?;
    let history = direct.history().to_vec();
    require(
        direct.reply("Next", options(1), |_| Ok(())).is_err() && direct.history() == history,
        "direct rejection changed transcript",
    )?;

    let reset = http::served(
        server,
        listener,
        "POST",
        &format!("{metadata_path}/reset"),
        Some("{}"),
    )?;
    require(reset.status == 200, "long session reset failed")?;
    let reset = reset.json()?;
    require(
        number(&reset, "position")? == 0
            && number(&reset, "remaining")? == CONTEXT
            && reset.field("valid")?.boolean()?,
        "reset did not restore capacity",
    )?;
    let deleted = http::served(server, listener, "DELETE", &metadata_path, None)?;
    require(
        deleted.status == 200 && deleted.json()?.field("deleted")?.boolean()?,
        "long session delete failed",
    )?;
    let gone = http::served(server, listener, "GET", &metadata_path, None)?;
    require(
        gone.status == 404
            && http::string(gone.json()?.field("error")?.field("code")?)? == "session_not_found",
        "deleted long session remains addressable",
    )?;
    Ok(())
}
