use super::*;

use inference_core::StopReason;
use inference_wire::json::{self, Value};

fn field_text<'a>(value: &'a Value<'_>, key: &str) -> VerifyResult<&'a str> {
    http::string(value.field(key)?)
}

fn field_number(value: &Value<'_>, key: &str) -> VerifyResult<usize> {
    http::number(value.field(key)?)
}

fn json_response(response: &http::Response, status: u16) -> VerifyResult<Value<'_>> {
    require(
        response.status == status,
        format!(
            "HTTP status {} instead of {status}: {}",
            response.status, response.body
        ),
    )?;
    require(
        response.content_type.starts_with("application/json"),
        "expected JSON before streaming headers",
    )?;
    response.json()
}

fn check_error(response: &http::Response, status: u16, code: &str) -> VerifyResult<()> {
    let value = json_response(response, status)?;
    require(
        field_text(value.field("error")?, "code")? == code,
        format!("expected error code {code}"),
    )
}

fn native(
    model: &Model,
    server: &mut Server<'_>,
    listener: &std::net::TcpListener,
) -> VerifyResult<()> {
    let health = http::served(server, listener, "GET", "/health", None)?;
    let value = json_response(&health, 200)?;
    require(
        field_text(&value, "model")? == "api-verify",
        "health model mismatch",
    )?;
    require(
        field_number(&value, "sessions")? == 0,
        "initial session count",
    )?;
    require(
        field_number(&value, "session_limit")? == 2,
        "session limit mismatch",
    )?;
    let models = http::served(server, listener, "GET", "/v1/models", None)?;
    require(
        json_response(&models, 200)?.field("data").is_ok(),
        "models list missing",
    )?;

    let created = http::served(
        server,
        listener,
        "POST",
        "/v1/sessions",
        Some(r#"{"model":"api-verify","context":256,"system":"Guide"}"#),
    )?;
    let session = json_response(&created, 201)?;
    let id = field_text(&session, "id")?.to_owned();
    require(
        field_number(&session, "position")? == 0,
        "new session is not empty",
    )?;
    require(session.field("valid")?.boolean()?, "new session is invalid")?;
    check_error(
        &http::served(
            server,
            listener,
            "POST",
            "/v1/sessions",
            Some(r#"{"model":"api-verify","context":257}"#),
        )?,
        400,
        "invalid_request",
    )?;
    let second = http::served(
        server,
        listener,
        "POST",
        "/v1/sessions",
        Some(r#"{"model":"api-verify","context":256}"#),
    )?;
    let second_id = field_text(&json_response(&second, 201)?, "id")?.to_owned();
    require(id != second_id, "session IDs are not unique")?;
    check_error(
        &http::served(
            server,
            listener,
            "POST",
            "/v1/sessions",
            Some(r#"{"model":"api-verify"}"#),
        )?,
        409,
        "session_limit",
    )?;

    let mut direct = model.conversation(256, Some("Guide"))?;
    let first = direct.reply("Hi", options(4), |_| Ok(()))?;
    let path = format!("/v1/sessions/{id}/turns");
    let response = http::served(
        server,
        listener,
        "POST",
        &path,
        Some(r#"{"user":"Hi","max_output_tokens":4}"#),
    )?;
    let result = json_response(&response, 200)?;
    require(
        result.field("token_ids")?.ids()? == first.tokens,
        "first native IDs differ",
    )?;
    require(
        field_text(&result, "text")? == first.text,
        "first native text differs",
    )?;
    require(
        field_number(&result, "input_tokens")? == first.input_tokens,
        "first input usage differs",
    )?;
    require(
        field_number(&result, "output_tokens")? == first.tokens.len(),
        "first output usage differs",
    )?;
    require(
        field_number(&result, "cached_tokens")? == 0,
        "first turn unexpectedly cached",
    )?;
    require(
        field_number(&result, "position")? == direct.position(),
        "first position differs",
    )?;

    let before = direct.position();
    let turn = direct.reply("Città 東京", options(4), |_| Ok(()))?;
    let response = http::served(
        server,
        listener,
        "POST",
        &path,
        Some(r#"{"user":"Città 東京","max_output_tokens":4,"stream":true}"#),
    )?;
    let frames = response.frames()?;
    require(
        frames
            .first()
            .is_some_and(|(name, _)| name == "session.started"),
        "missing native start",
    )?;
    require(
        frames
            .last()
            .is_some_and(|(name, _)| name == "session.completed"),
        "missing native terminal",
    )?;
    let mut deltas = String::new();
    for (index, (name, data)) in frames.iter().enumerate() {
        let event = json::parse(data)?;
        require(
            field_number(&event, "sequence_number")? == index,
            "native SSE sequence gap",
        )?;
        if name == "text.delta" {
            deltas.push_str(field_text(&event, "delta")?);
        }
    }
    require(deltas == turn.text, "native SSE UTF-8 deltas differ")?;
    let final_event = json::parse(&frames.last().ok_or("missing native terminal")?.1)?;
    let final_result = final_event.field("result")?;
    require(
        final_result.field("token_ids")?.ids()? == turn.tokens,
        "stream native IDs differ",
    )?;
    require(
        field_number(final_result, "input_tokens")? == turn.input_tokens,
        "stream input usage differs",
    )?;
    require(
        field_number(final_result, "cached_tokens")? == before,
        "cached token count differs",
    )?;
    require(
        field_number(final_result, "position")? == direct.position(),
        "stream position differs",
    )?;

    let metadata_path = format!("/v1/sessions/{id}");
    let metadata = http::served(server, listener, "GET", &metadata_path, None)?;
    let metadata = json_response(&metadata, 200)?;
    require(
        field_number(&metadata, "position")? == direct.position(),
        "session metadata position differs",
    )?;
    let second_metadata = http::served(
        server,
        listener,
        "GET",
        &format!("/v1/sessions/{second_id}"),
        None,
    )?;
    require(
        field_number(&json_response(&second_metadata, 200)?, "position")? == 0,
        "sessions share transcript state",
    )?;

    for body in [
        r#"{"user":"No","max_output_tokens":256,"stream":true}"#,
        r#"{"user":"No","temperature":-1,"stream":true}"#,
    ] {
        check_error(
            &http::served(server, listener, "POST", &path, Some(body))?,
            400,
            "invalid_request",
        )?;
    }
    let metadata = http::served(server, listener, "GET", &metadata_path, None)?;
    require(
        field_number(&json_response(&metadata, 200)?, "position")? == direct.position(),
        "rejected request changed transcript",
    )?;

    let reset = http::served(
        server,
        listener,
        "POST",
        &format!("{metadata_path}/reset"),
        Some("{}"),
    )?;
    let reset = json_response(&reset, 200)?;
    require(
        field_number(&reset, "position")? == 0 && reset.field("valid")?.boolean()?,
        "reset failed",
    )?;
    let replay = http::served(
        server,
        listener,
        "POST",
        &path,
        Some(r#"{"user":"Hi","max_output_tokens":4}"#),
    )?;
    let replay = json_response(&replay, 200)?;
    require(
        replay.field("token_ids")?.ids()? == first.tokens,
        "reset did not replay same IDs",
    )?;
    for session_id in [&id, &second_id] {
        check_deleted(server, listener, session_id)?;
    }
    let health = http::served(server, listener, "GET", "/health", None)?;
    require(
        field_number(&json_response(&health, 200)?, "sessions")? == 0,
        "deleted session still counted",
    )?;
    Ok(())
}

fn check_deleted(
    server: &mut Server<'_>,
    listener: &std::net::TcpListener,
    id: &str,
) -> VerifyResult<()> {
    let path = format!("/v1/sessions/{id}");
    let deleted = http::served(server, listener, "DELETE", &path, None)?;
    require(
        json_response(&deleted, 200)?.field("deleted")?.boolean()?,
        "delete failed",
    )?;
    check_error(
        &http::served(server, listener, "GET", &path, None)?,
        404,
        "session_not_found",
    )
}

fn responses(
    model: &Model,
    server: &mut Server<'_>,
    listener: &std::net::TcpListener,
) -> VerifyResult<()> {
    let mut direct = model.conversation(256, Some("Guide"))?;
    let first = direct.reply("Hi", options(4), |_| Ok(()))?;
    let body =
        r#"{"model":"api-verify","instructions":"Guide","input":"Hi","max_output_tokens":4}"#;
    let response = http::served(server, listener, "POST", "/v1/responses", Some(body))?;
    let value = json_response(&response, 200)?;
    let expected_status = if first.stop_reason == StopReason::TokenLimit {
        "incomplete"
    } else {
        "completed"
    };
    require(
        field_text(&value, "status")? == expected_status,
        "Responses nonstream status differs",
    )?;
    check_response(&value, &first)?;

    let history = [("Hi", "Hello")];
    let mut direct = model.conversation(256, Some("Guide"))?;
    let expected = direct.reply_with_history(&history, "Città 東京", options(4), |_| Ok(()))?;
    let body = r#"{"model":"api-verify","input":[{"role":"system","content":"Guide"},{"role":"user","content":"Hi"},{"role":"assistant","content":[{"type":"output_text","text":"Hello"}]},{"role":"user","content":[{"type":"input_text","text":"Città 東京"}]}],"max_output_tokens":4,"stream":true}"#;
    let response = http::served(server, listener, "POST", "/v1/responses", Some(body))?;
    let frames = response.frames()?;
    require(
        frames
            .first()
            .is_some_and(|(name, _)| name == "response.created"),
        "missing Responses start",
    )?;
    let terminal = if expected.stop_reason == StopReason::TokenLimit {
        "response.incomplete"
    } else {
        "response.completed"
    };
    require(
        frames.last().is_some_and(|(name, _)| name == terminal),
        "Responses terminal status differs",
    )?;
    let mut deltas = String::new();
    for (index, (name, data)) in frames.iter().enumerate() {
        let event = json::parse(data)?;
        require(
            field_number(&event, "sequence_number")? == index,
            "Responses SSE sequence gap",
        )?;
        if name == "response.output_text.delta" {
            deltas.push_str(field_text(&event, "delta")?);
        }
    }
    require(deltas == expected.text, "Responses SSE UTF-8 deltas differ")?;
    let last = json::parse(&frames.last().ok_or("missing Responses terminal")?.1)?;
    check_response(last.field("response")?, &expected)?;
    Ok(())
}

fn check_response(value: &Value<'_>, expected: &inference_core::Generation) -> VerifyResult<()> {
    let Value::Array(output) = value.field("output")? else {
        return Err("Responses output is not an array".into());
    };
    let Value::Array(content) = output
        .first()
        .ok_or("Responses output is empty")?
        .field("content")?
    else {
        return Err("Responses content is not an array".into());
    };
    require(
        field_text(content.first().ok_or("Responses content is empty")?, "text")? == expected.text,
        "Responses text differs",
    )?;
    let usage = value.field("usage")?;
    require(
        field_number(usage, "input_tokens")? == expected.input_tokens,
        "Responses input usage differs",
    )?;
    require(
        field_number(usage, "output_tokens")? == expected.tokens.len(),
        "Responses output usage differs",
    )?;
    require(
        field_number(usage, "total_tokens")? == expected.input_tokens + expected.tokens.len(),
        "Responses total usage differs",
    )
}

fn errors(server: &mut Server<'_>, listener: &std::net::TcpListener) -> VerifyResult<()> {
    let cases = [
        (
            r#"{"model":"missing","input":"Hi"}"#,
            404,
            "model_not_found",
        ),
        (
            r#"{"model":"api-verify","input":"Hi","tools":[{"type":"function"}]}"#,
            400,
            "unsupported_request",
        ),
        (
            r#"{"model":"api-verify","input":[{"role":"user","content":[{"type":"input_image","image_url":"local"}]}]}"#,
            400,
            "unsupported_request",
        ),
        (
            r#"{"model":"api-verify","input":[{"role":"assistant","content":"No"}]}"#,
            400,
            "invalid_request",
        ),
        (
            r#"{"model":"api-verify","input":"Hi","max_output_tokens":256,"stream":true}"#,
            400,
            "invalid_request",
        ),
        (
            r#"{"model":"api-verify","input":"Hi","top_p":0,"stream":true}"#,
            400,
            "invalid_request",
        ),
    ];
    for (body, status, code) in cases {
        check_error(
            &http::served(server, listener, "POST", "/v1/responses", Some(body))?,
            status,
            code,
        )?;
    }
    Ok(())
}

pub(super) fn run(
    model: &Model,
    server: &mut Server<'_>,
    listener: &std::net::TcpListener,
) -> VerifyResult<()> {
    native(model, server, listener)?;
    responses(model, server, listener)?;
    errors(server, listener)
}
