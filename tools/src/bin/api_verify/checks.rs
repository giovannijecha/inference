use super::*;

use inference_engine::StopReason;
use inference_engine::json::{self, Value};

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

fn responses(
    model: &Model,
    server: &mut Server,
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

fn check_response(value: &Value<'_>, expected: &inference_engine::Generation) -> VerifyResult<()> {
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
        field_number(usage, "input_tokens")?
            + field_number(usage.field("input_tokens_details")?, "cached_tokens")?
            == expected.input_tokens + expected.cached_tokens,
        "Responses input occupancy differs",
    )?;
    require(
        field_number(usage, "output_tokens")? == expected.tokens.len(),
        "Responses output usage differs",
    )?;
    require(
        field_number(usage, "total_tokens")?
            == field_number(usage, "input_tokens")? + expected.tokens.len(),
        "Responses total usage differs",
    )
}

fn errors(server: &mut Server, listener: &std::net::TcpListener) -> VerifyResult<()> {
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
    server: &mut Server,
    listener: &std::net::TcpListener,
) -> VerifyResult<()> {
    removed_routes(server, listener)?;
    responses(model, server, listener)?;
    errors(server, listener)
}

fn removed_routes(server: &mut Server, listener: &std::net::TcpListener) -> VerifyResult<()> {
    for (method, path, body) in [
        ("POST", "/v1/sessions", Some("{}")),
        ("GET", "/v1/sessions/unused", None),
        ("POST", "/v1/sessions/unused/turns", Some("{}")),
        ("POST", "/v1/sessions/unused/reset", Some("{}")),
        ("DELETE", "/v1/sessions/unused", None),
    ] {
        let response = http::served(server, listener, method, path, body)?;
        require(
            response.status == 404,
            format!("retired route {method} {path} returned {}", response.status),
        )?;
    }
    Ok(())
}
