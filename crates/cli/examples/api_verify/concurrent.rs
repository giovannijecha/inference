//! End-to-end concurrent scheduler checks against isolated direct results.

#[path = "concurrent/checks.rs"]
mod checks;
#[path = "concurrent/oracle.rs"]
mod oracle;
#[path = "concurrent/process.rs"]
mod process;

use std::{path::Path, thread};

use inference_wire::json;

use super::{Profile, VerifyResult, http, require};
use oracle::{Expected, Oracle};
use process::{Limits, Process};

fn request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> VerifyResult<http::Response> {
    http::finish(http::prepare(port, method, path, body)?)
}

fn field<'a>(value: &'a json::Value<'_>, name: &str) -> VerifyResult<&'a str> {
    http::string(value.field(name)?)
}

fn number(value: &json::Value<'_>, name: &str) -> VerifyResult<usize> {
    http::number(value.field(name)?)
}

fn status(response: &http::Response, status: u16) -> VerifyResult<()> {
    require(
        response.status == status,
        format!(
            "HTTP {} instead of {status}: {}",
            response.status, response.body
        ),
    )
}

fn error(response: &http::Response, status_code: u16, code: &str) -> VerifyResult<()> {
    status(response, status_code)?;
    require(
        field(response.json()?.field("error")?, "code")? == code,
        format!("expected API error {code}"),
    )
}

fn health(port: u16) -> VerifyResult<http::Response> {
    let response = request(port, "GET", "/health", None)?;
    status(&response, 200)?;
    Ok(response)
}

fn native_body(prompt: &str, options: inference_core::GenerationOptions, stream: bool) -> String {
    format!(
        "{{\"user\":{},\"stream\":{stream},\"max_output_tokens\":{},\"temperature\":{},\"top_k\":{},\"top_p\":{},\"seed\":{}}}",
        json::quote(prompt),
        options.max_new_tokens,
        options.sampling.temperature,
        options.sampling.top_k,
        options.sampling.top_p,
        options.sampling.seed,
    )
}

fn verify_native(
    response: &http::Response,
    expected: &Expected,
    streaming: bool,
) -> VerifyResult<()> {
    status(response, 200)?;
    require(
        response.queue_wait_us.is_some(),
        "missing queue wait header on native result",
    )?;
    if streaming {
        let frames = response.frames()?;
        require(
            frames
                .first()
                .is_some_and(|(name, _)| name == "session.started"),
            "native start missing",
        )?;
        require(
            frames
                .last()
                .is_some_and(|(name, _)| name == "session.completed"),
            "native terminal missing",
        )?;
        let mut text = String::new();
        for (index, (name, data)) in frames.iter().enumerate() {
            let event = json::parse(data)?;
            require(
                number(&event, "sequence_number")? == index,
                "native SSE sequence gap",
            )?;
            if name == "text.delta" {
                text.push_str(field(&event, "delta")?);
            }
        }
        require(text == expected.text, "native SSE text differs from oracle")?;
        let terminal = json::parse(&frames.last().ok_or("native terminal missing")?.1)?;
        verify_native_fields(terminal.field("result")?, expected)
    } else {
        verify_native_fields(&response.json()?, expected)
    }
}

fn verify_native_fields(value: &json::Value<'_>, expected: &Expected) -> VerifyResult<()> {
    require(
        value.field("token_ids")?.ids()? == expected.ids,
        "native output IDs differ",
    )?;
    require(
        field(value, "text")? == expected.text,
        "native text differs",
    )?;
    require(
        number(value, "input_tokens")? == expected.input,
        "native input usage differs",
    )?;
    require(
        number(value, "output_tokens")? == expected.ids.len(),
        "native output usage differs",
    )?;
    require(
        number(value, "cached_tokens")? == expected.cached,
        "native cached usage differs",
    )?;
    require(
        number(value, "position")? == expected.position,
        "native committed position differs",
    )?;
    require(
        field(value, "stop_reason")? == expected.stop,
        "native stop differs",
    )
}

fn verify_responses(response: &http::Response, expected: &Expected) -> VerifyResult<()> {
    status(response, 200)?;
    require(
        response.queue_wait_us.is_some(),
        "missing queue wait header on Responses result",
    )?;
    let frames = response.frames()?;
    require(
        frames
            .first()
            .is_some_and(|(name, _)| name == "response.created"),
        "Responses start missing",
    )?;
    let terminal = if expected.stop == "token_limit" {
        "response.incomplete"
    } else {
        "response.completed"
    };
    require(
        frames.last().is_some_and(|(name, _)| name == terminal),
        "Responses terminal differs",
    )?;
    let mut text = String::new();
    for (index, (name, data)) in frames.iter().enumerate() {
        let event = json::parse(data)?;
        require(
            number(&event, "sequence_number")? == index,
            "Responses SSE sequence gap",
        )?;
        if name == "response.output_text.delta" {
            text.push_str(field(&event, "delta")?);
        }
    }
    require(
        text == expected.text,
        "Responses SSE text differs from oracle",
    )?;
    let terminal = json::parse(&frames.last().ok_or("Responses terminal missing")?.1)?;
    let response = terminal.field("response")?;
    require(
        field(response, "status")?
            == if expected.stop == "token_limit" {
                "incomplete"
            } else {
                "completed"
            },
        "Responses status differs",
    )?;
    let usage = response.field("usage")?;
    require(
        number(usage, "input_tokens")? == expected.input,
        "Responses input usage differs",
    )?;
    require(
        number(usage, "output_tokens")? == expected.ids.len(),
        "Responses output usage differs",
    )?;
    require(
        number(usage.field("input_tokens_details")?, "cached_tokens")? == 0,
        "Responses unexpectedly cached input",
    )?;
    let json::Value::Array(items) = response.field("output")? else {
        return Err("Responses output array missing".into());
    };
    let json::Value::Array(content) = items
        .first()
        .ok_or("Responses output item missing")?
        .field("content")?
    else {
        return Err("Responses content array missing".into());
    };
    require(
        field(content.first().ok_or("Responses text missing")?, "text")? == expected.text,
        "Responses terminal text differs",
    )
}

pub(super) fn run(model_path: &Path, binary: &Path, profile: Profile) -> VerifyResult<()> {
    let limits = Limits::normal(profile);
    // Drop oracle weights before the CLI loads its sole service model.
    let oracle = oracle::prepare(model_path, profile, limits.context, limits.batch)?;
    let service = Process::start(binary, model_path, profile, limits)?;
    let port = service.port;
    let snapshot = health(port)?;
    let snapshot = snapshot.json()?;
    let shared_reservation = number(&snapshot, "workspace_reserved_bytes")?;
    require(
        number(&snapshot, "active_limit")? == 4
            && number(&snapshot, "batch_limit")? == limits.batch
            && number(&snapshot, "pending_limit")? == 4,
        "health scheduling limits differ",
    )?;
    let ids = create_sessions(port, &oracle)?;
    let overflow = request(
        port,
        "POST",
        "/v1/sessions",
        Some("{\"model\":\"api-concurrent\"}"),
    )?;
    error(&overflow, 409, "session_limit")?;
    let retained = health(port)?;
    require(
        number(&retained.json()?, "sessions")? == ids.len(),
        "retained limit rejection mutated the session set",
    )?;
    parallel_native(port, &ids, &oracle)?;
    let snapshot = health(port)?;
    let snapshot = snapshot.json()?;
    require(
        number(&snapshot, "peak_active")? >= 2,
        "real native requests did not overlap",
    )?;
    if !matches!(profile, Profile::CpuPacked) {
        require(
            number(&snapshot, "decode_batch_steps")? > 0
                && number(&snapshot, "max_batch_used")? >= 2,
            "CUDA decode did not use a real multi-sequence batch",
        )?;
    }
    parallel_responses(port, &oracle)?;
    followup_reset_delete(port, &ids, &oracle)?;
    recycle_workspace(port, &oracle, shared_reservation)?;
    drop(service);
    checks::capacity_and_failure(binary, model_path, profile, limits, &oracle)?;
    Ok(())
}

fn recycle_workspace(port: u16, oracle: &Oracle, shared: usize) -> VerifyResult<()> {
    let lane = &oracle.lanes[0];
    let mut stable_owned = None;
    for cycle in 0..4 {
        let created = request(
            port,
            "POST",
            "/v1/sessions",
            Some("{\"model\":\"api-concurrent\"}"),
        )?;
        status(&created, 201)?;
        let id = field(&created.json()?, "id")?.to_owned();
        let path = format!("/v1/sessions/{id}");
        let body = native_body(
            &lane.prelude,
            inference_core::GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
            false,
        );
        verify_native(
            &request(port, "POST", &format!("{path}/turns"), Some(&body))?,
            &lane.first,
            false,
        )?;
        status(&request(port, "DELETE", &path, None)?, 200)?;
        let snapshot = health(port)?;
        let snapshot = snapshot.json()?;
        require(
            number(&snapshot, "sessions")? == 0
                && number(&snapshot, "workspace_reserved_bytes")? == shared,
            "workspace reservation did not return to the shared floor",
        )?;
        let owned = if oracle.shared.device > 0 {
            Some(number(&snapshot, "device_owned_bytes")?)
        } else {
            None
        };
        if cycle == 0 {
            stable_owned = owned;
        } else {
            require(
                owned == stable_owned,
                "device allocation grew across identical released turns",
            )?;
        }
        println!("workspace_cycle={cycle} reserved_bytes={shared} device_owned_bytes={owned:?}");
    }
    Ok(())
}

fn create_sessions(port: u16, oracle: &Oracle) -> VerifyResult<Vec<String>> {
    let mut ids = Vec::new();
    for lane in &oracle.lanes {
        let created = request(
            port,
            "POST",
            "/v1/sessions",
            Some("{\"model\":\"api-concurrent\"}"),
        )?;
        status(&created, 201)?;
        let id = field(&created.json()?, "id")?.to_owned();
        let body = native_body(
            &lane.prelude,
            inference_core::GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
            false,
        );
        let first = request(
            port,
            "POST",
            &format!("/v1/sessions/{id}/turns"),
            Some(&body),
        )?;
        verify_native(&first, &lane.first, false)?;
        ids.push(id);
    }
    Ok(ids)
}

fn parallel_native(port: u16, ids: &[String], oracle: &Oracle) -> VerifyResult<()> {
    let streams = oracle
        .lanes
        .iter()
        .zip(ids)
        .map(|(lane, id)| {
            let body = native_body(&lane.main, lane.options, true);
            http::prepare(
                port,
                "POST",
                &format!("/v1/sessions/{id}/turns"),
                Some(&body),
            )
        })
        .collect::<VerifyResult<Vec<_>>>()?;
    let results = thread::scope(|scope| {
        let handles = streams
            .into_iter()
            .map(|stream| {
                scope.spawn(move || http::finish(stream).map_err(|error| error.to_string()))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join())
            .collect::<Vec<_>>()
    });
    for (lane, result) in oracle.lanes.iter().zip(results) {
        let response = result
            .map_err(|_| "native response reader panicked")?
            .map_err(|error| format!("native response: {error}"))?;
        verify_native(&response, &lane.expected, true)?;
    }
    Ok(())
}

fn parallel_responses(port: u16, oracle: &Oracle) -> VerifyResult<()> {
    let streams = oracle.lanes.iter().map(|lane| {
        let body = format!("{{\"model\":\"api-concurrent\",\"input\":{},\"stream\":true,\"max_output_tokens\":{},\"temperature\":{},\"top_p\":{}}}",
            json::quote(&lane.transient_prompt), lane.options.max_new_tokens,
            lane.options.sampling.temperature, lane.options.sampling.top_p);
        http::prepare(port, "POST", "/v1/responses", Some(&body))
    }).collect::<VerifyResult<Vec<_>>>()?;
    let results = thread::scope(|scope| {
        let handles = streams
            .into_iter()
            .map(|stream| {
                scope.spawn(move || http::finish(stream).map_err(|error| error.to_string()))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join())
            .collect::<Vec<_>>()
    });
    for (lane, result) in oracle.lanes.iter().zip(results) {
        let response = result
            .map_err(|_| "Responses reader panicked")?
            .map_err(|error| format!("Responses: {error}"))?;
        verify_responses(&response, &lane.transient)?;
    }
    Ok(())
}

fn followup_reset_delete(port: u16, ids: &[String], oracle: &Oracle) -> VerifyResult<()> {
    for (index, (lane, id)) in oracle.lanes.iter().zip(ids).enumerate() {
        let path = format!("/v1/sessions/{id}");
        let body = native_body(
            &lane.followup,
            inference_core::GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
            true,
        );
        let next = request(port, "POST", &format!("{path}/turns"), Some(&body))?;
        verify_native(&next, &lane.next, true)?;
        let metadata = request(port, "GET", &path, None)?;
        status(&metadata, 200)?;
        require(
            number(&metadata.json()?, "position")? == lane.next.position,
            "retained position differs",
        )?;
        if index == 0 {
            let reset = request(port, "POST", &format!("{path}/reset"), Some("{}"))?;
            status(&reset, 200)?;
            require(
                number(&reset.json()?, "position")? == 0,
                "reset did not clear position",
            )?;
            let replay = request(
                port,
                "POST",
                &format!("{path}/turns"),
                Some(&native_body(
                    &lane.prelude,
                    inference_core::GenerationOptions {
                        max_new_tokens: 8,
                        ..Default::default()
                    },
                    true,
                )),
            )?;
            verify_native(&replay, &lane.first, true)?;
        }
    }
    for id in ids {
        let deleted = request(port, "DELETE", &format!("/v1/sessions/{id}"), None)?;
        status(&deleted, 200)?;
    }
    require(
        number(&health(port)?.json()?, "sessions")? == 0,
        "retained sessions leaked",
    )
}
