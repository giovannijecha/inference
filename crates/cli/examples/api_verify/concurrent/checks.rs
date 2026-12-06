use std::{
    io::Read,
    net::{Shutdown, TcpStream},
    path::Path,
    thread,
    time::{Duration, Instant},
};

use super::{
    Profile, VerifyResult, error, health, http, number,
    oracle::Oracle,
    process::{Limits, Process},
    request, require, status,
};

const MIB: usize = 1024 * 1024;

pub(super) fn capacity_and_failure(
    binary: &Path,
    model: &Path,
    profile: Profile,
    normal: Limits,
    oracle: &Oracle,
) -> VerifyResult<()> {
    memory_limit(binary, model, profile, normal, oracle)?;
    queue_and_disconnect(binary, model, profile, normal)
}

fn memory_limit(
    binary: &Path,
    model: &Path,
    profile: Profile,
    normal: Limits,
    oracle: &Oracle,
) -> VerifyResult<()> {
    let floor = oracle.shared.total().div_ceil(MIB);
    require(
        floor > 0 && floor <= 16_384,
        "invalid shared reservation floor",
    )?;
    require(
        floor * MIB < oracle.shared.total().saturating_add(oracle.session.total()),
        "no whole-MiB limit separates shared and session reservations",
    )?;
    let limits = Limits {
        workspace_mib: floor,
        ..normal
    };
    let service = Process::start(binary, model, profile, limits)?;
    let snapshot = health(service.port)?;
    let snapshot = snapshot.json()?;
    require(
        number(&snapshot, "workspace_limit_bytes")? == floor * MIB,
        "health workspace limit differs",
    )?;
    let created = request(
        service.port,
        "POST",
        "/v1/sessions",
        Some("{\"model\":\"api-concurrent\"}"),
    )?;
    error(&created, 429, "memory_limit")?;
    require(
        number(&health(service.port)?.json()?, "sessions")? == 0,
        "rejected reservation created a session",
    )
}

fn queue_and_disconnect(
    binary: &Path,
    model: &Path,
    profile: Profile,
    normal: Limits,
) -> VerifyResult<()> {
    let limits = Limits {
        active: 2,
        batch: 1,
        pending: 0,
        ..normal
    };
    let service = Process::start(binary, model, profile, limits)?;
    let port = service.port;
    let mut ids = Vec::new();
    for _ in 0..2 {
        let response = request(
            port,
            "POST",
            "/v1/sessions",
            Some("{\"model\":\"api-concurrent\"}"),
        )?;
        status(&response, 201)?;
        ids.push(http::string(response.json()?.field("id")?)?.to_owned());
    }
    let prompt = "One two three four five. ".repeat(if matches!(profile, Profile::CpuPacked) {
        55
    } else {
        350
    });
    let body = format!(
        "{{\"user\":{},\"stream\":true,\"max_output_tokens\":64}}",
        inference_wire::json::quote(&prompt)
    );
    let path0 = format!("/v1/sessions/{}/turns", ids[0]);
    let path1 = format!("/v1/sessions/{}/turns", ids[1]);
    let mut first = http::prepare(port, "POST", &path0, Some(&body))?;
    let second = http::prepare(port, "POST", &path1, Some(&body))?;
    wait_active(port, 2)?;
    let duplicate = request(port, "POST", &path0, Some(&body))?;
    error(&duplicate, 409, "session_busy")?;
    let overflow = request(
        port,
        "POST",
        "/v1/responses",
        Some("{\"model\":\"api-concurrent\",\"input\":\"Hi\",\"max_output_tokens\":8}"),
    )?;
    error(&overflow, 429, "queue_full")?;
    require(
        number(&health(port)?.json()?, "pending")? == 0,
        "zero-pending configuration accumulated work",
    )?;

    read_first_sse_event(&mut first)?;
    let _ = first.shutdown(Shutdown::Both);
    drop(first);
    let completed = http::finish(second)?;
    status(&completed, 200)?;
    require(
        completed
            .frames()?
            .last()
            .is_some_and(|(name, _)| name == "session.completed"),
        "unaffected lane did not complete",
    )?;
    wait_idle(port)?;
    let first_state = request(port, "GET", &format!("/v1/sessions/{}", ids[0]), None)?;
    status(&first_state, 200)?;
    require(
        !first_state.json()?.field("valid")?.boolean()?,
        "disconnected retained session remained valid",
    )?;
    let second_state = request(port, "GET", &format!("/v1/sessions/{}", ids[1]), None)?;
    status(&second_state, 200)?;
    require(
        second_state.json()?.field("valid")?.boolean()?,
        "independent retained session was invalidated",
    )?;
    for id in ids {
        status(
            &request(port, "DELETE", &format!("/v1/sessions/{id}"), None)?,
            200,
        )?;
    }
    Ok(())
}

fn wait_active(port: u16, count: usize) -> VerifyResult<()> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if number(&health(port)?.json()?, "active")? >= count {
            return Ok(());
        }
        require(
            Instant::now() < deadline,
            "concurrent jobs never reached active limit",
        )?;
        thread::sleep(Duration::from_millis(2));
    }
}

fn wait_idle(port: u16) -> VerifyResult<()> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if number(&health(port)?.json()?, "active")? == 0 {
            return Ok(());
        }
        require(Instant::now() < deadline, "concurrent jobs did not finish")?;
        thread::sleep(Duration::from_millis(2));
    }
}

fn read_first_sse_event(stream: &mut TcpStream) -> VerifyResult<()> {
    let mut bytes = Vec::new();
    while bytes.len() < 32 * 1024 {
        let mut byte = [0];
        stream.read_exact(&mut byte)?;
        bytes.push(byte[0]);
        if bytes.ends_with(b"\n\n") {
            break;
        }
    }
    let text = String::from_utf8(bytes)?;
    require(
        text.starts_with("HTTP/1.1 200 OK") && text.contains("event: session.started"),
        "disconnect probe did not observe native SSE start",
    )
}
