//! HTTP response headers and event-stream framing.
use super::{READ_DEADLINE, send_with_timeout, write_all_retry};
use std::io::Write;
use std::{io, net::TcpStream, time::Instant};

pub(crate) fn write_metrics(
    stream: &mut TcpStream,
    body: &str,
    keep_alive: bool,
) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let packet = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n{body}",
        body.len()
    );
    send_with_timeout(stream, packet.as_bytes(), Instant::now() + READ_DEADLINE)
}

pub fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> io::Result<()> {
    write_json_response(stream, status, body, None, None, false)
}

/// Writes a JSON response with an explicit `X-Inference-Profile` header.
pub fn write_json_profiled(
    stream: &mut TcpStream,
    status: u16,
    body: &str,
    profile: &str,
) -> io::Result<()> {
    write_json_response(stream, status, body, Some(profile), None, false)
}

/// Writes a JSON response with optional `X-Inference-Profile`, queue wait, and
/// explicit HTTP/1.1 `Connection: keep-alive` or `Connection: close` in one write.
pub fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    body: &str,
    profile: Option<&str>,
    queue_wait_us: Option<u64>,
    keep_alive: bool,
) -> io::Result<()> {
    use std::fmt::Write as _;
    let mut packet = String::with_capacity(200 + body.len());
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let _ = write!(
        &mut packet,
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n",
        reason(status),
        body.len()
    );
    if let Some(p) = profile {
        let _ = write!(&mut packet, "X-Inference-Profile: {p}\r\n");
    }
    if let Some(us) = queue_wait_us {
        let _ = write!(&mut packet, "X-Inference-Queue-Wait-Us: {us}\r\n");
    }
    let _ = write!(&mut packet, "Connection: {conn}\r\n\r\n{body}");
    send_with_timeout(stream, packet.as_bytes(), Instant::now() + READ_DEADLINE)
}

/// Add bounded numeric scheduling telemetry without changing the JSON body.
pub fn write_json_queued(
    stream: &mut TcpStream,
    status: u16,
    body: &str,
    queue_wait_us: Option<u64>,
) -> io::Result<()> {
    write_json_response(stream, status, body, None, queue_wait_us, false)
}

pub fn start_sse(stream: &mut TcpStream) -> io::Result<()> {
    start_sse_queued(stream, None)
}

/// Starts an SSE stream with an explicit `X-Inference-Profile` header.
pub fn start_sse_profiled(stream: &mut TcpStream, profile: &str) -> io::Result<()> {
    start_sse_full(stream, Some(profile), None)
}

/// Starts an SSE stream with optional `X-Inference-Profile` and
/// `X-Inference-Queue-Wait-Us` headers, setting `TCP_NODELAY` and write timeout once.
pub fn start_sse_full(
    stream: &mut TcpStream,
    profile: Option<&str>,
    queue_wait_us: Option<u64>,
) -> io::Result<()> {
    use std::fmt::Write as _;
    let _ = stream.set_nodelay(true);
    stream.set_write_timeout(Some(READ_DEADLINE))?;
    let mut header = String::with_capacity(192);
    header.push_str(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n",
    );
    if let Some(p) = profile {
        let _ = write!(&mut header, "X-Inference-Profile: {p}\r\n");
    }
    if let Some(us) = queue_wait_us {
        let _ = write!(&mut header, "X-Inference-Queue-Wait-Us: {us}\r\n");
    }
    header.push_str("Connection: close\r\n\r\n");
    write_all_retry(stream, header.as_bytes())
}

/// Writes a single OpenAI-style `data: <payload>\n\n` SSE frame without extra syscalls.
pub fn write_sse_data(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    let mut frame = String::with_capacity(data.len() + 8);
    frame.push_str("data: ");
    frame.push_str(data);
    frame.push_str("\n\n");
    write_all_retry(stream, frame.as_bytes())
}

pub fn start_sse_queued(stream: &mut TcpStream, queue_wait_us: Option<u64>) -> io::Result<()> {
    start_sse_full(stream, None, queue_wait_us)
}

pub fn write_sse(stream: &mut TcpStream, event: Option<&str>, json: &str) -> io::Result<()> {
    if event.is_some_and(str::is_empty)
        || !event
            .unwrap_or_default()
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        || json.contains(['\r', '\n'])
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid SSE event",
        ));
    }
    let mut frame = String::with_capacity(json.len() + 32);
    if let Some(event) = event {
        frame.push_str("event: ");
        frame.push_str(event);
        frame.push('\n');
    }
    frame.push_str("data: ");
    frame.push_str(json);
    frame.push_str("\n\n");
    write_all_retry(stream, frame.as_bytes())
}

pub fn finish_sse(stream: &mut TcpStream) -> io::Result<()> {
    stream.flush()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        411 => "Length Required",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        417 => "Expectation Failed",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Response",
    }
}
