use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    time::Duration,
};

use inference_cli::server::Server;
use inference_wire::json::{self, Value};

use super::{VerifyResult, require};

pub(super) struct Response {
    pub status: u16,
    pub content_type: String,
    pub body: String,
    pub queue_wait_us: Option<u64>,
}

impl Response {
    pub fn json(&self) -> VerifyResult<Value<'_>> {
        Ok(json::parse(&self.body)?)
    }

    pub fn frames(&self) -> VerifyResult<Vec<(String, String)>> {
        require(
            self.status == 200 && self.content_type.starts_with("text/event-stream"),
            "expected a successful SSE response",
        )?;
        let mut frames = Vec::new();
        for frame in self.body.split("\n\n").filter(|frame| !frame.is_empty()) {
            let (event, data) = frame.split_once("\ndata: ").ok_or("malformed SSE frame")?;
            let name = event
                .strip_prefix("event: ")
                .ok_or("missing SSE event name")?;
            let parsed = json::parse(data)?;
            require(
                string(parsed.field("type")?)? == name,
                "SSE name/type mismatch",
            )?;
            frames.push((name.into(), data.into()));
        }
        require(!frames.is_empty(), "empty SSE response")?;
        Ok(frames)
    }
}

pub(super) fn string<'a>(value: &'a Value<'_>) -> VerifyResult<&'a str> {
    match value {
        Value::String(value) => Ok(value),
        _ => Err("expected JSON string".into()),
    }
}

pub(super) fn number(value: &Value<'_>) -> VerifyResult<usize> {
    Ok(value.number()?.parse()?)
}

pub(super) fn prepare(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> VerifyResult<TcpStream> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    let headers = if let Some(body) = body {
        format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        )
    } else {
        String::new()
    };
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{headers}Connection: close\r\n\r\n"
    )?;
    if let Some(body) = body {
        stream.write_all(body.as_bytes())?;
    }
    stream.flush()?;
    Ok(stream)
}

pub(super) fn finish(mut stream: TcpStream) -> VerifyResult<Response> {
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes)?;
    let text = String::from_utf8(bytes)?;
    let (headers, body) = text.split_once("\r\n\r\n").ok_or("missing HTTP headers")?;
    let mut lines = headers.split("\r\n");
    let status: u16 = lines
        .next()
        .ok_or("missing HTTP status")?
        .split_whitespace()
        .nth(1)
        .ok_or("missing HTTP status code")?
        .parse()?;
    let mut content_type = None;
    let mut queue_wait_us = None;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("Content-Type") {
                content_type = Some(value.trim().to_owned());
            } else if name.eq_ignore_ascii_case("X-Inference-Queue-Wait-Us") {
                queue_wait_us = Some(value.trim().parse()?);
            }
        }
    }
    let content_type = content_type.ok_or("missing Content-Type")?;
    Ok(Response {
        status,
        content_type,
        body: body.into(),
        queue_wait_us,
    })
}

pub(super) fn served(
    server: &mut Server<'_>,
    listener: &TcpListener,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> VerifyResult<Response> {
    let client = prepare(listener.local_addr()?.port(), method, path, body)?;
    let (peer, _) = listener.accept()?;
    server.serve_connection(peer)?;
    finish(client)
}
