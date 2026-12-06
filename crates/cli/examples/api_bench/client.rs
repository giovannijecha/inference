use std::{
    error::Error,
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    time::{Duration, Instant},
};

use inference_cli::server::Server;
use inference_wire::json::{self, Value};

use super::{args::Mode, measurement::Sample};

pub struct TimedEvent {
    name: String,
    data: String,
    at: Duration,
}

pub struct ClientResponse {
    pub status: u16,
    pub body: String,
    events: Vec<TimedEvent>,
    elapsed: Duration,
    pub queue_wait: Option<Duration>,
}

pub struct ApiResult {
    pub sample: Sample,
}

pub fn turn_body(user: &str, output_tokens: usize) -> String {
    format!(
        "{{\"user\":{},\"stream\":true,\"max_output_tokens\":{output_tokens},\"temperature\":0,\"top_k\":0,\"top_p\":1,\"seed\":0}}",
        json::quote(user)
    )
}

pub fn request(
    server: &mut Server<'_>,
    listener: &TcpListener,
    method: &str,
    path: &str,
    body: Option<&str>,
    streaming: bool,
) -> Result<ClientResponse, Box<dyn Error>> {
    let port = listener.local_addr()?.port();
    std::thread::scope(|scope| {
        let client = scope.spawn(|| connect(port, method, path, body, streaming));
        let (socket, _) = listener.accept()?;
        let served = server.serve_connection(socket);
        let received = client
            .join()
            .map_err(|_| io::Error::other("client thread panicked"))?;
        served?;
        Ok(received?)
    })
}

pub fn connect(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
    streaming: bool,
) -> io::Result<ClientResponse> {
    let start = Instant::now();
    let mut socket = TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
    socket.set_nodelay(true)?;
    socket.set_read_timeout(Some(Duration::from_secs(600)))?;
    socket.set_write_timeout(Some(Duration::from_secs(10)))?;
    let body = body.unwrap_or_default();
    write!(
        socket,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: {}\r\nConnection: close\r\n",
        if streaming {
            "text/event-stream"
        } else {
            "application/json"
        }
    )?;
    if method == "POST" {
        write!(
            socket,
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        )?;
    }
    socket.write_all(b"\r\n")?;
    socket.write_all(body.as_bytes())?;
    socket.flush()?;
    let mut reader = BufReader::new(socket);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| io::Error::other("missing HTTP status"))?
        .parse()
        .map_err(|_| io::Error::other("invalid HTTP status"))?;
    let mut content_type = String::new();
    let mut content_length = None;
    let mut queue_wait = None;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err(io::Error::other("incomplete HTTP response headers"));
        }
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("Content-Type") {
                content_type = value.trim().to_owned();
            } else if name.eq_ignore_ascii_case("Content-Length") {
                content_length = Some(
                    value
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| io::Error::other("invalid response length"))?,
                );
            } else if name.eq_ignore_ascii_case("X-Inference-Queue-Wait-Us") {
                queue_wait = Some(Duration::from_micros(
                    value
                        .trim()
                        .parse()
                        .map_err(|_| io::Error::other("invalid queue wait"))?,
                ));
            }
        }
    }
    if streaming && status == 200 {
        if !content_type.starts_with("text/event-stream") {
            return Err(io::Error::other("expected SSE content type"));
        }
        let mut events = Vec::new();
        let mut name = String::new();
        let mut data = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Err(io::Error::other("SSE ended before terminal event"));
            }
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if data.is_empty() {
                    continue;
                }
                let at = start.elapsed();
                let terminal = matches!(
                    name.as_str(),
                    "response.completed"
                        | "response.incomplete"
                        | "session.completed"
                        | "response.failed"
                        | "session.failed"
                );
                events.push(TimedEvent {
                    name: std::mem::take(&mut name),
                    data: std::mem::take(&mut data),
                    at,
                });
                if terminal {
                    break;
                }
            } else if let Some(value) = line.strip_prefix("event: ") {
                name = value.to_owned();
            } else if let Some(value) = line.strip_prefix("data: ") {
                data.push_str(value);
            }
        }
        Ok(ClientResponse {
            status,
            body: String::new(),
            events,
            elapsed: start.elapsed(),
            queue_wait,
        })
    } else {
        let mut body = String::new();
        reader.read_to_string(&mut body)?;
        if content_length.is_some_and(|length| length != body.len()) {
            return Err(io::Error::other("response length mismatch"));
        }
        Ok(ClientResponse {
            status,
            body,
            events: Vec::new(),
            elapsed: start.elapsed(),
            queue_wait,
        })
    }
}

impl ApiResult {
    pub fn from_response(response: ClientResponse, mode: Mode) -> Result<Self, Box<dyn Error>> {
        if response.status != 200 {
            return Err(format!("API HTTP {}: {}", response.status, response.body).into());
        }
        let mut text = String::new();
        let mut first = None;
        let mut last = None;
        let mut chunks = 0;
        let mut final_result = None;
        for event in &response.events {
            let value = json::parse(&event.data)?;
            match event.name.as_str() {
                "text.delta" | "response.output_text.delta" => {
                    let delta = field_text(&value, "delta")?;
                    if !delta.is_empty() {
                        first.get_or_insert(event.at);
                        last = Some(event.at);
                        chunks += 1;
                        text.push_str(delta);
                    }
                }
                "session.completed" => final_result = Some(native(&value)?),
                "response.completed" | "response.incomplete" => {
                    final_result = Some(responses(&value)?);
                }
                "session.failed" | "response.failed" => {
                    return Err(format!("API terminal failure: {}", event.data).into());
                }
                _ => (),
            }
        }
        let result = final_result.ok_or("missing API terminal event")?;
        if text != result.text {
            return Err("API text deltas differ from terminal text".into());
        }
        let ttft = first.unwrap_or_default();
        if (mode == Mode::Responses) != result.ids.is_none() {
            return Err("API returned the wrong terminal event type".into());
        }
        Ok(Self {
            sample: Sample {
                text,
                ids: result.ids,
                input_tokens: result.input_tokens,
                output_tokens: result.output_tokens,
                cached_tokens: result.cached_tokens,
                terminal: result.terminal,
                ttft,
                elapsed: response.elapsed,
                first_visible: first,
                last_visible: last,
                visible_chunks: chunks,
            },
        })
    }
}

struct FinalResult {
    text: String,
    ids: Option<Vec<u32>>,
    input_tokens: usize,
    output_tokens: usize,
    cached_tokens: usize,
    terminal: String,
}

fn native(value: &Value<'_>) -> io::Result<FinalResult> {
    let result = value.field("result")?;
    Ok(FinalResult {
        text: field_text(result, "text")?.to_owned(),
        ids: Some(result.field("token_ids")?.ids()?),
        input_tokens: field_usize(result, "input_tokens")?,
        output_tokens: field_usize(result, "output_tokens")?,
        cached_tokens: field_usize(result, "cached_tokens")?,
        terminal: field_text(result, "stop_reason")?.to_owned(),
    })
}

fn responses(value: &Value<'_>) -> io::Result<FinalResult> {
    let response = value.field("response")?;
    let Value::Array(items) = response.field("output")? else {
        return Err(io::Error::other("missing output array"));
    };
    let Value::Array(content) = items
        .first()
        .ok_or_else(|| io::Error::other("missing output item"))?
        .field("content")?
    else {
        return Err(io::Error::other("missing content array"));
    };
    let text = field_text(
        content
            .first()
            .ok_or_else(|| io::Error::other("missing text part"))?,
        "text",
    )?
    .to_owned();
    let usage = response.field("usage")?;
    let status = field_text(response, "status")?;
    let terminal = match status {
        "completed" => "end_of_sequence",
        "incomplete" => "token_limit",
        _ => return Err(io::Error::other("unexpected response status")),
    };
    Ok(FinalResult {
        text,
        ids: None,
        input_tokens: field_usize(usage, "input_tokens")?,
        output_tokens: field_usize(usage, "output_tokens")?,
        cached_tokens: field_usize(usage.field("input_tokens_details")?, "cached_tokens")?,
        terminal: terminal.to_owned(),
    })
}

pub fn field_text<'a>(value: &'a Value<'_>, key: &str) -> io::Result<&'a str> {
    match value.field(key)? {
        Value::String(text) => Ok(text),
        _ => Err(io::Error::other(format!("{key} is not text"))),
    }
}

fn field_usize(value: &Value<'_>, key: &str) -> io::Result<usize> {
    value
        .field(key)?
        .number()?
        .parse()
        .map_err(|_| io::Error::other(format!("{key} is not an integer")))
}

#[cfg(test)]
#[path = "client/tests.rs"]
mod tests;
