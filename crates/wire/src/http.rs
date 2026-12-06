use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const MAX_HEADERS: usize = 16 * 1024;
const MAX_BODY: usize = 1024 * 1024;
const READ_DEADLINE: Duration = Duration::from_secs(10);

pub struct Request {
    pub method: String,
    pub path: String,
    pub body: String,
}

#[derive(Debug)]
pub struct HttpError {
    pub status: u16,
    pub message: String,
}

impl fmt::Display for HttpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.status, self.message)
    }
}

impl std::error::Error for HttpError {}

pub fn read_request(stream: &mut TcpStream, port: u16) -> Result<Request, HttpError> {
    let peer = stream
        .peer_addr()
        .map_err(|error| bad(400, format!("cannot identify peer: {error}")))?;
    if !peer.ip().is_loopback() {
        return Err(bad(403, "loopback clients only"));
    }
    let deadline = Instant::now() + READ_DEADLINE;
    let mut received = Vec::new();
    let header_end = loop {
        if let Some(at) = received.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
            let end = at + 4;
            if end > MAX_HEADERS {
                return Err(bad(431, "request headers exceed limit"));
            }
            break end;
        }
        if received.len() >= MAX_HEADERS {
            return Err(bad(431, "request headers exceed limit"));
        }
        let mut chunk = [0; 4096];
        let count = read_some_deadline(stream, &mut chunk, deadline)?;
        received.extend_from_slice(&chunk[..count]);
    };
    let text = std::str::from_utf8(&received[..header_end])
        .map_err(|_| bad(400, "invalid header encoding"))?;
    let mut lines = text[..text.len() - 4].split("\r\n");
    let first = lines
        .next()
        .ok_or_else(|| bad(400, "missing request line"))?;
    let mut parts = first.split(' ');
    let method = parts.next().unwrap_or_default();
    let path = parts.next().unwrap_or_default();
    let version = parts.next().unwrap_or_default();
    if parts.next().is_some() || version != "HTTP/1.1" || !path.starts_with('/') {
        return Err(bad(400, "expected an HTTP/1.1 origin-form request"));
    }
    if !path.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err(bad(400, "invalid request path"));
    }
    if !matches!(method, "GET" | "POST" | "DELETE") {
        return Err(bad(405, "unsupported request method"));
    }
    let mut host = None;
    let mut length = None;
    let mut content_type = None;
    for line in lines {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| bad(400, "malformed request header"))?;
        if name.is_empty()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            || !value
                .bytes()
                .all(|b| b == b'\t' || (0x20..=0x7e).contains(&b))
        {
            return Err(bad(400, "invalid request header"));
        }
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "host" => unique(&mut host, value, "Host")?,
            "content-length" => unique(&mut length, value, "Content-Length")?,
            "content-type" => unique(&mut content_type, value, "Content-Type")?,
            "origin" => return Err(bad(403, "browser Origin is not accepted")),
            "transfer-encoding" => return Err(bad(501, "Transfer-Encoding is not supported")),
            "content-encoding" if !value.eq_ignore_ascii_case("identity") => {
                return Err(bad(415, "Content-Encoding is not supported"));
            }
            "expect" => return Err(bad(417, "Expect is not supported")),
            _ => (),
        }
    }
    let expected_ip = format!("127.0.0.1:{port}");
    let expected_name = format!("localhost:{port}");
    if !matches!(host, Some(value) if value.eq_ignore_ascii_case(&expected_ip) || value.eq_ignore_ascii_case(&expected_name))
    {
        return Err(bad(403, "Host must name this loopback service"));
    }
    let size = match length {
        Some(value) if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => value
            .parse::<usize>()
            .map_err(|_| bad(413, "request body exceeds limit"))?,
        Some(_) => return Err(bad(400, "invalid Content-Length")),
        None if method == "POST" => return Err(bad(411, "Content-Length is required")),
        None => 0,
    };
    if size > MAX_BODY {
        return Err(bad(413, "request body exceeds limit"));
    }
    if method == "POST" {
        if !matches!(content_type, Some(value) if json_media_type(value)) {
            return Err(bad(415, "Content-Type must be application/json"));
        }
    } else if size != 0 {
        return Err(bad(400, "request body is not allowed for this method"));
    }
    // This connection serves one request; bytes beyond Content-Length are ignored on close.
    let remaining = &received[header_end..];
    let initial = &remaining[..remaining.len().min(size)];
    let mut body = vec![0; size];
    body[..initial.len()].copy_from_slice(initial);
    read_deadline(stream, &mut body[initial.len()..], deadline)?;
    let body = String::from_utf8(body).map_err(|_| bad(400, "request body must be UTF-8"))?;
    Ok(Request {
        method: method.to_owned(),
        path: path.to_owned(),
        body,
    })
}

pub fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> io::Result<()> {
    write_json_queued(stream, status, body, None)
}

/// Add bounded numeric scheduling telemetry without changing the JSON body.
pub fn write_json_queued(
    stream: &mut TcpStream,
    status: u16,
    body: &str,
    queue_wait_us: Option<u64>,
) -> io::Result<()> {
    let timing = queue_wait_us.map_or_else(String::new, |us| {
        format!("X-Inference-Queue-Wait-Us: {us}\r\n")
    });
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n{timing}Connection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    let deadline = Instant::now() + READ_DEADLINE;
    send(stream, header.as_bytes(), deadline)?;
    send(stream, body.as_bytes(), deadline)?;
    stream.flush()
}

pub fn start_sse(stream: &mut TcpStream) -> io::Result<()> {
    start_sse_queued(stream, None)
}

pub fn start_sse_queued(stream: &mut TcpStream, queue_wait_us: Option<u64>) -> io::Result<()> {
    stream.set_nodelay(true)?;
    if let Some(us) = queue_wait_us {
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Inference-Queue-Wait-Us: {us}\r\nConnection: close\r\n\r\n"
        );
        send(stream, header.as_bytes(), Instant::now() + READ_DEADLINE)?;
    } else {
        send(stream, b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n", Instant::now() + READ_DEADLINE)?;
    }
    stream.flush()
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
    let frame = match event {
        Some(event) => format!("event: {event}\ndata: {json}\n\n"),
        None => format!("data: {json}\n\n"),
    };
    send(stream, frame.as_bytes(), Instant::now() + READ_DEADLINE)?;
    stream.flush()
}

pub fn finish_sse(stream: &mut TcpStream) -> io::Result<()> {
    stream.flush()
}

fn unique<'a>(slot: &mut Option<&'a str>, value: &'a str, name: &str) -> Result<(), HttpError> {
    if slot.replace(value).is_some() {
        Err(bad(400, format!("duplicate {name} header")))
    } else {
        Ok(())
    }
}

fn json_media_type(value: &str) -> bool {
    let mut parts = value.split(';');
    parts
        .next()
        .is_some_and(|part| part.trim().eq_ignore_ascii_case("application/json"))
        && parts.all(|part| part.trim().eq_ignore_ascii_case("charset=utf-8"))
}

fn read_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<(), HttpError> {
    let mut offset = 0;
    while offset < buf.len() {
        offset += read_some_deadline(stream, &mut buf[offset..], deadline)?;
    }
    Ok(())
}

fn read_some_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<usize, HttpError> {
    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| bad(408, "request read timed out"))?;
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|_| bad(400, "cannot set request deadline"))?;
        match stream.read(buf) {
            Ok(0) => return Err(bad(400, "incomplete request")),
            Ok(n) => return Ok(n),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(bad(408, "request read timed out"));
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
            Err(_) => return Err(bad(400, "request read failed")),
        }
    }
}

fn send(stream: &mut TcpStream, bytes: &[u8], deadline: Instant) -> io::Result<()> {
    let mut offset = 0;
    while offset < bytes.len() {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "response write timed out"))?;
        stream.set_write_timeout(Some(remaining))?;
        match stream.write(&bytes[offset..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "response write stopped",
                ));
            }
            Ok(n) => offset += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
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

fn bad(status: u16, message: impl Into<String>) -> HttpError {
    HttpError {
        status,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
