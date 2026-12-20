use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const MAX_HEADERS: usize = 16 * 1024;
const MAX_BODY: usize = 16 * 1024 * 1024;
const READ_DEADLINE: Duration = Duration::from_secs(10);
const KEEP_ALIVE_IDLE: Duration = Duration::from_secs(15);

pub struct Request {
    pub method: String,
    pub path: String,
    pub body: String,
    pub keep_alive: bool,
    pub(crate) unsupported_version: bool,
    pub(crate) remote: bool,
    pub(crate) credential: Option<String>,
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
    let mut buf = Vec::with_capacity(4096);
    match read_request_buffered(stream, port, &mut buf, false)? {
        Some(req) => Ok(req),
        None => Err(bad(400, "incomplete request")),
    }
}

/// Reads one HTTP/1.1 request, reusing `buf` across keep-alive requests.
/// Returns `Ok(None)` when `allow_idle_eof` is true and the peer closes
/// cleanly between requests or times out while idle.
pub fn read_request_buffered(
    stream: &mut TcpStream,
    port: u16,
    received: &mut Vec<u8>,
    allow_idle_eof: bool,
) -> Result<Option<Request>, HttpError> {
    let peer = stream
        .peer_addr()
        .map_err(|error| bad(400, format!("cannot identify peer: {error}")))?;
    let local = stream
        .local_addr()
        .map_err(|_| bad(400, "cannot identify listener"))?
        .ip();
    let remote = !local.is_loopback() || !peer.ip().is_loopback();
    if local.is_loopback() && remote {
        return Err(bad(403, "loopback clients only"));
    }
    let mut scan_from = 0usize;
    let first_deadline = Instant::now()
        + if allow_idle_eof {
            KEEP_ALIVE_IDLE
        } else {
            READ_DEADLINE
        };
    let mut deadline = first_deadline;
    let mut started = !received.is_empty();
    let header_end = loop {
        if received.len() >= 4
            && let Some(rel) = received[scan_from..]
                .windows(4)
                .position(|bytes| bytes == b"\r\n\r\n")
        {
            let end = scan_from + rel + 4;
            if end > MAX_HEADERS {
                return Err(bad(431, "request headers exceed limit"));
            }
            break end;
        }
        if received.len() >= MAX_HEADERS {
            return Err(bad(431, "request headers exceed limit"));
        }
        scan_from = received.len().saturating_sub(3);
        let mut chunk = [0u8; 4096];
        match read_some_opt(stream, &mut chunk, deadline, allow_idle_eof && !started)? {
            None => return Ok(None),
            Some(count) => {
                if !started {
                    started = true;
                    deadline = Instant::now() + READ_DEADLINE;
                }
                received.extend_from_slice(&chunk[..count]);
            }
        }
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
    let mut authorization = None;
    let mut api_key = None;
    let mut anthropic_version = None;
    let mut host = None;
    let mut length = None;
    let mut content_type = None;
    let mut expect_continue = false;
    let mut keep_alive = false;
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
        if name.eq_ignore_ascii_case("authorization") {
            unique(&mut authorization, value, "Authorization")?;
        } else if name.eq_ignore_ascii_case("x-api-key") {
            unique(&mut api_key, value, "x-api-key")?;
        } else if name.eq_ignore_ascii_case("anthropic-version") {
            unique(&mut anthropic_version, value, "anthropic-version")?;
        } else if name.eq_ignore_ascii_case("host") {
            unique(&mut host, value, "Host")?;
        } else if name.eq_ignore_ascii_case("content-length") {
            unique(&mut length, value, "Content-Length")?;
        } else if name.eq_ignore_ascii_case("content-type") {
            unique(&mut content_type, value, "Content-Type")?;
        } else if name.eq_ignore_ascii_case("origin") {
            return Err(bad(403, "browser Origin is not accepted"));
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(bad(501, "Transfer-Encoding is not supported"));
        } else if name.eq_ignore_ascii_case("content-encoding") {
            if !value.eq_ignore_ascii_case("identity") {
                return Err(bad(415, "Content-Encoding is not supported"));
            }
        } else if name.eq_ignore_ascii_case("expect") {
            if value.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            } else {
                return Err(bad(417, "unsupported Expect header"));
            }
        } else if name.eq_ignore_ascii_case("connection") {
            keep_alive = value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("keep-alive"))
                && !value
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("close"));
        }
    }
    let expected_ip = format!("{local}:{port}");
    let expected_name = format!("localhost:{port}");
    if !matches!(host, Some(value) if value.eq_ignore_ascii_case(&expected_ip) || (!remote && value.eq_ignore_ascii_case(&expected_name)))
    {
        return Err(bad(403, "Host must name this service"));
    }
    let credential = match (authorization, api_key) {
        (None, None) => None,
        (Some(auth), None) => Some(
            auth.split_once(' ')
                .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
                .map_or("", |(_, token)| token)
                .to_owned(),
        ),
        (None, Some(token)) if path == "/v1/messages" => Some(token.to_owned()),
        _ => return Err(bad(400, "ambiguous or unsupported credentials")),
    };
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
    let unsupported_version = anthropic_version.is_some_and(|v| v != "2023-06-01");
    let method_owned = method.to_owned();
    let path_owned = path.to_owned();
    let remaining_len = received.len() - header_end;
    let initial_len = remaining_len.min(size);
    if expect_continue && initial_len < size {
        send_with_timeout(stream, b"HTTP/1.1 100 Continue\r\n\r\n", deadline)
            .map_err(|_| bad(400, "failed to send 100 Continue"))?;
    }
    let mut body = vec![0u8; size];
    if initial_len > 0 {
        body[..initial_len].copy_from_slice(&received[header_end..header_end + initial_len]);
    }
    let consumed = header_end + initial_len;
    if consumed < received.len() {
        received.drain(..consumed);
    } else {
        received.clear();
    }
    if initial_len < size {
        read_deadline(stream, &mut body[initial_len..], deadline)?;
    }
    let body = String::from_utf8(body).map_err(|_| bad(400, "request body must be UTF-8"))?;
    Ok(Some(Request {
        method: method_owned,
        credential,
        remote,
        unsupported_version,
        path: path_owned,
        body,
        keep_alive,
    }))
}

mod response;
pub use response::*;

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
        offset += read_some_opt(stream, &mut buf[offset..], deadline, false)?
            .ok_or_else(|| bad(400, "incomplete request"))?;
    }
    Ok(())
}

fn read_some_opt(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
    allow_idle_eof: bool,
) -> Result<Option<usize>, HttpError> {
    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| bad(408, "request read timed out"))?;
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|_| bad(400, "cannot set request deadline"))?;
        match stream.read(buf) {
            Ok(0) if allow_idle_eof => return Ok(None),
            Ok(0) => return Err(bad(400, "incomplete request")),
            Ok(n) => return Ok(Some(n)),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                if allow_idle_eof {
                    return Ok(None);
                }
                return Err(bad(408, "request read timed out"));
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
            Err(_) => return Err(bad(400, "request read failed")),
        }
    }
}

fn send_with_timeout(stream: &mut TcpStream, bytes: &[u8], deadline: Instant) -> io::Result<()> {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "response write timed out"))?;
    stream.set_write_timeout(Some(remaining))?;
    write_all_retry(stream, bytes)
}

fn write_all_retry(stream: &mut TcpStream, bytes: &[u8]) -> io::Result<()> {
    let mut offset = 0;
    while offset < bytes.len() {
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

fn bad(status: u16, message: impl Into<String>) -> HttpError {
    HttpError {
        status,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
