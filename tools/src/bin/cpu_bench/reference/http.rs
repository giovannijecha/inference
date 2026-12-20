use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use super::{MAX_JSON, invalid};

const MAX_WIRE: usize = 32 * 1024 * 1024;
const MAX_HEAD: usize = 16 * 1024;
const MAX_CHUNK_LINE: usize = 1024;

type Connection = BufReader<Socket>;

struct Socket {
    tcp: TcpStream,
    deadline: Instant,
    budget: usize,
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|left| !left.is_zero())
        .map(|left| left.max(Duration::from_millis(1)))
        .ok_or_else(|| io::Error::new(ErrorKind::TimedOut, "llama-server HTTP deadline exceeded"))
}

impl Read for Socket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.budget == 0 {
            return Err(invalid("llama-server HTTP response exceeds the wire limit"));
        }
        let len = buf.len().min(self.budget);
        self.tcp.set_read_timeout(Some(remaining(self.deadline)?))?;
        let n = self.tcp.read(&mut buf[..len])?;
        self.budget -= n;
        Ok(n)
    }
}

impl Write for Socket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.tcp
            .set_write_timeout(Some(remaining(self.deadline)?))?;
        self.tcp.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.tcp.flush()
    }
}

pub(super) fn request(
    port: u16,
    route: &str,
    body: Option<&str>,
    deadline: Instant,
) -> io::Result<Response> {
    if body.is_some_and(|body| body.len() > MAX_JSON) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "llama-server JSON request is too large",
        ));
    }
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let tcp = TcpStream::connect_timeout(&addr, remaining(deadline)?)?;
    tcp.set_nodelay(true)?;
    let mut socket = Socket {
        tcp,
        deadline,
        budget: MAX_WIRE,
    };
    let method = if body.is_some() { "POST" } else { "GET" };
    let mut headers = format!(
        "{method} {route} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nAccept-Encoding: identity\r\n"
    );
    if let Some(body) = body {
        headers.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    headers.push_str("\r\n");
    socket.write_all(headers.as_bytes())?;
    if let Some(body) = body {
        socket.write_all(body.as_bytes())?;
    }
    Response::read_head(BufReader::new(socket))
}

pub(super) struct Response {
    pub(super) status: u16,
    content_type: Option<String>,
    input: Connection,
    frame: Frame,
}

enum Frame {
    Length(usize),
    Chunked { left: usize, started: bool },
    UntilEof,
}

impl Response {
    fn read_head(mut input: Connection) -> io::Result<Self> {
        let mut budget = MAX_HEAD;
        let mut line = Vec::new();
        let status_line = head_line(&mut input, &mut budget, &mut line)?;
        let mut parts = status_line.splitn(3, ' ');
        if !matches!(parts.next(), Some("HTTP/1.1" | "HTTP/1.0")) {
            return Err(invalid("invalid llama-server HTTP version"));
        }
        let status = parts
            .next()
            .filter(|s| s.len() == 3 && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse().ok())
            .filter(|n| (100..600).contains(n))
            .ok_or_else(|| invalid("invalid llama-server HTTP status"))?;

        let mut length = None;
        let mut chunked = false;
        let mut content_type = None;
        while let Some((name, value)) = header(head_line(&mut input, &mut budget, &mut line)?)? {
            if name.eq_ignore_ascii_case("content-length") {
                if length.is_some()
                    || value.is_empty()
                    || !value.bytes().all(|b| b.is_ascii_digit())
                {
                    return Err(invalid("invalid llama-server Content-Length"));
                }
                length = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|n| *n <= MAX_WIRE)
                        .ok_or_else(|| {
                            invalid("llama-server Content-Length exceeds the wire limit")
                        })?,
                );
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                if chunked || !value.eq_ignore_ascii_case("chunked") {
                    return Err(invalid("unsupported llama-server Transfer-Encoding"));
                }
                chunked = true;
            } else if name.eq_ignore_ascii_case("content-type") {
                if content_type.replace(value.to_owned()).is_some() {
                    return Err(invalid("duplicate llama-server Content-Type"));
                }
            } else if name.eq_ignore_ascii_case("content-encoding")
                && !value.eq_ignore_ascii_case("identity")
            {
                return Err(invalid("unsupported llama-server Content-Encoding"));
            }
        }
        let frame = match (chunked, length) {
            (true, Some(_)) => return Err(invalid("conflicting llama-server HTTP body framing")),
            (true, None) => Frame::Chunked {
                left: 0,
                started: false,
            },
            (false, Some(n)) => Frame::Length(n),
            (false, None) => Frame::UntilEof,
        };
        Ok(Self {
            status,
            content_type,
            input,
            frame,
        })
    }

    pub(super) fn require(&self, route: &str, media_type: &str) -> io::Result<()> {
        if self.status != 200 {
            return Err(io::Error::other(format!(
                "llama-server {route} returned HTTP {}",
                self.status
            )));
        }
        if !self.content_type.as_deref().is_some_and(|kind| {
            kind.split(';')
                .next()
                .is_some_and(|kind| kind.trim().eq_ignore_ascii_case(media_type))
        }) {
            return Err(invalid(format!(
                "unexpected llama-server {route} Content-Type; expected {media_type}"
            )));
        }
        Ok(())
    }

    pub(super) fn json_body(self, route: &str) -> io::Result<String> {
        self.require(route, "application/json")?;
        let mut body = String::new();
        self.take((MAX_JSON + 1) as u64).read_to_string(&mut body)?;
        if body.len() > MAX_JSON {
            return Err(invalid("llama-server JSON body is too large"));
        }
        Ok(body)
    }
}

impl Read for Response {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let left = match &mut self.frame {
            Frame::UntilEof => return self.input.read(buf),
            Frame::Length(left) => left,
            Frame::Chunked { left, started } => {
                if *left == 0 {
                    *left = next_chunk(&mut self.input, *started)?;
                    if *left == 0 {
                        self.frame = Frame::Length(0);
                        return Ok(0);
                    }
                    *started = true;
                }
                left
            }
        };
        let len = (*left).min(buf.len());
        if len == 0 {
            return Ok(0);
        }
        let n = self.input.read(&mut buf[..len])?;
        if n == 0 {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                "truncated llama-server HTTP body",
            ));
        }
        *left -= n;
        Ok(n)
    }
}

fn next_chunk(input: &mut Connection, started: bool) -> io::Result<usize> {
    if started {
        let mut end = [0; 2];
        input.read_exact(&mut end)?;
        if end != *b"\r\n" {
            return Err(invalid("invalid llama-server HTTP chunk terminator"));
        }
    }
    let mut line = Vec::new();
    let size = wire_line(input, MAX_CHUNK_LINE, &mut line)?
        .split(';')
        .next()
        .unwrap_or_default();
    if size.is_empty() || !size.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("invalid llama-server HTTP chunk size"));
    }
    let size = usize::from_str_radix(size, 16)
        .ok()
        .filter(|n| *n <= MAX_WIRE)
        .ok_or_else(|| invalid("llama-server HTTP chunk exceeds the wire limit"))?;
    if size == 0 {
        let mut budget = MAX_HEAD;
        while header(head_line(input, &mut budget, &mut line)?)?.is_some() {}
    }
    Ok(size)
}

fn header(line: &str) -> io::Result<Option<(&str, &str)>> {
    if line.is_empty() {
        return Ok(None);
    }
    let (name, value) = line
        .split_once(':')
        .ok_or_else(|| invalid("invalid llama-server HTTP header"))?;
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
    {
        return Err(invalid("invalid llama-server HTTP header name"));
    }
    Ok(Some((name, value.trim_matches([' ', '\t']))))
}

fn head_line<'a>(
    input: &mut Connection,
    budget: &mut usize,
    line: &'a mut Vec<u8>,
) -> io::Result<&'a str> {
    let text = wire_line(input, *budget, line)?;
    *budget -= text.len() + 2;
    Ok(text)
}

fn wire_line<'a>(
    input: &mut Connection,
    limit: usize,
    line: &'a mut Vec<u8>,
) -> io::Result<&'a str> {
    line.clear();
    if limit < 2 {
        return Err(invalid("llama-server HTTP line exceeds its limit"));
    }
    let n = input.take(limit as u64).read_until(b'\n', line)?;
    let Some(text) = line.strip_suffix(b"\r\n") else {
        return if n < limit && !line.ends_with(b"\n") {
            Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                "truncated llama-server HTTP line",
            ))
        } else {
            Err(invalid("invalid or oversized llama-server HTTP line"))
        };
    };
    if text
        .iter()
        .any(|b| (*b < b' ' && *b != b'\t') || *b == 0x7f)
    {
        return Err(invalid("invalid llama-server HTTP line characters"));
    }
    std::str::from_utf8(text).map_err(|_| invalid("invalid UTF-8 in llama-server HTTP line"))
}
