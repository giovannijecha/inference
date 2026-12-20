use super::{invalid, parse};
use inference_engine::json::Value;
use inference_tools::bench::Result;
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddrV4, TcpStream},
    time::{Duration, Instant},
};

const MAX_REPLY: usize = 16 * 1024 * 1024;

pub(super) struct Response {
    pub body: String,
    pub final_json: String,
    pub ids: Vec<u32>,
    pub token_times: Vec<Duration>,
    pub first: Option<Duration>,
    pub last: Option<Duration>,
    pub elapsed: Duration,
}

pub(super) fn post(
    endpoint: SocketAddrV4,
    path: &str,
    body: &str,
    stream: bool,
) -> Result<Response> {
    let started = Instant::now();
    let mut socket = TcpStream::connect_timeout(&endpoint.into(), Duration::from_secs(10))?;
    socket.set_nodelay(true)?;
    socket.set_read_timeout(Some(Duration::from_secs(3600)))?;
    socket.set_write_timeout(Some(Duration::from_secs(3600)))?;
    write!(
        socket,
        "POST {path} HTTP/1.1\r\nHost: {endpoint}\r\nAccept: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        if stream {
            "text/event-stream"
        } else {
            "application/json"
        },
        body.len()
    )?;
    socket.write_all(body.as_bytes())?;
    socket.flush()?;
    let mut reader = BufReader::new(socket);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| invalid("missing HTTP status"))?
        .parse()
        .map_err(|_| invalid("invalid HTTP status"))?;
    let mut chunked = false;
    let mut length = None;
    let mut count = 0;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err(invalid("incomplete HTTP headers"));
        }
        count += line.len();
        if count > 16 * 1024 {
            return Err(invalid("HTTP headers exceed 16 KiB"));
        }
        if line == "\r\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
            if key.eq_ignore_ascii_case("content-length") {
                length = Some(
                    value
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| invalid("bad content length"))?,
                );
            }
        }
    }
    let mut decoder = Decoder::new(stream);
    if chunked {
        loop {
            line.clear();
            reader.read_line(&mut line)?;
            let size = usize::from_str_radix(line.trim().split(';').next().unwrap_or(""), 16)
                .map_err(|_| invalid("bad HTTP chunk size"))?;
            if size == 0 {
                break;
            }
            if decoder
                .raw
                .len()
                .checked_add(size)
                .is_none_or(|n| n > MAX_REPLY)
            {
                return Err(invalid("HTTP reply exceeds 16 MiB"));
            }
            let mut chunk = vec![0; size];
            reader.read_exact(&mut chunk)?;
            decoder.feed(&chunk, started.elapsed())?;
            let mut end = [0; 2];
            reader.read_exact(&mut end)?;
            if end != *b"\r\n" {
                return Err(invalid("bad HTTP chunk ending"));
            }
        }
    } else {
        let mut bytes = [0; 8192];
        let mut remaining = length.unwrap_or(MAX_REPLY);
        while remaining > 0 {
            let limit = remaining.min(bytes.len());
            let read = reader.read(&mut bytes[..limit])?;
            if read == 0 {
                break;
            }
            decoder.feed(&bytes[..read], started.elapsed())?;
            remaining -= read;
        }
        if length.is_some() && remaining != 0 {
            return Err(invalid("short HTTP body"));
        }
    }
    if status != 200 {
        return Err(invalid(format!(
            "reference HTTP {status}: {}",
            String::from_utf8_lossy(&decoder.raw[..decoder.raw.len().min(512)])
        )));
    }
    decoder.finish(started.elapsed())
}

struct Decoder {
    stream: bool,
    raw: Vec<u8>,
    line: Vec<u8>,
    event: String,
    ids: Vec<u32>,
    token_times: Vec<Duration>,
    final_json: String,
    first: Option<Duration>,
    last: Option<Duration>,
}

impl Decoder {
    fn new(stream: bool) -> Self {
        Self {
            stream,
            raw: Vec::new(),
            line: Vec::new(),
            event: String::new(),
            ids: Vec::new(),
            token_times: Vec::new(),
            final_json: String::new(),
            first: None,
            last: None,
        }
    }
    fn feed(&mut self, bytes: &[u8], at: Duration) -> Result<()> {
        if self
            .raw
            .len()
            .checked_add(bytes.len())
            .is_none_or(|n| n > MAX_REPLY)
        {
            return Err(invalid("HTTP reply exceeds 16 MiB"));
        }
        self.raw.extend_from_slice(bytes);
        if !self.stream {
            return Ok(());
        }
        for &byte in bytes {
            if byte == b'\n' {
                let line = std::str::from_utf8(self.line.strip_suffix(b"\r").unwrap_or(&self.line))
                    .map_err(|_| invalid("non-UTF8 SSE"))?;
                if line.is_empty() {
                    if !self.event.is_empty() {
                        self.complete(at)?;
                    }
                } else if let Some(data) = line.strip_prefix("data: ") {
                    if !self.event.is_empty() {
                        self.event.push('\n');
                    }
                    self.event.push_str(data);
                }
                self.line.clear();
            } else {
                self.line.push(byte);
                if self.line.len() > 1024 * 1024 {
                    return Err(invalid("SSE line exceeds 1 MiB"));
                }
            }
        }
        Ok(())
    }
    fn complete(&mut self, at: Duration) -> Result<()> {
        let data = std::mem::take(&mut self.event);
        if data == "[DONE]" {
            return Ok(());
        }
        let value = parse(&data)?;
        if let Some(tokens) = value.get("tokens").and_then(Value::as_array) {
            for token in tokens {
                let id = token
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| invalid("invalid streamed token ID"))?;
                self.ids.push(id);
                self.token_times.push(at);
                self.first.get_or_insert(at);
                self.last = Some(at);
            }
        }
        if value.get("stop").and_then(Value::as_bool) == Some(true) {
            self.final_json = data;
        }
        Ok(())
    }
    fn finish(mut self, elapsed: Duration) -> Result<Response> {
        if self.stream && (!self.line.is_empty() || self.final_json.is_empty()) {
            return Err(invalid("incomplete SSE termination"));
        }
        let body = String::from_utf8(std::mem::take(&mut self.raw))
            .map_err(|_| invalid("non-UTF8 HTTP body"))?;
        Ok(Response {
            body,
            final_json: self.final_json,
            ids: self.ids,
            token_times: self.token_times,
            first: self.first,
            last: self.last,
            elapsed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, TcpListener};
    #[test]
    fn fragmented_sse_preserves_token_events() {
        let mut d = Decoder::new(true);
        d.feed(
            b"data: {\"tokens\":[1],\"stop\":false}\n\nda",
            Duration::from_millis(10),
        )
        .unwrap();
        d.feed(
            b"ta: {\"tokens\":[2],\"stop\":true,\"stop_type\":\"limit\"}\n\n",
            Duration::from_millis(20),
        )
        .unwrap();
        let response = d.finish(Duration::from_millis(21)).unwrap();
        assert_eq!(response.ids, [1, 2]);
        assert_eq!(response.first, Some(Duration::from_millis(10)));
        assert_eq!(response.last, Some(Duration::from_millis(20)));
    }

    #[test]
    fn local_double_decodes_chunked_completion() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = String::new();
            BufReader::new(socket.try_clone().unwrap())
                .read_line(&mut request)
                .unwrap();
            assert!(request.starts_with("POST /completion HTTP/1.1"));
            socket.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n").unwrap();
            for chunk in [
                b"data: {\"tokens\":[7],\"stop\":false}\n\n".as_slice(),
                b"data: {\"tokens\":[8],\"stop\":true,\"stop_type\":\"limit\"}\n\n",
            ] {
                write!(socket, "{:X}\r\n", chunk.len()).unwrap();
                socket.write_all(chunk).unwrap();
                socket.write_all(b"\r\n").unwrap();
            }
            socket.write_all(b"0\r\n\r\n").unwrap();
        });
        let response = post(
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, port),
            "/completion",
            "{}",
            true,
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(response.ids, [7, 8]);
        assert!(response.final_json.contains("limit"));
    }
}
