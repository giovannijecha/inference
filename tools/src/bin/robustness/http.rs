use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::mpsc::{Receiver, Sender},
    time::Duration,
};

use inference_engine::json::{self, Value};

use super::{
    args::Result,
    plan::{Api, Job},
};

#[derive(Clone)]
pub struct Client {
    authority: String,
    token: String,
}

pub struct StreamResult {
    pub deltas: usize,
    pub status: u16,
}

impl Client {
    pub fn new(endpoint: &str, token: String) -> Result<Self> {
        let authority = endpoint
            .strip_prefix("http://")
            .ok_or("HTTP endpoint required")?;
        let port = authority
            .strip_prefix("127.0.0.1:")
            .and_then(|s| s.parse::<u16>().ok())
            .filter(|port| *port > 0);
        if port.is_none() {
            return Err("endpoint must be http://127.0.0.1:PORT".into());
        }
        if token.is_empty() || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
            return Err("token file must contain one printable token".into());
        }
        Ok(Self {
            authority: authority.into(),
            token,
        })
    }

    pub fn json(&self, method: &str, path: &str, body: &str) -> Result<(u16, String)> {
        let mut reader = self.open(method, path, body)?;
        let status = read_head(&mut reader)?;
        let mut result = String::new();
        reader
            .read_to_string(&mut result)
            .map_err(|e| e.to_string())?;
        Ok((status, result))
    }

    pub fn ensure_free(&self) -> Result<()> {
        TcpListener::bind(&self.authority)
            .map(drop)
            .map_err(|e| format!("endpoint {} is occupied: {e}", self.authority))
    }

    pub fn expect_json(&self, method: &str, path: &str, body: &str) -> Result<String> {
        let (status, data) = self.json(method, path, body)?;
        if status != 200 {
            return Err(format!("{method} {path}: HTTP {status}: {data}"));
        }
        json::parse(&data).map_err(|e| format!("invalid {path} JSON: {e}"))?;
        Ok(data)
    }

    pub fn stream(
        &self,
        job: &Job,
        busy: Option<(Sender<()>, Receiver<()>)>,
    ) -> Result<StreamResult> {
        self.stream_body(job.api, job.api.path(), &job.body(), job.cut, busy)
    }

    pub fn stream_body(
        &self,
        api: Api,
        path: &str,
        body: &str,
        cut: bool,
        busy: Option<(Sender<()>, Receiver<()>)>,
    ) -> Result<StreamResult> {
        let mut reader = self.open("POST", path, body)?;
        let status = read_head(&mut reader)?;
        if status != 200 {
            let mut error = String::new();
            reader
                .read_to_string(&mut error)
                .map_err(|e| e.to_string())?;
            return Err(format!("{path}: HTTP {status}: {error}"));
        }
        let mut event = String::new();
        let mut data = String::new();
        let mut deltas = 0;
        let mut terminal = false;
        let mut busy = busy;
        loop {
            let mut line = String::new();
            let read = reader
                .read_line(&mut line)
                .map_err(|e| format!("SSE read: {e}"))?;
            if read == 0 {
                break;
            }
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if data.is_empty() {
                    event.clear();
                    continue;
                }
                if data == "[DONE]" {
                    terminal = true;
                    break;
                }
                let doc = json::parse(&data).map_err(|e| format!("invalid SSE JSON: {e}"))?;
                if event == "error" || doc.get("type").and_then(Value::as_str) == Some("error") {
                    return Err(format!("stream error event: {data}"));
                }
                if content_delta(api, &event, &doc) {
                    deltas += 1;
                    if let Some((started, release)) = busy.take() {
                        started.send(()).map_err(|e| e.to_string())?;
                        release
                            .recv_timeout(Duration::from_secs(30))
                            .map_err(|e| e.to_string())?;
                    }
                    if cut && deltas == 3 {
                        return Ok(StreamResult { deltas, status });
                    }
                }
                terminal |= match api {
                    Api::Chat => false,
                    Api::Responses => {
                        matches!(event.as_str(), "response.completed" | "response.incomplete")
                    }
                    Api::Messages => event == "message_stop",
                };
                event.clear();
                data.clear();
            } else if let Some(value) = line.strip_prefix("event: ") {
                event.clear();
                event.push_str(value);
            } else if let Some(value) = line.strip_prefix("data: ") {
                data.push_str(value);
            }
        }
        if cut {
            return Err(format!(
                "{path}: stream ended before three content deltas ({deltas})"
            ));
        }
        if !terminal {
            return Err(format!("{path}: missing terminal event"));
        }
        Ok(StreamResult { deltas, status })
    }

    fn open(&self, method: &str, path: &str, body: &str) -> Result<BufReader<TcpStream>> {
        let mut stream = TcpStream::connect(&self.authority)
            .map_err(|e| format!("connect {}: {e}", self.authority))?;
        stream
            .set_read_timeout(Some(Duration::from_secs(300)))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
            .map_err(|e| e.to_string())?;
        let auth = if path.starts_with("/admin/") {
            format!("Authorization: Bearer {}\r\n", self.token)
        } else {
            String::new()
        };
        write!(stream, "{method} {path} HTTP/1.1\r\nHost: {}\r\n{auth}Connection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.authority, body.len()).map_err(|e| e.to_string())?;
        Ok(BufReader::new(stream))
    }
}

fn read_head(reader: &mut impl BufRead) -> Result<u16> {
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    let status = line
        .split_whitespace()
        .nth(1)
        .ok_or("missing HTTP status")?
        .parse::<u16>()
        .map_err(|_| "invalid HTTP status".to_owned())?;
    loop {
        line.clear();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if line == "\r\n" {
            break;
        }
        if line.is_empty() {
            return Err("incomplete HTTP headers".into());
        }
    }
    Ok(status)
}

fn content_delta(api: Api, event: &str, doc: &Value<'_>) -> bool {
    match api {
        Api::Chat => doc
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|v| v.get("delta"))
            .and_then(|v| v.get("content"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        Api::Responses => {
            event == "response.output_text.delta"
                && doc
                    .get("delta")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
        }
        Api::Messages => {
            event == "content_block_delta"
                && doc
                    .get("delta")
                    .and_then(|v| v.get("type"))
                    .and_then(Value::as_str)
                    == Some("text_delta")
                && doc
                    .get("delta")
                    .and_then(|v| v.get("text"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_only_generated_text_deltas() {
        let chat = json::parse(r#"{"choices":[{"delta":{"content":"a"}}]}"#).unwrap();
        assert!(content_delta(Api::Chat, "", &chat));
        let message =
            json::parse(r#"{"delta":{"type":"input_json_delta","partial_json":"{}"}}"#).unwrap();
        assert!(!content_delta(
            Api::Messages,
            "content_block_delta",
            &message
        ));
        let response = json::parse(r#"{"delta":"a"}"#).unwrap();
        assert!(content_delta(
            Api::Responses,
            "response.output_text.delta",
            &response
        ));
    }
}
