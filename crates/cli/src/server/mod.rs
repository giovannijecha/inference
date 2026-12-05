//! One loaded model, serial generation, and bounded explicit session state.

mod error;
mod request;
mod response;

use std::{
    collections::BTreeMap,
    io,
    net::{Ipv4Addr, TcpListener, TcpStream},
    time::{SystemTime, UNIX_EPOCH},
};

use inference_core::{Conversation, Error, GenerationEvent, GenerationOptions, Model, StreamEvent};
use inference_wire::{http, json};

use error::{ApiError, Result};
use response::{Emitter, ReplyKind, ResponsesInfo};

const SESSION_LIMIT: usize = 2;

/// Only IPv4 loopback is accepted, including when using an ephemeral port.
pub fn bind(port: u16) -> io::Result<TcpListener> {
    TcpListener::bind((Ipv4Addr::LOCALHOST, port))
}

/// Defaults and capacity of the one explicitly loaded model.
pub struct ServerConfig {
    pub model_id: String,
    pub context: usize,
    pub generation: GenerationOptions,
}

struct Retained<'a> {
    conversation: Conversation<'a>,
    // A committed turn whose terminal reply could not be delivered must not
    // silently become the client's next history.
    response_uncertain: bool,
}

impl Retained<'_> {
    fn valid(&self) -> bool {
        !self.response_uncertain && self.conversation.is_valid()
    }

    fn metadata(&self, id: &str, model: &str) -> String {
        response::native_session(
            id,
            model,
            self.conversation.capacity(),
            self.conversation.position(),
            self.valid(),
        )
    }
}

pub struct Server<'a> {
    model: &'a Model,
    config: ServerConfig,
    sessions: BTreeMap<String, Retained<'a>>,
    serial: u64,
    registered_at: u64,
}

impl<'a> Server<'a> {
    pub fn new(model: &'a Model, config: ServerConfig) -> inference_core::Result<Self> {
        if !model.supports_chat() {
            return Err(Error::Unsupported(
                "server requires a verified text chat profile".into(),
            ));
        }
        if config.context == 0 || config.context > model.context_limit() {
            return Err(Error::Invalid(
                "server context exceeds verified model capacity".into(),
            ));
        }
        if config.generation.max_new_tokens == 0
            || config.generation.max_new_tokens > config.context
        {
            return Err(Error::Invalid(
                "default output budget exceeds server context".into(),
            ));
        }
        if config.model_id.is_empty()
            || config.model_id.len() > 128
            || !config
                .model_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:/".contains(&b))
        {
            return Err(Error::Invalid(
                "model ID must be a nonempty ASCII identifier (at most 128 bytes)".into(),
            ));
        }
        config
            .generation
            .sampling
            .validate(model.tokenizer().vocab_size())?;
        Ok(Self {
            model,
            config,
            sessions: BTreeMap::new(),
            serial: 0,
            registered_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        })
    }

    /// One connection is handled at a time. No background compute, hidden
    /// session allocation, or automatic device substitution is performed.
    pub fn run(&mut self, listener: &TcpListener) -> io::Result<()> {
        require_loopback(listener.local_addr()?.ip())?;
        for connection in listener.incoming() {
            match connection {
                Ok(stream) => {
                    // Per-client errors must not terminate or reload the server.
                    let _ = self.serve_connection(stream);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    /// Serve one real HTTP connection. Public to support bounded integration
    /// and matched native/API measurements without a second engine.
    pub fn serve_connection(&mut self, mut stream: TcpStream) -> io::Result<()> {
        let local = stream.local_addr()?;
        require_loopback(local.ip())?;
        let result = match http::read_request(&mut stream, local.port()) {
            Ok(request) => self.route(&mut stream, request),
            Err(error) => Err(error.into()),
        };
        match result {
            Ok(written) => written,
            Err(error) => http::write_json(&mut stream, error.status, &error.json()),
        }
    }

    fn next_serial(&mut self) -> Result<u64> {
        self.serial = self
            .serial
            .checked_add(1)
            .ok_or_else(|| ApiError::new(500, "id_exhausted", "server ID sequence exhausted"))?;
        Ok(self.serial)
    }

    fn route(&mut self, stream: &mut TcpStream, incoming: http::Request) -> Result<io::Result<()>> {
        let method = incoming.method.as_str();
        let path = incoming.path.as_str();
        let body = incoming.body.as_str();
        match (method, path) {
            ("GET", "/health") => Ok(http::write_json(
                stream,
                200,
                &format!(
                    "{{\"status\":\"ok\",\"model\":{},\"context\":{},\"sessions\":{},\"session_limit\":{SESSION_LIMIT},\"capabilities\":[\"text\"]}}",
                    json::quote(&self.config.model_id),
                    self.config.context,
                    self.sessions.len()
                ),
            )),
            ("GET", "/v1/models") => Ok(http::write_json(
                stream,
                200,
                &format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"local\",\"created\":{}}}]}}",
                    json::quote(&self.config.model_id),
                    self.registered_at
                ),
            )),
            ("POST", "/v1/responses") => self.responses(stream, body),
            ("POST", "/v1/sessions") => self.create_session(stream, body),
            _ => {
                if let Some(rest) = path.strip_prefix("/v1/sessions/") {
                    self.session_route(stream, method, rest, body)
                } else {
                    Err(not_found("route_not_found", "unknown route"))
                }
            }
        }
    }

    fn responses(&mut self, stream: &mut TcpStream, body: &str) -> Result<io::Result<()>> {
        let request = request::responses(body, &self.config.model_id, self.config.generation)?;
        let serial = self.next_serial()?;
        let mut conversation = self
            .model
            .conversation(self.config.context, request.system.as_deref())?;
        let history: Vec<_> = request
            .history
            .iter()
            .map(|(user, assistant)| (user.as_str(), assistant.as_str()))
            .collect();
        let info = ResponsesInfo::new(&self.config.model_id, serial, request.turn.options);
        Ok(reply(
            stream,
            &mut conversation,
            &history,
            &request.turn,
            ReplyKind::Responses(info),
        ))
    }

    fn create_session(&mut self, stream: &mut TcpStream, body: &str) -> Result<io::Result<()>> {
        if self.sessions.len() == SESSION_LIMIT {
            return Err(ApiError::new(
                409,
                "session_limit",
                "release a retained session before creating another",
            ));
        }
        let request = request::create_session(body, &self.config.model_id, self.config.context)?;
        let id = format!("sess_{}", self.next_serial()?);
        let state = Retained {
            conversation: self
                .model
                .conversation(request.context, request.system.as_deref())?,
            response_uncertain: false,
        };
        let written = http::write_json(stream, 201, &state.metadata(&id, &self.config.model_id));
        if written.is_ok() {
            self.sessions.insert(id, state);
        }
        Ok(written)
    }

    fn session_route(
        &mut self,
        stream: &mut TcpStream,
        method: &str,
        rest: &str,
        body: &str,
    ) -> Result<io::Result<()>> {
        let (id, action) = rest.split_once('/').unwrap_or((rest, ""));
        let missing = || not_found("session_not_found", "unknown session");
        if method == "DELETE" && action.is_empty() {
            self.sessions.remove(id).ok_or_else(missing)?;
            return Ok(http::write_json(stream, 200, "{\"deleted\":true}"));
        }
        let state = self.sessions.get_mut(id).ok_or_else(missing)?;
        match (method, action) {
            ("GET", "") => Ok(http::write_json(
                stream,
                200,
                &state.metadata(id, &self.config.model_id),
            )),
            ("POST", "reset") => {
                request::empty(body)?;
                state.conversation.reset()?;
                state.response_uncertain = false;
                let written =
                    http::write_json(stream, 200, &state.metadata(id, &self.config.model_id));
                if written.is_err() {
                    state.response_uncertain = true;
                }
                Ok(written)
            }
            ("POST", "turns") => {
                if !state.valid() {
                    return Err(ApiError::new(
                        409,
                        "session_invalid",
                        "reset or release the session before continuing",
                    ));
                }
                let turn = request::turn(body, self.config.generation)?;
                let kind = ReplyKind::Native {
                    id,
                    cached: state.conversation.position(),
                    capacity: state.conversation.capacity(),
                };
                let written = reply(stream, &mut state.conversation, &[], &turn, kind);
                if written.is_err() {
                    state.response_uncertain = true;
                }
                Ok(written)
            }
            _ => Err(not_found("route_not_found", "unknown session route")),
        }
    }
}

fn require_loopback(ip: std::net::IpAddr) -> io::Result<()> {
    if ip == Ipv4Addr::LOCALHOST {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "server must bind to 127.0.0.1",
        ))
    }
}

fn not_found(code: &'static str, message: &str) -> ApiError {
    ApiError::new(404, code, message)
}

fn reply(
    stream: &mut TcpStream,
    conversation: &mut Conversation<'_>,
    history: &[(&str, &str)],
    turn: &request::Turn,
    kind: ReplyKind<'_>,
) -> io::Result<()> {
    let mut emitter = Emitter::new(stream, kind, turn.stream);
    // The runtime calls PrefillStarted only after input/context/sampling
    // validation. No successful streaming headers precede that preflight.
    let result = conversation.reply_with_history(history, &turn.user, turn.options, |event| {
        match event {
            StreamEvent::Generation(GenerationEvent::PrefillStarted) => emitter.start()?,
            StreamEvent::Text(text) => emitter.text(text)?,
            _ => (),
        }
        Ok(())
    });
    match result {
        Ok(generation) => emitter.complete(&generation, conversation.position()),
        Err(error) => emitter.fail(error.into()),
    }
}
