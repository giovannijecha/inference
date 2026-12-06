//! One loaded model, a shared request contract, and bounded local serving.

mod capacity;
mod concurrent;
mod dispatch;
mod error;
mod frames;
mod request;
mod response;

pub use capacity::SchedulingConfig;

use std::{
    collections::BTreeMap,
    io,
    net::{Ipv4Addr, TcpListener, TcpStream},
    time::{SystemTime, UNIX_EPOCH},
};

use inference_core::{Error, GenerationEvent, GenerationOptions, Model, StreamEvent};
use inference_wire::http;

use capacity::Budget;
use dispatch::{Prepared, Retained};
use error::{ApiError, Result};
use frames::Sink;
use response::Emitter;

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

#[derive(Default)]
struct SchedulerStats {
    active: usize,
    pending: usize,
    peak_active: usize,
    decode_batch_steps: u64,
    max_batch_used: usize,
}

pub struct Server<'a> {
    model: &'a Model,
    config: ServerConfig,
    scheduling: SchedulingConfig,
    budget: Budget,
    stats: SchedulerStats,
    sessions: BTreeMap<String, Retained<'a>>,
    serial: u64,
    registered_at: u64,
}

impl<'a> Server<'a> {
    pub fn new(model: &'a Model, config: ServerConfig) -> inference_core::Result<Self> {
        Self::with_scheduling(model, config, SchedulingConfig::default())
    }

    pub fn with_scheduling(
        model: &'a Model,
        config: ServerConfig,
        scheduling: SchedulingConfig,
    ) -> inference_core::Result<Self> {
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
        scheduling.validate(model, config.context)?;
        let budget = Budget::new(model, config.context, scheduling)?;
        Ok(Self {
            model,
            config,
            scheduling,
            budget,
            stats: SchedulerStats::default(),
            sessions: BTreeMap::new(),
            serial: 0,
            registered_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        })
    }

    /// The default keeps the original one-connection fast path. Explicit
    /// concurrency uses a bounded transport with one compute owner.
    pub fn run(&mut self, listener: &TcpListener) -> io::Result<()> {
        require_loopback(listener.local_addr()?.ip())?;
        if self.scheduling.max_active > 1 {
            return concurrent::run(self, listener);
        }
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

    /// Serve one real HTTP connection synchronously; also supports matched
    /// direct/API comparisons without a second engine.
    pub fn serve_connection(&mut self, mut stream: TcpStream) -> io::Result<()> {
        let local = stream.local_addr()?;
        require_loopback(local.ip())?;
        let prepared = match http::read_request(&mut stream, local.port()) {
            Ok(request) => self
                .classify(request)
                .and_then(|action| self.prepare(action)),
            Err(error) => Err(error.into()),
        };
        match prepared {
            Err(error) => http::write_json(&mut stream, error.status, &error.json()),
            Ok(Prepared::Immediate(frame, delivery)) => {
                let written = frame.write(&mut stream);
                self.settle(delivery, written.is_ok());
                written
            }
            Ok(Prepared::Generation(mut job)) => {
                let mut emitter = Emitter::new(&mut stream, job.kind, job.streaming);
                let result = loop {
                    match job
                        .conversation
                        .advance_turn(usize::MAX, |event| emit_event(&mut emitter, event))
                    {
                        Ok(None) => (),
                        result => break result,
                    }
                };
                let written = match result {
                    Ok(Some(generation)) => {
                        emitter.complete(&generation, job.conversation.position())
                    }
                    Err(error) => emitter.fail(error.into()),
                    Ok(None) => unreachable!("serial generation completed"),
                };
                let delivery = self.finish_job(job.owner, job.conversation);
                self.settle(delivery, written.is_ok());
                written
            }
        }
    }

    fn next_serial(&mut self) -> Result<u64> {
        self.serial = self
            .serial
            .checked_add(1)
            .ok_or_else(|| ApiError::new(500, "id_exhausted", "server ID sequence exhausted"))?;
        Ok(self.serial)
    }
}

fn emit_event<S: Sink>(
    emitter: &mut Emitter<S>,
    event: StreamEvent<'_>,
) -> inference_core::Result<()> {
    match event {
        StreamEvent::Generation(GenerationEvent::PrefillStarted) => emitter.start()?,
        StreamEvent::Text(text) => emitter.text(text)?,
        _ => (),
    }
    Ok(())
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
