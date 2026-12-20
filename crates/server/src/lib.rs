//! One registry, a shared request contract, and bounded local serving.

mod access;
mod admin;
pub use access::Access;
pub use admin::{Admin, cache_path};
mod api;
mod machine;
pub use machine::{MachineLimits, disk_free_bytes, machine_limits};
mod registry;
mod scheduler;
pub mod transport;

pub use api::error::ApiError;
pub use registry::{ModelRegistry, ModelSpec, RegistryConfig};
pub use scheduler::capacity::SchedulingConfig;

use std::{
    io,
    net::{Ipv4Addr, TcpListener, TcpStream},
    sync::Arc,
};

use crate::transport::http;
use inference_engine::{GenerationEvent, GenerationOptions, Model, StreamEvent};

use api::{
    chat::{execute as chat_exec, request as chat_completions},
    error,
    responses::{emit as response, request},
    routes as dispatch,
};
use dispatch::Prepared;
use error::Result;
use frames::Sink;
use response::Emitter;
use scheduler as concurrent;
use scheduler::capacity::Budget;
use transport::{connection, frames};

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

pub struct Server {
    access: Option<Access>,
    admin: Option<Box<dyn Admin>>,
    registry: ModelRegistry,
    scheduling: SchedulingConfig,
    state: State,
}

struct State {
    usage: std::collections::BTreeMap<String, admin::Usage>,
    stats: SchedulerStats,
    budget: Budget,
    serial: u64,
}

impl Server {
    pub fn new(model: Arc<Model>, config: ServerConfig) -> inference_engine::Result<Self> {
        Self::with_scheduling(model, config, Default::default())
    }

    pub fn with_scheduling(
        model: Arc<Model>,
        config: ServerConfig,
        scheduling: SchedulingConfig,
    ) -> inference_engine::Result<Self> {
        let registry = ModelRegistry::embedded(model, config, scheduling)
            .map_err(|e| inference_engine::Error::Invalid(e.message))?;
        Self::scheduled(registry, scheduling)
            .map_err(|e| inference_engine::Error::Invalid(e.message))
    }

    pub fn from_registry(registry: ModelRegistry) -> Result<Self> {
        Self::scheduled(registry, Default::default())
    }
    pub fn managed(
        registry: ModelRegistry,
        scheduling: SchedulingConfig,
        access: Access,
        admin: Box<dyn Admin>,
    ) -> Result<Self> {
        let mut server = Self::initialize(registry, scheduling)?.with_access(access)?;
        server.admin = Some(admin);
        server.rebalance_cache()?;
        Ok(server)
    }

    pub fn scheduled(registry: ModelRegistry, scheduling: SchedulingConfig) -> Result<Self> {
        if registry.is_empty() {
            return Err(ApiError::bad("at least one local model must be registered"));
        }
        Self::initialize(registry, scheduling)
    }

    fn initialize(mut registry: ModelRegistry, scheduling: SchedulingConfig) -> Result<Self> {
        registry.configure(scheduling)?;
        let mut budget = Budget::new(scheduling);
        budget.refresh(registry.shared(), None);
        Ok(Self {
            access: None,
            admin: None,
            registry,
            scheduling,
            state: State {
                usage: Default::default(),
                stats: Default::default(),
                budget,
                serial: 0,
            },
        })
    }

    fn acquire(&mut self, id: &str) -> Result<registry::ModelHandle> {
        self.registry.update_sessions(&self.state.budget)?;
        let result = (|| {
            let handle = self.registry.acquire(id)?;
            let additional = handle.model.session_memory(handle.context)?;
            self.registry.allow_session(id, additional)?;
            Ok(handle)
        })();
        self.state.budget.refresh(
            self.registry.shared(),
            result
                .as_ref()
                .ok()
                .and_then(|_| self.registry.device_credit(id)),
        );
        result
    }

    fn view<'a>(&mut self, id: &str, model: &'a Model, context: usize) -> ModelView<'a, '_> {
        let mut scheduling = self.scheduling;
        scheduling.max_batch = scheduling.max_batch.min(model.max_decode_batch());
        ModelView {
            model,
            config: ServerConfig {
                model_id: id.to_owned(),
                context,
                generation: self.registry.generation(id),
            },
            scheduling,
            state: &mut self.state,
        }
    }

    pub fn run(&mut self, listener: &TcpListener) -> io::Result<()> {
        self.check_bind(listener.local_addr()?.ip())?;
        if self.scheduling.max_active > 1 || !listener.local_addr()?.ip().is_loopback() {
            return concurrent::run(self, listener);
        }
        for connection in listener.incoming() {
            match connection {
                Ok(stream) => {
                    let _ = self.serve_connection(stream);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    pub fn serve_connection(&mut self, mut stream: TcpStream) -> io::Result<()> {
        let local = stream.local_addr()?;
        self.check_bind(local.ip())?;
        let _ = stream.set_nodelay(true);
        let mut buf = Vec::with_capacity(4096);
        for served in 0..128usize {
            let incoming = match http::read_request_buffered(
                &mut stream,
                local.port(),
                &mut buf,
                served > 0,
            ) {
                Ok(Some(req)) => req,
                Ok(None) => return Ok(()),
                Err(error) => {
                    let api: ApiError = error.into();
                    return http::write_json(&mut stream, api.status, &api.json());
                }
            };
            let keep_alive = incoming.keep_alive;
            let messages = incoming.path == "/v1/messages";
            let continue_connection = match self.route(incoming) {
                Ok(dispatch::Request::Generate(target, request)) => {
                    let delivered = self.acquire(&target).and_then(|handle| {
                        let mut view = self.view(&target, &handle.model, handle.context);
                        let action = view.classify(request)?;
                        let prepared = view.prepare(action)?;
                        Ok(view.deliver(prepared, &mut stream, keep_alive))
                    });
                    self.registry.touch(&target);
                    match delivered {
                        Ok(result) => result?,
                        Err(error) => write_error(&mut stream, error, keep_alive, messages)?,
                    }
                }
                Ok(dispatch::Request::Reply(frame)) => {
                    frame.write_with_keep_alive(&mut stream, keep_alive)?;
                    keep_alive
                }
                Err(error) => write_error(&mut stream, error, keep_alive, messages)?,
            };
            if !continue_connection {
                break;
            }
        }
        Ok(())
    }
}

fn write_error(
    stream: &mut TcpStream,
    error: ApiError,
    keep_alive: bool,
    messages: bool,
) -> io::Result<bool> {
    let body = if messages {
        error.messages_json()
    } else {
        error.json()
    };
    frames::Frame::json(error.status, body).write_with_keep_alive(stream, keep_alive)?;
    Ok(keep_alive)
}

#[derive(Default)]
struct SchedulerStats {
    active: usize,
    pending: usize,
    peak_active: usize,
    decode_batch_steps: u64,
    max_batch_used: usize,
    preemptions: u64,
}

struct ModelView<'a, 's> {
    model: &'a Model,
    config: ServerConfig,
    scheduling: SchedulingConfig,
    state: &'s mut State,
}

impl<'a> ModelView<'a, '_> {
    fn deliver(
        &mut self,
        prepared: Prepared<'a>,
        stream: &mut TcpStream,
        keep_alive: bool,
    ) -> io::Result<bool> {
        let can_continue = match prepared {
            Prepared::Chat(job) => {
                let streaming = job.meta.streaming;
                chat_exec::execute_chat_job(self, *job, stream, keep_alive && !streaming)?;
                keep_alive && !streaming
            }
            Prepared::Generation(mut job) => {
                let streaming = job.streaming;
                let started = std::time::Instant::now();
                let mut emitter = Emitter::new(stream, job.kind, streaming);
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
                        self.record(&generation, started.elapsed());
                        emitter.complete(&generation)
                    }
                    Err(error) => emitter.fail(error.into()),
                    Ok(None) => unreachable!("serial generation completed"),
                };
                if written.is_ok() {
                    job.conversation.flush_pending_disk_cache();
                }
                drop(job.conversation);
                self.state
                    .budget
                    .release(&self.config.model_id, job.reservation);
                written?;
                false
            }
        };
        Ok(can_continue)
    }

    fn next_serial(&mut self) -> Result<u64> {
        self.state.serial =
            self.state.serial.checked_add(1).ok_or_else(|| {
                ApiError::new(500, "id_exhausted", "server ID sequence exhausted")
            })?;
        Ok(self.state.serial)
    }
}

fn emit_event<S: Sink>(
    emitter: &mut Emitter<S>,
    event: StreamEvent<'_>,
) -> inference_engine::Result<()> {
    match event {
        StreamEvent::Generation(GenerationEvent::PrefillStarted) => emitter.start()?,
        StreamEvent::Text(text) => emitter.text(text)?,
        _ => (),
    }
    Ok(())
}
