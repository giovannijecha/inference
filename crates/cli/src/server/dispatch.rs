//! Shared route preparation and retained-session ownership transitions.

use inference_core::{Conversation, WorkspaceMemory};
use inference_wire::{http, json};

use super::{
    Server,
    error::{ApiError, Result},
    frames::Frame,
    request,
    response::{self, ReplyKind, ResponsesInfo},
};

pub(super) struct Retained<'a> {
    conversation: Option<Conversation<'a>>,
    reservation: WorkspaceMemory,
    response_uncertain: bool,
    delivering: bool,
}

impl Retained<'_> {
    fn available(&self) -> bool {
        !self.delivering && self.conversation.is_some()
    }

    fn valid(&self) -> bool {
        !self.response_uncertain
            && self
                .conversation
                .as_ref()
                .is_some_and(Conversation::is_valid)
    }

    fn metadata(&self, id: &str, model: &str) -> String {
        let conv = self
            .conversation
            .as_ref()
            .expect("available retained state");
        response::native_session(id, model, conv.capacity(), conv.position(), self.valid())
    }
}

pub(super) enum NativeAction {
    Metadata,
    Reset,
    Delete,
    Turn(request::Turn),
}

pub(super) enum Action {
    Health,
    Models,
    Responses(request::Responses),
    Create(request::CreateSession),
    Native(String, NativeAction),
}

impl Action {
    pub(super) fn generating(&self) -> bool {
        matches!(
            self,
            Self::Responses(_) | Self::Native(_, NativeAction::Turn(_))
        )
    }

    pub(super) fn session_id(&self) -> Option<&str> {
        match self {
            Self::Native(id, _) => Some(id),
            _ => None,
        }
    }
}

pub(super) enum Delivery {
    None,
    Create(String),
    Update(String),
}

pub(super) enum Owner {
    Transient(WorkspaceMemory),
    Retained(String),
}

pub(super) struct GenerationJob<'a> {
    pub(super) conversation: Conversation<'a>,
    pub(super) owner: Owner,
    pub(super) kind: ReplyKind,
    pub(super) streaming: bool,
}

pub(super) enum Prepared<'a> {
    Immediate(Frame, Delivery),
    Generation(Box<GenerationJob<'a>>),
}

impl Prepared<'_> {
    fn json(status: u16, body: String) -> Self {
        Self::Immediate(Frame::json(status, body), Delivery::None)
    }
}

impl<'a> Server<'a> {
    pub(super) fn classify(&self, incoming: http::Request) -> Result<Action> {
        let method = incoming.method.as_str();
        let path = incoming.path.as_str();
        let body = incoming.body.as_str();
        Ok(match (method, path) {
            ("GET", "/health") => Action::Health,
            ("GET", "/v1/models") => Action::Models,
            ("POST", "/v1/responses") => Action::Responses(request::responses(
                body,
                &self.config.model_id,
                self.config.generation,
            )?),
            ("POST", "/v1/sessions") => {
                self.check_retained_limit()?;
                Action::Create(request::create_session(
                    body,
                    &self.config.model_id,
                    self.config.context,
                )?)
            }
            _ => {
                let rest = path
                    .strip_prefix("/v1/sessions/")
                    .ok_or_else(|| not_found("route_not_found", "unknown route"))?;
                let (id, suffix) = rest.split_once('/').unwrap_or((rest, ""));
                self.sessions
                    .get(id)
                    .ok_or_else(|| not_found("session_not_found", "unknown session"))?;
                let action = match (method, suffix) {
                    ("GET", "") => NativeAction::Metadata,
                    ("DELETE", "") => NativeAction::Delete,
                    ("POST", "reset") => {
                        request::empty(body)?;
                        NativeAction::Reset
                    }
                    ("POST", "turns") => {
                        NativeAction::Turn(request::turn(body, self.config.generation)?)
                    }
                    _ => return Err(not_found("route_not_found", "unknown session route")),
                };
                Action::Native(id.to_owned(), action)
            }
        })
    }

    pub(super) fn prepare(&mut self, action: Action) -> Result<Prepared<'a>> {
        match action {
            Action::Health => {
                let extra = if self.scheduling.max_active > 1 {
                    let mut extra = format!(
                        ",\"active_limit\":{},\"batch_limit\":{},\"pending_limit\":{},\"workspace_reserved_bytes\":{},\"workspace_limit_bytes\":{},\"active\":{},\"pending\":{},\"peak_active\":{},\"decode_batch_steps\":{},\"max_batch_used\":{}",
                        self.scheduling.max_active,
                        self.scheduling.max_batch,
                        self.scheduling.max_pending,
                        self.budget.used(),
                        self.budget.limit(),
                        self.stats.active,
                        self.stats.pending,
                        self.stats.peak_active,
                        self.stats.decode_batch_steps,
                        self.stats.max_batch_used
                    );
                    if let Some(memory) = self.model.device_memory()? {
                        use std::fmt::Write as _;
                        write!(
                            &mut extra,
                            ",\"device_owned_bytes\":{},\"device_peak_bytes\":{}",
                            memory.allocated, memory.peak_allocated
                        )
                        .expect("write to String");
                    }
                    extra
                } else {
                    String::new()
                };
                Ok(Prepared::json(
                    200,
                    format!(
                        "{{\"status\":\"ok\",\"model\":{},\"placement\":{},\"context\":{},\"sessions\":{},\"session_limit\":{},\"capabilities\":[\"text\"]{extra}}}",
                        json::quote(&self.config.model_id),
                        json::quote(self.model.placement()),
                        self.config.context,
                        self.sessions.len(),
                        self.scheduling.max_retained
                    ),
                ))
            }
            Action::Models => Ok(Prepared::json(
                200,
                format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"local\",\"created\":{}}}]}}",
                    json::quote(&self.config.model_id),
                    self.registered_at
                ),
            )),
            Action::Responses(request) => self.responses(request),
            Action::Create(request) => self.create(request),
            Action::Native(id, action) => self.native(id, action),
        }
    }

    fn open_conversation(
        &mut self,
        context: usize,
        system: Option<&str>,
    ) -> Result<(Conversation<'a>, WorkspaceMemory)> {
        let reservation = self.budget.reserve(self.model, context)?;
        match self.model.conversation(context, system) {
            Ok(conversation) => Ok((conversation, reservation)),
            Err(error) => {
                self.budget.release(reservation);
                Err(error.into())
            }
        }
    }

    fn responses(&mut self, request: request::Responses) -> Result<Prepared<'a>> {
        let serial = self.next_serial()?;
        let (mut conversation, reservation) =
            self.open_conversation(self.config.context, request.system.as_deref())?;
        let history: Vec<_> = request
            .history
            .iter()
            .map(|(user, assistant)| (user.as_str(), assistant.as_str()))
            .collect();
        if let Err(error) =
            conversation.start_turn(&history, &request.turn.user, request.turn.options)
        {
            drop(conversation);
            self.budget.release(reservation);
            return Err(error.into());
        }
        Ok(Prepared::Generation(Box::new(GenerationJob {
            conversation,
            owner: Owner::Transient(reservation),
            kind: ReplyKind::Responses(ResponsesInfo::new(
                &self.config.model_id,
                serial,
                request.turn.options,
            )),
            streaming: request.turn.stream,
        })))
    }

    fn check_retained_limit(&self) -> Result<()> {
        if self.sessions.len() >= self.scheduling.max_retained {
            Err(ApiError::new(
                409,
                "session_limit",
                "release a retained session before creating another",
            ))
        } else {
            Ok(())
        }
    }

    fn create(&mut self, request: request::CreateSession) -> Result<Prepared<'a>> {
        self.check_retained_limit()?;
        let id = format!("sess_{}", self.next_serial()?);
        let (conversation, reservation) =
            self.open_conversation(request.context, request.system.as_deref())?;
        let state = Retained {
            conversation: Some(conversation),
            reservation,
            response_uncertain: false,
            delivering: true,
        };
        let body = state.metadata(&id, &self.config.model_id);
        self.sessions.insert(id.clone(), state);
        Ok(Prepared::Immediate(
            Frame::json(201, body),
            Delivery::Create(id),
        ))
    }

    pub(super) fn check_native(&self, id: &str, require_valid: bool) -> Result<()> {
        let state = self
            .sessions
            .get(id)
            .ok_or_else(|| not_found("session_not_found", "unknown session"))?;
        if !state.available() {
            return Err(busy());
        }
        if require_valid && !state.valid() {
            return Err(ApiError::new(
                409,
                "session_invalid",
                "reset or release the session before continuing",
            ));
        }
        Ok(())
    }

    pub(super) fn awaiting_delivery(&self, id: &str) -> bool {
        self.sessions.get(id).is_some_and(|state| state.delivering)
    }

    fn native(&mut self, id: String, action: NativeAction) -> Result<Prepared<'a>> {
        self.check_native(&id, matches!(action, NativeAction::Turn(_)))?;
        if matches!(action, NativeAction::Delete) {
            let state = self.sessions.remove(&id).expect("checked session");
            self.budget.release(state.reservation);
            drop(state);
            return Ok(Prepared::json(200, "{\"deleted\":true}".into()));
        }
        let state = self.sessions.get_mut(&id).expect("checked session");
        match action {
            NativeAction::Metadata => Ok(Prepared::json(
                200,
                state.metadata(&id, &self.config.model_id),
            )),
            NativeAction::Reset => {
                state.conversation.as_mut().expect("available").reset()?;
                state.response_uncertain = false;
                state.delivering = true;
                Ok(Prepared::Immediate(
                    Frame::json(200, state.metadata(&id, &self.config.model_id)),
                    Delivery::Update(id),
                ))
            }
            NativeAction::Turn(turn) => {
                let mut conversation = state.conversation.take().expect("available");
                if let Err(error) = conversation.start_turn(&[], &turn.user, turn.options) {
                    state.conversation = Some(conversation);
                    return Err(error.into());
                }
                let kind = ReplyKind::Native {
                    id: id.clone(),
                    cached: conversation.turn_cached_tokens(),
                    capacity: conversation.capacity(),
                };
                Ok(Prepared::Generation(Box::new(GenerationJob {
                    conversation,
                    owner: Owner::Retained(id),
                    kind,
                    streaming: turn.stream,
                })))
            }
            NativeAction::Delete => unreachable!("handled deletion"),
        }
    }

    /// Give the retained slot its state back before the terminal transport
    /// acknowledgement. Neither a second turn nor reset/delete can race it.
    pub(super) fn finish_job(&mut self, owner: Owner, conversation: Conversation<'a>) -> Delivery {
        match owner {
            Owner::Transient(reservation) => {
                drop(conversation);
                self.budget.release(reservation);
                Delivery::None
            }
            Owner::Retained(id) => {
                let state = self.sessions.get_mut(&id).expect("busy slot is retained");
                state.conversation = Some(conversation);
                state.delivering = true;
                Delivery::Update(id)
            }
        }
    }

    /// Delivery success is a transport result, not successful generation.
    /// A failed turn has already invalidated its core state.
    pub(super) fn settle(&mut self, delivery: Delivery, successful: bool) {
        match delivery {
            Delivery::None => (),
            Delivery::Create(id) if !successful => {
                let state = self.sessions.remove(&id).expect("pending create");
                self.budget.release(state.reservation);
                drop(state);
            }
            Delivery::Create(id) | Delivery::Update(id) => {
                let state = self.sessions.get_mut(&id).expect("pending delivery");
                state.delivering = false;
                state.response_uncertain |= !successful;
            }
        }
    }
}

pub(super) fn busy() -> ApiError {
    ApiError::new(
        409,
        "session_busy",
        "session has an active or queued operation",
    )
}

fn not_found(code: &'static str, message: &str) -> ApiError {
    ApiError::new(404, code, message)
}
