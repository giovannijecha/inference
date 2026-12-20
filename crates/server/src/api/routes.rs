//! Route preparation for transient API requests.

use crate::{
    ModelView, Server,
    chat_completions::{self, ChatCompletionRequest},
    chat_exec::{self, ChatJob},
    error::{ApiError, Result},
    frames::Frame,
    request,
    response::{ReplyKind, ResponsesInfo},
};
use crate::{api::messages, transport::http};
use inference_engine::{Conversation, WorkspaceMemory, json};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Route {
    Health,
    Detail,
    Models,
    Load,
    Unload,
    ChatCompletions,
    Messages,
    Responses,
    Unknown,
}

pub(crate) fn route(method: &str, path: &str) -> Route {
    match (method, path) {
        ("GET", "/health") => Route::Health,
        ("GET", "/health?detail=1") => Route::Detail,
        ("GET", "/v1/models") => Route::Models,
        ("POST", "/v1/models/load") => Route::Load,
        ("POST", "/v1/models/unload") => Route::Unload,
        ("POST", "/v1/chat/completions") => Route::ChatCompletions,
        ("POST", "/v1/messages") => Route::Messages,
        ("POST", "/v1/responses") => Route::Responses,
        _ => Route::Unknown,
    }
}

pub(crate) enum Action {
    ChatCompletions(Box<ChatCompletionRequest>),
    Messages(Box<messages::request::MessagesRequest>),
    Responses(request::Responses),
}

pub(crate) enum Request {
    Generate(String, http::Request),
    Reply(Frame),
}

impl Server {
    pub(crate) fn route(&mut self, mut incoming: http::Request) -> Result<Request> {
        self.authorize(&mut incoming)?;
        self.registry.update_sessions(&self.state.budget)?;
        self.registry.evict_expired(std::time::Instant::now());
        self.state.budget.refresh(self.registry.shared(), None);
        let route = route(&incoming.method, &incoming.path);
        if route == Route::Messages && incoming.unsupported_version {
            return Err(ApiError::bad("unsupported anthropic-version"));
        }
        if incoming.method == "POST"
            && let Some(action) = incoming.path.strip_prefix("/admin/v1/")
        {
            let body = self.dispatch_admin(action, &incoming.body)?;
            return Ok(Request::Reply(Frame::json(200, body)));
        }
        if incoming.method == "GET" && incoming.path == "/metrics" {
            return Ok(Request::Reply(Frame::Metrics(self.metrics())));
        }
        let body = match route {
            Route::Health => r#"{"status":"ok"}"#.into(),
            Route::Detail => self.health(None)?,
            Route::Models => self.registry.models_json(),
            Route::Unknown => return Err(ApiError::new(404, "route_not_found", "unknown route")),
            _ => {
                let value =
                    json::parse(&incoming.body).map_err(|e| ApiError::bad(e.to_string()))?;
                let id = value
                    .as_object()
                    .and_then(|o| o.get("model"))
                    .and_then(json::Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::bad("model must be a nonempty string"))?
                    .to_owned();
                if !self.registry.has_model(&id) {
                    return Err(ApiError::new(
                        404,
                        "model_not_found",
                        "unknown registered model",
                    ));
                }
                if matches!(route, Route::Load | Route::Unload) {
                    self.change_residency(&id, route == Route::Load)?
                } else {
                    return Ok(Request::Generate(id, incoming));
                }
            }
        };
        Ok(Request::Reply(Frame::json(200, body)))
    }
}
pub(crate) struct GenerationJob<'a> {
    pub(crate) conversation: Conversation<'a>,
    pub(crate) reservation: WorkspaceMemory,
    pub(crate) kind: ReplyKind,
    pub(crate) streaming: bool,
}

pub(crate) enum Prepared<'a> {
    Generation(Box<GenerationJob<'a>>),
    Chat(Box<ChatJob<'a>>),
}

impl<'a> ModelView<'a, '_> {
    pub(crate) fn classify(&self, incoming: http::Request) -> Result<Action> {
        let body = incoming.body.as_str();
        match route(&incoming.method, &incoming.path) {
            Route::Messages => Ok(Action::Messages(Box::new(
                messages::request::parse_messages(
                    body,
                    &self.config.model_id,
                    self.config.generation,
                    self.model.tokenizer().vocab_size(),
                )?,
            ))),
            Route::ChatCompletions => Ok(Action::ChatCompletions(Box::new(
                chat_completions::parse_chat_completion(
                    body,
                    &self.config.model_id,
                    self.config.generation,
                    self.model.tokenizer().vocab_size(),
                )?,
            ))),
            Route::Responses => Ok(Action::Responses(request::responses(
                body,
                &self.config.model_id,
                self.config.generation,
            )?)),
            _ => Err(ApiError::new(404, "route_not_found", "unknown route")),
        }
    }

    pub(crate) fn prepare(&mut self, action: Action) -> Result<Prepared<'a>> {
        match action {
            Action::ChatCompletions(request) => Ok(Prepared::Chat(Box::new(
                chat_exec::prepare_chat_job(self, *request)?,
            ))),
            Action::Messages(request) => Ok(Prepared::Chat(Box::new(
                messages::prepare_messages_job(self, *request)?,
            ))),
            Action::Responses(request) => self.responses(request),
        }
    }

    fn open_conversation(
        &mut self,
        context: usize,
        system: Option<&str>,
    ) -> Result<(Conversation<'a>, WorkspaceMemory)> {
        let reservation = self
            .state
            .budget
            .reserve(&self.config.model_id, self.model, context)?;
        match self.model.conversation(context, system) {
            Ok(conversation) => Ok((conversation, reservation)),
            Err(error) => {
                self.state
                    .budget
                    .release(&self.config.model_id, reservation);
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
            conversation.start_cached_turn(&history, &request.turn.user, request.turn.options)
        {
            drop(conversation);
            self.state
                .budget
                .release(&self.config.model_id, reservation);
            return Err(error.into());
        }
        Ok(Prepared::Generation(Box::new(GenerationJob {
            conversation,
            reservation,
            kind: ReplyKind::Responses(ResponsesInfo::new(
                &self.config.model_id,
                self.model.profile().name(),
                serial,
                request.turn.options,
            )),
            streaming: request.turn.stream,
        })))
    }
}
