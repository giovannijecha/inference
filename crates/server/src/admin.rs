//! A settings owner stages an edit. The service commits only after validation.
use super::{ApiError, ModelSpec, Server, error::Result};
use inference_engine::json;
mod cache;
mod status;
pub(crate) use status::Usage;
#[cfg(test)]
mod tests;
use std::{
    io,
    path::{Path, PathBuf},
};

pub trait Admin: Send {
    fn prepare(&mut self, action: &str, body: &str) -> io::Result<(Option<ModelSpec>, String)>;
    fn commit(&mut self) -> io::Result<()>;
    fn cache_root(&self) -> &Path;
    fn cache_limit_mib(&self) -> usize;
}

/// A model ID can contain separators and must never be treated as a path.
pub fn cache_path(root: &Path, id: &str) -> PathBuf {
    use std::fmt::Write;
    let mut name = String::from("model-");
    for b in inference_engine::Sha256::digest(id.as_bytes()) {
        write!(name, "{b:02x}").expect("writing to string");
    }
    root.join(name)
}

fn storage(error: io::Error) -> ApiError {
    let status = match error.kind() {
        io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => 400,
        io::ErrorKind::PermissionDenied => 403,
        io::ErrorKind::AlreadyExists => 409,
        io::ErrorKind::NotFound => 404,
        _ => 500,
    };
    ApiError::new(status, "administration_error", error.to_string())
}

impl Server {
    pub(crate) fn dispatch_admin(&mut self, action: &str, body: &str) -> Result<String> {
        let value = json::parse(body).map_err(|e| ApiError::bad(e.to_string()))?;
        let obj = value
            .as_object()
            .ok_or_else(|| ApiError::bad("expected an object"))?;
        let model = obj
            .get("model")
            .map(|v| {
                v.as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::bad("invalid model"))
            })
            .transpose()?;
        let require_id = || model.ok_or_else(|| ApiError::bad("missing model"));
        let only = |allowed: &[&str]| {
            if obj.keys().all(|k| allowed.contains(&k.as_str())) {
                Ok(())
            } else {
                Err(ApiError::bad("unexpected administration parameter"))
            }
        };
        match action {
            "models/list" => {
                only(&[])?;
                Ok(self.registry.models_json())
            }
            "status" | "cache/status" => {
                only(&["model"])?;
                if let Some(id) = model
                    && !self.registry.has_model(id)
                {
                    return Err(ApiError::new(
                        404,
                        "model_not_found",
                        "unknown registered model",
                    ));
                }
                if action == "status" {
                    self.health(model)
                } else {
                    self.cache_status(model)
                }
            }
            "models/load" | "models/unload" => {
                only(&["model"])?;
                self.change_residency(require_id()?, action == "models/load")
            }
            "cache/clear" => {
                only(&["model", "all"])?;
                if !matches!(
                    (model, obj.get("all")),
                    (Some(_), None) | (None, Some(json::Value::Bool(true)))
                ) {
                    return Err(ApiError::bad("specify one model or all=true"));
                }
                self.clear_cache(model)
            }
            "models/add" | "models/pull" | "models/remove" | "models/verify" | "cache/limit" => {
                let adding = matches!(action, "models/add" | "models/pull");
                if adding || action == "models/remove" {
                    self.registry.check_change(require_id()?, adding)?;
                }
                if action == "cache/limit" {
                    self.require_idle(None)?;
                }
                let store = self
                    .admin
                    .as_mut()
                    .ok_or_else(|| ApiError::unsupported("no settings store"))?;
                let (spec, response) = store.prepare(action, body).map_err(storage)?;
                if action == "models/verify" {
                    return Ok(response);
                }
                if adding {
                    let spec = spec
                        .filter(|s| Some(s.id.as_str()) == model)
                        .ok_or_else(|| ApiError::bad("missing registration"))?;
                    self.registry.register(spec)?;
                }
                if let Err(e) = store.commit() {
                    if adding {
                        self.registry.forget(require_id()?)
                    }
                    return Err(storage(e));
                }
                if action == "models/remove" {
                    let id = require_id()?;
                    self.registry.forget(id);
                    self.state.usage.remove(id);
                }
                if action == "cache/limit" {
                    // A disabled cache owns no writer. Reopen lazily with the new setting.
                    self.unload_idle(None)?;
                }
                self.rebalance_cache()?;
                Ok(response)
            }
            _ => Err(ApiError::new(
                404,
                "route_not_found",
                "unknown administration action",
            )),
        }
    }

    pub(crate) fn change_residency(&mut self, id: &str, load: bool) -> Result<String> {
        let name = json::quote(id);
        let result = if load {
            self.registry.ensure_loaded(id).map(|(model, _)| {
                format!(
                    r#"{{"id":{name},"status":"loaded","profile":{}}}"#,
                    json::quote(model.profile().name())
                )
            })
        } else {
            self.registry.unload(id).map(|unloaded| {
                format!(r#"{{"id":{name},"status":"unloaded","unloaded":{unloaded}}}"#)
            })
        };
        self.state.budget.refresh(self.registry.shared(), None);
        result
    }
}
