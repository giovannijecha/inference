//! Multi-model local registry with explicit VRAM/RAM budgets, lazy loading,
//! LRU idle eviction, idle TTL expiration, and explicit `409`/`503` errors.

use std::{
    cell::Cell,
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use inference_engine::json;
use inference_engine::{GenerationOptions, Model};

use super::error::{ApiError, Result};
mod admission;
mod catalog;
mod management;
use crate::SchedulingConfig;
use catalog::{artifact_bytes, validate_model_id};
use inference_engine::WorkspaceMemory;

/// Declarative registration entry for one local model artifact.
#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub id: String,
    pub path: PathBuf,
    pub context: Option<usize>,
}

/// Memory budget and idle eviction settings for a multi-model registry.
#[derive(Clone, Copy, Debug, Default)]
pub struct RegistryConfig {
    pub max_vram_bytes: Option<usize>,
    pub max_host_bytes: Option<usize>,
    pub idle_ttl: Option<Duration>,
    pub default_context: Option<usize>,
    pub generation: GenerationOptions,
}

struct LoadedModel {
    model: Arc<Model>,
    vram_bytes: usize,
    host_bytes: usize,
    shared: WorkspaceMemory,
    retained: usize,
    allocated_workspace: usize,
    context: usize,
    last_used: Instant,
    loaded_at_unix: u64,
}

#[derive(Clone, Copy)]
struct ObservedFootprint {
    host_bytes: usize,
    vram_bytes: usize,
    shared: WorkspaceMemory,
    estimated_bytes: usize,
}

struct Entry {
    spec: ModelSpec,
    generation: GenerationOptions,
    estimated_bytes: usize,
    last_footprint: Option<ObservedFootprint>,
    loaded: Option<LoadedModel>,
    pinned: Cell<usize>,
}

impl Entry {
    fn busy(&self) -> bool {
        self.pinned.get() > 0
            || self
                .loaded
                .as_ref()
                .is_some_and(|l| Arc::strong_count(&l.model) > 1)
    }
}

/// A clone keeps the model resident even while unrelated entries are replaced.
pub(crate) struct ModelHandle {
    pub(crate) model: Arc<Model>,
    pub(crate) context: usize,
}

type ModelLoader = Box<dyn Fn(&ModelSpec) -> inference_engine::Result<Model> + Send>;

/// Bounded local multi-model registry owned by one serving loop.
pub struct ModelRegistry {
    entries: BTreeMap<String, Entry>,
    loader: ModelLoader,
    config: RegistryConfig,
    active_model: Option<String>,
    evictions: u64,
    scheduling: SchedulingConfig,
    sessions: WorkspaceMemory,
    cache_share: Option<u64>,
}

impl ModelRegistry {
    pub fn new(
        config: RegistryConfig,
        loader: impl Fn(&Path) -> inference_engine::Result<Model> + Send + 'static,
    ) -> Self {
        Self::with_specs(config, move |spec| loader(&spec.path))
    }

    pub fn with_specs(
        config: RegistryConfig,
        loader: impl Fn(&ModelSpec) -> inference_engine::Result<Model> + Send + 'static,
    ) -> Self {
        Self {
            entries: BTreeMap::new(),
            loader: Box::new(loader),
            config,
            active_model: None,
            evictions: 0,
            scheduling: Default::default(),
            sessions: Default::default(),
            cache_share: None,
        }
    }

    pub fn config(&self) -> RegistryConfig {
        self.config
    }

    /// Registers a named local model without loading its weights yet.
    pub fn register(&mut self, spec: ModelSpec) -> Result<()> {
        validate_model_id(&spec.id)?;
        if self.entries.contains_key(&spec.id) {
            return Err(ApiError::new(
                409,
                "duplicate_model",
                "model ID is already registered",
            ));
        }
        let estimated_bytes = artifact_bytes(&spec.path).ok_or_else(|| {
            ApiError::new(400, "invalid_model_path", "registered model path not found")
        })?;
        self.entries.insert(
            spec.id.clone(),
            Entry {
                spec,
                generation: self.config.generation,
                estimated_bytes,
                last_footprint: None,
                loaded: None,
                pinned: Cell::new(0),
            },
        );
        Ok(())
    }

    pub fn set_generation(&mut self, id: &str, options: GenerationOptions) -> Result<()> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| ApiError::bad("unknown model"))?;
        if entry.loaded.is_some() {
            return Err(ApiError::bad("set generation before loading"));
        }
        entry.generation = options;
        entry.last_footprint = None;
        Ok(())
    }

    pub(crate) fn generation(&self, id: &str) -> GenerationOptions {
        self.entries[id].generation
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has_model(&self, id: &str) -> bool {
        self.entries.contains_key(id)
    }

    /// Pins a loaded model against eviction/unload while in active use.
    pub fn pin(&self, id: &str) -> Result<()> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| ApiError::new(404, "model_not_found", "unknown registered model"))?;
        if entry.loaded.is_none() {
            return Err(ApiError::new(
                409,
                "model_not_loaded",
                "model must be loaded before pinning",
            ));
        }
        let next = entry
            .pinned
            .get()
            .checked_add(1)
            .ok_or_else(|| ApiError::new(500, "pin_overflow", "model pin count exhausted"))?;
        entry.pinned.set(next);
        Ok(())
    }

    /// Releases one pin on a model.
    pub fn unpin(&self, id: &str) {
        if let Some(entry) = self.entries.get(id) {
            entry.pinned.set(entry.pinned.get().saturating_sub(1));
        }
    }

    pub(crate) fn acquire(&mut self, id: &str) -> Result<ModelHandle> {
        let (_, context) = self.ensure_loaded(id)?;
        let model = self.entries[id]
            .loaded
            .as_ref()
            .expect("loaded model")
            .model
            .clone();
        Ok(ModelHandle { model, context })
    }

    /// Evicts any idle loaded model whose idle age exceeds `idle_ttl`.
    pub fn evict_expired(&mut self, now: Instant) -> usize {
        let Some(ttl) = self.config.idle_ttl else {
            return 0;
        };
        let expired: Vec<String> = self
            .entries
            .iter()
            .filter_map(|(id, e)| {
                let loaded = e.loaded.as_ref()?;
                (!e.busy() && now.saturating_duration_since(loaded.last_used) >= ttl)
                    .then(|| id.clone())
            })
            .collect();
        let count = expired.len();
        for id in expired {
            if let Some(e) = self.entries.get_mut(&id) {
                e.loaded = None;
                self.evictions = self.evictions.saturating_add(1);
                if self.active_model.as_deref() == Some(id.as_str()) {
                    self.active_model = None;
                }
            }
        }
        count
    }

    /// Ensures `id` is loaded, performing LRU idle eviction if needed to stay
    /// within configured VRAM/host budgets. Returns `503` if the single model
    /// exceeds budget or `409` if pinned models prevent reclaiming room.
    pub fn ensure_loaded(&mut self, id: &str) -> Result<(&Model, usize)> {
        let now = Instant::now();
        self.evict_expired(now);
        if !self.entries.contains_key(id) {
            return Err(ApiError::new(
                404,
                "model_not_found",
                "unknown registered model",
            ));
        }
        let already_loaded = if let Some(entry) = self.entries.get_mut(id)
            && let Some(loaded) = entry.loaded.as_mut()
        {
            loaded.last_used = now;
            true
        } else {
            false
        };
        if already_loaded {
            self.active_model = Some(id.to_owned());
            let entry = &self.entries[id];
            let loaded = entry.loaded.as_ref().expect("already loaded");
            return Ok((&loaded.model, loaded.context));
        }

        let entry = &self.entries[id];
        if entry.spec.path.as_os_str().is_empty() {
            return Err(ApiError::new(
                409,
                "model_not_reloadable",
                "no artifact path registered",
            ));
        }
        self.prepare_load(id)?;
        let model = (self.loader)(&self.entries[id].spec)?;
        if let Some(share) = self.cache_share {
            model.set_disk_cache_limit(share)?;
        }
        self.install(id, Arc::new(model))?;
        let loaded = self.entries[id].loaded.as_ref().expect("installed");
        Ok((&loaded.model, loaded.context))
    }

    /// Explicitly unloads a registered model. Returns `409` if pinned.
    pub fn unload(&mut self, id: &str) -> Result<bool> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| ApiError::new(404, "model_not_found", "unknown registered model"))?;
        if entry.busy() {
            return Err(ApiError::new(
                409,
                "model_busy",
                "cannot unload model with active pinned requests",
            ));
        }
        let was_loaded = entry.loaded.take().is_some();
        if was_loaded && self.active_model.as_deref() == Some(id) {
            self.active_model = None;
        }
        Ok(was_loaded)
    }

    /// OpenAI-compatible `GET /v1/models` payload with live load status and memory.
    pub fn models_json(&self) -> String {
        let now = Instant::now();
        let items: Vec<String> = self
            .entries
            .values()
            .map(|e| match &e.loaded {
                Some(loaded) => format!(
                    r#"{{"id":{},"object":"model","owned_by":"local","status":"loaded","profile":{},"vram_bytes":{},"host_bytes":{},"last_used_s":{},"created":{}}}"#,
                    json::quote(&e.spec.id),
                    json::quote(loaded.model.profile().name()),
                    loaded.vram_bytes.saturating_add(loaded.retained),
                    loaded.host_bytes,
                    now.saturating_duration_since(loaded.last_used).as_secs(),
                    loaded.loaded_at_unix,
                ),
                None => format!(
                    r#"{{"id":{},"object":"model","owned_by":"local","status":"unloaded","vram_bytes":0,"host_bytes":0,"estimated_bytes":{}}}"#,
                    json::quote(&e.spec.id),
                    e.estimated_bytes,
                ),
            })
            .collect();
        format!(r#"{{"object":"list","data":[{}]}}"#, items.join(","))
    }

    /// Extended `GET /health` payload with loaded/registered models and budgets.
    pub(crate) fn health_json(&self, extra: &str) -> String {
        let loaded: Vec<String> = self
            .entries
            .iter()
            .filter_map(|(id, e)| e.loaded.as_ref().map(|_| json::quote(id)))
            .collect();
        let registered: Vec<String> = self.entries.keys().map(|id| json::quote(id)).collect();
        let active_field = match &self.active_model {
            Some(id) => json::quote(id),
            None => "null".to_owned(),
        };
        let vram_limit = self
            .config
            .max_vram_bytes
            .map_or_else(|| "null".to_owned(), |v| v.to_string());
        let host_limit = self
            .config
            .max_host_bytes
            .map_or_else(|| "null".to_owned(), |v| v.to_string());
        format!(
            r#"{{"status":"ok","active_model":{active_field},"loaded_models":[{}],"registered_models":[{}],"vram_used_bytes":{},"vram_limit_bytes":{vram_limit},"host_used_bytes":{},"host_limit_bytes":{host_limit},"model_evictions":{},"capabilities":["text","chat_completions","tools","json_schema","responses","messages","multi_model"]{extra}}}"#,
            loaded.join(","),
            registered.join(","),
            self.charge().device,
            self.charge().host,
            self.evictions,
        )
    }
}
