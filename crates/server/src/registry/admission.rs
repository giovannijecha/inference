//! Resident weights and shared arena charges are kept separate from live lanes.
use super::{Entry, LoadedModel, ModelRegistry, ModelSpec, ObservedFootprint, WorkspaceMemory};
use crate::Budget;
use crate::{ApiError, SchedulingConfig, ServerConfig, error::Result};
use inference_engine::{Error, Model};
use std::{
    cell::Cell,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

impl ModelRegistry {
    pub(crate) fn configure(&mut self, scheduling: SchedulingConfig) -> Result<()> {
        scheduling.check_limits()?;
        for entry in self.entries.values_mut() {
            if let Some(resident) = entry.loaded.as_mut() {
                resident.shared = shared(&resident.model, resident.context, scheduling)?;
            }
            entry.last_footprint = None;
        }
        self.scheduling = scheduling;
        self.reclaim_for(WorkspaceMemory::default(), 0, None)
    }

    pub fn register_loaded(
        &mut self,
        spec: ModelSpec,
        model: Model,
        scheduling: SchedulingConfig,
    ) -> Result<()> {
        self.configure(scheduling)?;
        let id = spec.id.clone();
        self.register(spec)?;
        if let Err(e) = self.install(&id, Arc::new(model)) {
            self.entries.remove(&id);
            return Err(e);
        }
        Ok(())
    }
    pub(crate) fn embedded(
        model: Arc<Model>,
        config: ServerConfig,
        scheduling: SchedulingConfig,
    ) -> Result<Self> {
        super::catalog::validate_model_id(&config.model_id)?;
        let mut registry = Self::new(
            super::RegistryConfig {
                generation: config.generation,
                ..Default::default()
            },
            |_| Err(Error::Invalid("no backing artifact".into())),
        );
        registry.configure(scheduling)?;
        let id = config.model_id;
        registry.entries.insert(
            id.clone(),
            Entry {
                spec: ModelSpec {
                    id: id.clone(),
                    path: Default::default(),
                    context: Some(config.context),
                },
                generation: config.generation,
                estimated_bytes: 0,
                last_footprint: None,
                loaded: None,
                pinned: Cell::new(0),
            },
        );
        registry.install(&id, model)?;
        Ok(registry)
    }

    pub(crate) fn install(&mut self, id: &str, model: Arc<Model>) -> Result<()> {
        let entry = &self.entries[id];
        let context = entry
            .spec
            .context
            .or(self.config.default_context)
            .unwrap_or_else(|| model.context_limit());
        if !model.supports_chat() {
            return Err(ApiError::unsupported(
                "server requires a verified text chat profile",
            ));
        }
        if context == 0 || context > model.context_limit() {
            return Err(ApiError::bad(
                "server context exceeds verified model capacity",
            ));
        }
        let generation = entry.generation;
        if generation.max_new_tokens == 0 || generation.max_new_tokens > context {
            return Err(ApiError::bad(
                "default output budget exceeds server context",
            ));
        }
        generation
            .sampling
            .validate(model.tokenizer().vocab_size())?;
        let shared = shared(&model, context, self.scheduling)?;
        let vram_bytes = model.device_memory()?.map_or(0, |m| m.allocated);
        let host_bytes = entry.estimated_bytes.saturating_sub(vram_bytes);
        let resident = WorkspaceMemory {
            host: host_bytes,
            device: vram_bytes,
        }
        .plus(shared);
        self.reclaim_for(resident, shared.total(), None)?;
        let entry_mut = self.entries.get_mut(id).unwrap();
        entry_mut.last_footprint = Some(ObservedFootprint {
            host_bytes,
            vram_bytes,
            shared,
            estimated_bytes: entry_mut.estimated_bytes,
        });
        entry_mut.loaded = Some(LoadedModel {
            model,
            context,
            shared,
            retained: 0,
            allocated_workspace: 0,
            host_bytes,
            vram_bytes,
            last_used: Instant::now(),
            loaded_at_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        });
        self.active_model = Some(id.to_owned());
        Ok(())
    }

    pub(crate) fn active_id(&self) -> Option<&str> {
        self.active_model.as_deref()
    }
    pub(crate) fn loaded(&self, id: &str) -> Option<(&Model, usize)> {
        let loaded = self.entries.get(id)?.loaded.as_ref()?;
        Some((&loaded.model, loaded.context))
    }
    // Device free bytes already exclude the workspace of *every* resident.
    // Count those bytes once when comparing the aggregate reservation with
    // real headroom on the shared device.
    pub(crate) fn device_credit(&self, id: &str) -> Option<usize> {
        if self.entries.get(id)?.loaded.as_ref()?.vram_bytes == 0 {
            return None;
        }
        Some(
            self.entries
                .values()
                .filter_map(|e| e.loaded.as_ref())
                .fold(0usize, |bytes, l| {
                    bytes.saturating_add(l.allocated_workspace)
                }),
        )
    }
    pub(crate) fn touch(&mut self, id: &str) {
        if let Some(loaded) = self.entries.get_mut(id).and_then(|e| e.loaded.as_mut()) {
            loaded.last_used = Instant::now()
        }
    }
    pub(crate) fn shared(&self) -> WorkspaceMemory {
        self.entries
            .values()
            .filter_map(|e| e.loaded.as_ref())
            .fold(WorkspaceMemory::default(), |sum, l| sum.plus(l.workspace()))
    }
    pub(super) fn charge(&self) -> WorkspaceMemory {
        self.entries
            .values()
            .filter_map(|e| e.loaded.as_ref())
            .fold(self.sessions, |sum, l| {
                sum.plus(l.workspace()).plus(WorkspaceMemory {
                    host: l.host_bytes,
                    device: l.vram_bytes,
                })
            })
    }
    pub(crate) fn update_sessions(&mut self, budget: &Budget) -> Result<()> {
        self.sessions = budget.sessions();
        for (id, entry) in &mut self.entries {
            if let Some(l) = entry.loaded.as_mut()
                && let Some(device) = l.model.device_memory()?
            {
                l.allocated_workspace = device.allocated.saturating_sub(l.vram_bytes);
                l.retained = l
                    .allocated_workspace
                    .saturating_sub(budget.for_model(id).device);
            }
        }
        Ok(())
    }
    pub(crate) fn allow_session(&mut self, id: &str, additional: WorkspaceMemory) -> Result<()> {
        // Reuse cached allocations of this resident only. Memory owned by
        // another model cannot back a new lane on this one.
        let loaded = self.entries.get_mut(id).unwrap().loaded.as_mut().unwrap();
        let prev_retained = loaded.retained;
        loaded.retained = prev_retained.saturating_sub(additional.device);
        let alone = WorkspaceMemory {
            device: loaded.vram_bytes,
            host: loaded.host_bytes,
        }
        .plus(loaded.shared)
        .plus(additional);
        let result = if self.config.max_host_bytes.is_some_and(|c| alone.host > c)
            || self.config.max_vram_bytes.is_some_and(|c| alone.device > c)
        {
            Err(ApiError::new(
                503,
                "budget_exceeded",
                "model and session exceed memory budget",
            ))
        } else {
            self.reclaim_for(additional, additional.total(), Some(id))
        };
        if result.is_err()
            && let Some(loaded) = self.entries.get_mut(id).and_then(|e| e.loaded.as_mut())
        {
            loaded.retained = prev_retained;
        }
        result
    }
    pub(super) fn prepare_load(&mut self, id: &str) -> Result<()> {
        let entry = &self.entries[id];
        let est = entry.estimated_bytes;
        // 1. Provable lower bound: install() always charges host + device >= est.
        //    When both ceilings are configured, reject provably impossible loads
        //    before invoking the loader and without partially evicting idle models.
        let combined_cap = match (self.config.max_host_bytes, self.config.max_vram_bytes) {
            (Some(max_h), Some(max_v)) => {
                let cap = max_h.saturating_add(max_v);
                if est > cap {
                    return Err(ApiError::new(
                        503,
                        "budget_exceeded",
                        "request exceeds configured memory budget",
                    ));
                }
                let pinned_total = self
                    .entries
                    .values()
                    .filter(|e| e.busy())
                    .filter_map(|e| e.loaded.as_ref())
                    .fold(self.sessions.total(), |sum, l| {
                        sum.saturating_add(l.host_bytes)
                            .saturating_add(l.vram_bytes)
                            .saturating_add(l.workspace().total())
                    });
                if pinned_total.saturating_add(est) > cap {
                    return Err(ApiError::new(
                        409,
                        "memory_pinned",
                        "active requests pin memory",
                    ));
                }
                Some(cap)
            }
            _ => None,
        };
        // 2. Estimate incoming per-tier load without charging one artifact to two
        //    pools: prefer prior observation, else VRAM-first overflow when both
        //    caps exist (which also yields (est, 0) when max_vram_bytes == Some(0)).
        let (need_host, need_vram, need_ws) = match entry.last_footprint {
            Some(prev) if prev.estimated_bytes == est => (
                prev.host_bytes.saturating_add(prev.shared.host),
                prev.vram_bytes.saturating_add(prev.shared.device),
                prev.shared.total(),
            ),
            _ => match (self.config.max_host_bytes, self.config.max_vram_bytes) {
                (Some(_), Some(max_v)) => {
                    let v = est.min(max_v);
                    (est.saturating_sub(v), v, 0)
                }
                (Some(max_h), None) => (est.min(max_h), 0, 0),
                (None, Some(max_v)) => (0, est.min(max_v), 0),
                (None, None) => (0, 0, 0),
            },
        };
        let ws_limit = self.scheduling.workspace_mib.saturating_mul(1 << 20);
        let over = |c: WorkspaceMemory| {
            self.config.max_host_bytes.is_some_and(|h| c.host > h)
                || self.config.max_vram_bytes.is_some_and(|v| c.device > v)
        };
        let mut combined = self.charge().total().saturating_add(est);
        let combined_shortage = combined_cap.is_some_and(|cap| combined > cap);
        let extra = WorkspaceMemory {
            host: need_host,
            device: need_vram,
        };
        let mut charge = self.charge().plus(extra);
        let mut ws_bytes = self
            .shared()
            .total()
            .saturating_add(self.sessions.total())
            .saturating_add(need_ws);
        if !combined_shortage && !over(charge) && ws_bytes <= ws_limit {
            return Ok(());
        }
        let victims = self.idle_lru_victims(Some(id));
        // Phase A: always clear any provable combined-cap shortage with the minimum
        // idle LRU victims (guaranteed feasible after step 1).
        let mut mandatory = 0;
        if let Some(cap) = combined_cap {
            while combined > cap {
                let Some((_, _, shared, weights)) = victims.get(mandatory) else {
                    break;
                };
                let freed = shared.plus(*weights);
                combined = combined.saturating_sub(freed.total());
                charge = charge.checked_sub(freed).expect("resident accounting");
                ws_bytes = ws_bytes.saturating_sub(shared.total());
                mandatory += 1;
            }
        }
        // Phase B: plan optional per-tier/workspace victims on top of Phase A.
        // If idle victims cannot clear an uncertain/historical tier estimate, fall
        // back to Phase A's mandatory set and let install() validate actual footprint.
        let mut count = mandatory;
        while over(charge) || ws_bytes > ws_limit {
            let Some((_, _, shared, weights)) = victims.get(count) else {
                count = mandatory;
                break;
            };
            charge = charge
                .checked_sub(shared.plus(*weights))
                .expect("resident accounting");
            ws_bytes = ws_bytes.saturating_sub(shared.total());
            count += 1;
        }
        self.evict_victims(victims, count)
    }
    fn idle_lru_victims(
        &self,
        keep: Option<&str>,
    ) -> Vec<(Instant, String, WorkspaceMemory, WorkspaceMemory)> {
        let mut victims: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(id, e)| {
                let l = e.loaded.as_ref()?;
                (!e.busy() && Some(id.as_str()) != keep).then(|| {
                    (
                        l.last_used,
                        id.clone(),
                        l.workspace(),
                        WorkspaceMemory {
                            host: l.host_bytes,
                            device: l.vram_bytes,
                        },
                    )
                })
            })
            .collect();
        victims.sort_by_key(|v| v.0);
        victims
    }
    fn evict_victims(
        &mut self,
        victims: Vec<(Instant, String, WorkspaceMemory, WorkspaceMemory)>,
        count: usize,
    ) -> Result<()> {
        for (_, id, _, _) in victims.into_iter().take(count) {
            self.unload(&id)?;
            self.evictions = self.evictions.saturating_add(1);
        }
        Ok(())
    }
    fn reclaim_for(
        &mut self,
        extra: WorkspaceMemory,
        workspace: usize,
        keep: Option<&str>,
    ) -> Result<()> {
        let limit = self.scheduling.workspace_mib.saturating_mul(1 << 20);
        let over = |total: WorkspaceMemory| {
            self.config.max_vram_bytes.is_some_and(|c| total.device > c)
                || self.config.max_host_bytes.is_some_and(|c| total.host > c)
        };
        if over(extra) || workspace > limit {
            return Err(ApiError::new(
                503,
                "budget_exceeded",
                "request exceeds configured memory budget",
            ));
        }
        let mut charge = self.charge().plus(extra);
        let mut bytes = self
            .shared()
            .total()
            .saturating_add(self.sessions.total())
            .saturating_add(workspace);
        if !over(charge) && bytes <= limit {
            return Ok(());
        }
        let victims = self.idle_lru_victims(keep);
        let mut count = 0;
        while over(charge) || bytes > limit {
            let Some((_, _, shared, weights)) = victims.get(count) else {
                if bytes > limit {
                    return Err(ApiError::new(
                        429,
                        "memory_limit",
                        "workspace reservation limit reached",
                    ));
                }
                return Err(ApiError::new(
                    409,
                    "memory_pinned",
                    "active requests pin memory",
                ));
            };
            charge = charge
                .checked_sub(shared.plus(*weights))
                .expect("resident accounting");
            bytes -= shared.total();
            count += 1;
        }
        self.evict_victims(victims, count)
    }
}
impl super::LoadedModel {
    fn workspace(&self) -> WorkspaceMemory {
        WorkspaceMemory {
            device: self.shared.device.max(self.retained),
            host: self.shared.host,
        }
    }
}
fn shared(
    model: &Model,
    context: usize,
    mut scheduling: SchedulingConfig,
) -> Result<WorkspaceMemory> {
    scheduling.max_batch = scheduling.max_batch.min(model.max_decode_batch());
    scheduling.validate(model, context)?;
    Ok(model.shared_memory(context, scheduling.max_batch)?)
}

#[cfg(test)]
#[path = "admission_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "mixed_admission_tests.rs"]
mod mixed_tests;
