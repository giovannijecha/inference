//! Shared session admission and physical headroom across resident models.

use crate::api::error::{ApiError, Result};
use inference_engine::{Error, Model, WorkspaceMemory};

mod platform;
pub(crate) use platform::host_memory;

const MIB: usize = 1024 * 1024;

/// Bounded concurrent service configuration. The default retains the original
/// serial server; concurrency and batching require explicit selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SchedulingConfig {
    pub max_active: usize,
    pub max_batch: usize,
    pub max_pending: usize,
    pub workspace_mib: usize,
    pub prefill_quantum: Option<usize>,
    pub timing: bool,
}

impl Default for SchedulingConfig {
    fn default() -> Self {
        Self {
            max_active: 1,
            max_batch: 1,
            max_pending: 16,
            workspace_mib: 8192,
            prefill_quantum: None,
            timing: false,
        }
    }
}

impl SchedulingConfig {
    pub(crate) fn check_limits(self) -> inference_engine::Result<()> {
        if !(1..=16).contains(&self.max_active)
            || !(1..=self.max_active).contains(&self.max_batch)
            || self.max_pending > 64
            || !(1..=16_384).contains(&self.workspace_mib)
            || self.prefill_quantum == Some(0)
            || (self.max_active == 1 && (self.prefill_quantum.is_some() || self.timing))
        {
            return Err(Error::Invalid(
                "invalid active, batch, pending, prefill or workspace limit for selected device"
                    .into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn validate(self, model: &Model, context: usize) -> inference_engine::Result<()> {
        self.check_limits()?;
        if self.max_batch > model.max_decode_batch()
            || self.prefill_quantum.is_some_and(|n| n > context)
        {
            return Err(Error::Invalid(
                "invalid active, batch, pending, prefill or workspace limit for selected device"
                    .into(),
            ));
        }
        Ok(())
    }
}

pub(crate) struct Budget {
    limit: usize,
    used: WorkspaceMemory,
    lanes: std::collections::BTreeMap<String, WorkspaceMemory>,
    shared: WorkspaceMemory,
    device_credit: Option<usize>,
    base_host_rss: Option<usize>,
}

impl Budget {
    pub(crate) fn new(config: SchedulingConfig) -> Self {
        Self {
            limit: config.workspace_mib * (1 << 20),
            used: Default::default(),
            lanes: Default::default(),
            shared: Default::default(),
            device_credit: None,
            base_host_rss: None,
        }
    }

    pub(crate) fn refresh(&mut self, shared: WorkspaceMemory, credit: Option<usize>) {
        self.shared = shared;
        self.device_credit = credit;
        if self.base_host_rss.is_none() {
            self.base_host_rss = platform::process_rss();
        }
    }
    pub(crate) fn for_model(&self, id: &str) -> WorkspaceMemory {
        self.lanes.get(id).copied().unwrap_or_default()
    }
    pub(crate) fn sessions(&self) -> WorkspaceMemory {
        self.used
    }

    fn host_room(&self, available: usize) -> usize {
        // Mirror `device_credit`: pinned host pools / allocator arenas retained
        // above startup RSS are reused by subsequent workspaces rather than double-allocated.
        let owned = platform::process_rss()
            .and_then(|rss| self.base_host_rss.map(|base| rss.saturating_sub(base)))
            .unwrap_or(0);
        available.saturating_add(owned.min(self.used.host.saturating_add(self.shared.host)))
    }

    pub(crate) fn reserve(
        &mut self,
        id: &str,
        model: &Model,
        context: usize,
    ) -> Result<WorkspaceMemory> {
        let reservation = model.session_memory(context)?;
        let next = self.shared.plus(self.used).plus(reservation);
        if next.total() > self.limit {
            return Err(ApiError::new(
                429,
                "memory_limit",
                "workspace reservation limit reached",
            ));
        }
        let (total, available) = platform::host_memory().map_err(|_| {
            ApiError::new(
                503,
                "host_memory_accounting",
                "host memory accounting unavailable",
            )
        })?;
        // Conservatively leave headroom even if some reservations are already
        // resident. Another process may change availability after admission.
        let host_headroom = platform::host_headroom(context, total);
        if next.host.saturating_add(host_headroom) > self.host_room(available) {
            return Err(ApiError::new(
                503,
                "host_memory_limit",
                "not enough host memory after reserved headroom",
            ));
        }
        if let Some(credit) = self.device_credit {
            let memory = model.device_memory()?.ok_or_else(|| {
                ApiError::new(500, "memory_accounting", "device accounting unavailable")
            })?;
            let room = memory.free.saturating_add(credit);
            let reserve = device_reserve(memory.total);
            if next.device.saturating_add(reserve) > room {
                return Err(ApiError::new(
                    503,
                    "device_memory_limit",
                    "not enough device memory after reserved headroom",
                ));
            }
        }
        let entry = self.lanes.entry(id.to_owned()).or_default();
        *entry = entry.plus(reservation);
        self.used = self.used.plus(reservation);
        Ok(reservation)
    }

    pub(crate) fn release(&mut self, id: &str, reservation: WorkspaceMemory) {
        let entry = self.lanes.get_mut(id).expect("admitted model");
        *entry = entry
            .checked_sub(reservation)
            .expect("model workspace reservation");
        if entry.total() == 0 {
            self.lanes.remove(id);
        }
        self.used = self
            .used
            .checked_sub(reservation)
            .expect("workspace reservation accounting");
    }

    pub(crate) fn used(&self) -> usize {
        self.used.plus(self.shared).total()
    }
    pub(crate) fn limit(&self) -> usize {
        self.limit
    }
}

fn device_reserve(total: usize) -> usize {
    // Keep 5% (256-512 MiB) of genuinely free cuMemGetInfo VRAM (already
    // excluding driver/OS allocations) for CUDA graphs and scratch growth.
    (total / 20).clamp(256 * MIB, 512 * MIB)
}
