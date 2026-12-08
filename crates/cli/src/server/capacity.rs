//! Explicit admission bounds for the one loaded model and its workspaces.

use super::error::{ApiError, Result};
use inference_core::{Error, Model, WorkspaceMemory};

mod platform;

const MIB: usize = 1024 * 1024;

/// Bounded concurrent service configuration. The default retains the original
/// serial server; concurrency and batching require explicit selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SchedulingConfig {
    pub max_active: usize,
    pub max_batch: usize,
    pub max_retained: usize,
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
            max_retained: 2,
            max_pending: 16,
            workspace_mib: 4096,
            prefill_quantum: None,
            timing: false,
        }
    }
}

impl SchedulingConfig {
    pub(super) fn validate(self, model: &Model, context: usize) -> inference_core::Result<()> {
        if !(1..=8).contains(&self.max_active)
            || !(1..=self.max_active.min(model.max_decode_batch())).contains(&self.max_batch)
            || !(1..=8).contains(&self.max_retained)
            || self.max_pending > 16
            || !(1..=16_384).contains(&self.workspace_mib)
            || self.prefill_quantum.is_some_and(|n| n == 0 || n > context)
            || (self.max_active == 1 && (self.prefill_quantum.is_some() || self.timing))
        {
            return Err(Error::Invalid("invalid active, batch, retained, pending, prefill or workspace limit for selected device".into()));
        }
        Ok(())
    }
}

pub(super) struct Budget {
    limit: usize,
    used: WorkspaceMemory,
    base_device_owned: Option<usize>,
}

impl Budget {
    pub(super) fn new(
        model: &Model,
        context: usize,
        config: SchedulingConfig,
    ) -> inference_core::Result<Self> {
        let used = model.shared_memory(context, config.max_batch)?;
        let limit = config.workspace_mib * MIB;
        if used.total() > limit {
            return Err(Error::Invalid(
                "workspace limit is below shared storage reservation".into(),
            ));
        }
        let base_device_owned = model.device_memory()?.map(|memory| memory.allocated);
        Ok(Self {
            limit,
            used,
            base_device_owned,
        })
    }

    pub(super) fn reserve(&mut self, model: &Model, context: usize) -> Result<WorkspaceMemory> {
        let reservation = model.session_memory(context)?;
        let next = self.used.plus(reservation);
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
        if next.host.saturating_add(host_headroom) > available {
            return Err(ApiError::new(
                503,
                "host_memory_limit",
                "not enough host memory after reserved headroom",
            ));
        }
        if let Some(base) = self.base_device_owned {
            let memory = model.device_memory()?.ok_or_else(|| {
                ApiError::new(500, "memory_accounting", "device accounting unavailable")
            })?;
            let workspace_owned = memory.allocated.saturating_sub(base);
            let room = memory.free.saturating_add(workspace_owned);
            let reserve = (memory.total / 10).max(1024 * MIB);
            if next.device.saturating_add(reserve) > room {
                return Err(ApiError::new(
                    503,
                    "device_memory_limit",
                    "not enough device memory after reserved headroom",
                ));
            }
        }
        self.used = next;
        Ok(reservation)
    }

    pub(super) fn release(&mut self, reservation: WorkspaceMemory) {
        self.used = self
            .used
            .checked_sub(reservation)
            .expect("workspace reservation accounting");
    }

    pub(super) fn used(&self) -> usize {
        self.used.total()
    }
    pub(super) fn limit(&self) -> usize {
        self.limit
    }
}
