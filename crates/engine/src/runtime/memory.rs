//! Conservative reservation sizes for a bounded local scheduler.

use super::Model;
use crate::{Error, Result};

/// Bytes reserved for workspaces, excluding immutable loaded model weights.
/// Device allocations and host-side state have separate accounting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorkspaceMemory {
    pub host: usize,
    pub device: usize,
}

impl WorkspaceMemory {
    pub fn total(self) -> usize {
        self.host.saturating_add(self.device)
    }

    pub fn plus(self, other: Self) -> Self {
        Self {
            host: self.host.saturating_add(other.host),
            device: self.device.saturating_add(other.device),
        }
    }

    pub fn checked_sub(self, other: Self) -> Option<Self> {
        Some(Self {
            host: self.host.checked_sub(other.host)?,
            device: self.device.checked_sub(other.device)?,
        })
    }
}

impl Model {
    /// Conservative upper bound on one session's state and maximum native
    /// tile scratch, including host logits/sampling and text state.
    pub fn session_memory(&self, context: usize) -> Result<WorkspaceMemory> {
        self.check_reservation_shape(context, 1)?;
        self.network
            .session_memory(context, self.tokenizer.vocab_size())
    }

    /// Bound model-owned shared workspace storage, including a CUDA idle
    /// session, the packing arena, and cached cohort shapes up to `batch`.
    pub fn shared_memory(&self, context: usize, batch: usize) -> Result<WorkspaceMemory> {
        self.check_reservation_shape(context, batch)?;
        Ok(self.network.shared_memory(context, batch))
    }

    fn check_reservation_shape(&self, context: usize, batch: usize) -> Result<()> {
        if context == 0
            || context > self.context_limit()
            || batch == 0
            || batch > self.max_decode_batch()
        {
            Err(Error::invalid(
                "workspace reservation exceeds verified context or batch",
            ))
        } else {
            Ok(())
        }
    }
}
