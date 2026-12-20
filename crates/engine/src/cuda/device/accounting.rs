//! Atomic per-context CUDA allocation accounting and pre-allocation reservations.
//!
//! Each loaded CUDA model owns one `Context` and therefore one `AllocationAccounting`
//! instance. Every tracked device buffer reserves its byte charge *before* calling
//! `cuMemAlloc` and commits into `allocated` only after allocation and initialization
//! succeed. In-flight reservations and explicit promised-byte credits live in
//! `reserved`, keeping committed `allocated`/`peak_allocated` telemetry distinct
//! from total charged (`allocated + reserved`) admission checks.

use crate::{Error, Result};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AllocationLimits {
    resident_vram_bytes: Option<usize>,
    vram_budget_bytes: Option<usize>,
    base_allocated: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::cuda) struct AccountingSnapshot {
    pub allocated: usize,
    pub peak_allocated: usize,
    pub reserved: usize,
    pub peak_charged: usize,
}

#[derive(Default)]
struct AccountingState {
    allocated: usize,
    peak_allocated: usize,
    reserved: usize,
    peak_charged: usize,
    limits: Option<AllocationLimits>,
}

impl AccountingState {
    fn charged(&self) -> Option<usize> {
        self.allocated.checked_add(self.reserved)
    }

    fn remaining_budget(&self) -> Option<usize> {
        let limits = self.limits?;
        let charged = self.allocated.saturating_add(self.reserved);
        let from_resident = limits
            .resident_vram_bytes
            .map(|cap| cap.saturating_sub(charged));
        let from_budget = limits
            .vram_budget_bytes
            .map(|cap| cap.saturating_sub(charged.saturating_sub(limits.base_allocated)));
        match (from_resident, from_budget) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

pub(in crate::cuda) struct AllocationAccounting {
    state: Mutex<AccountingState>,
}

impl AllocationAccounting {
    pub(in crate::cuda) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(AccountingState::default()),
        })
    }

    /// Configures immutable per-context limits once after weights finish loading.
    /// Rejects reconfiguration and rejects an already-exceeded resident ceiling.
    pub(in crate::cuda) fn configure_limits(
        &self,
        resident_vram_bytes: Option<usize>,
        vram_budget_bytes: Option<usize>,
    ) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::device("CUDA accounting lock"))?;
        if state.limits.is_some() {
            return Err(Error::invalid("CUDA allocation limits already configured"));
        }
        let charged = state
            .charged()
            .ok_or_else(|| Error::unsupported("CUDA allocation accounting overflow"))?;
        if let Some(cap) = resident_vram_bytes
            && charged > cap
        {
            return Err(Error::unsupported(format!(
                "loaded model uses {charged} B tracked VRAM, exceeding {cap} B resident cap"
            )));
        }
        if let Some(budget) = vram_budget_bytes
            && state.reserved > budget
        {
            return Err(Error::unsupported(format!(
                "reserved runtime VRAM {} B exceeds {budget} B budget cap",
                state.reserved
            )));
        }
        state.limits = Some(AllocationLimits {
            resident_vram_bytes,
            vram_budget_bytes,
            base_allocated: state.allocated,
        });
        Ok(())
    }

    /// Atomically reserves `bytes` before device allocation. Releases automatically
    /// on drop unless committed or merged.
    pub(in crate::cuda) fn reserve(self: &Arc<Self>, bytes: usize) -> Result<Credit> {
        if bytes == 0 {
            return Ok(Credit {
                accounting: Arc::clone(self),
                bytes: 0,
            });
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::device("CUDA accounting lock"))?;
        let next_charged = state
            .charged()
            .and_then(|c| c.checked_add(bytes))
            .ok_or_else(|| Error::unsupported("CUDA allocation size overflow"))?;
        if let Some(limits) = state.limits {
            if let Some(cap) = limits.resident_vram_bytes
                && next_charged > cap
            {
                return Err(Error::unsupported(format!(
                    "CUDA allocation requires {next_charged} B tracked VRAM, exceeding {cap} B resident cap"
                )));
            }
            if let Some(budget) = limits.vram_budget_bytes {
                let runtime_charged = next_charged.saturating_sub(limits.base_allocated);
                if runtime_charged > budget {
                    return Err(Error::unsupported(format!(
                        "CUDA allocation requires {runtime_charged} B runtime VRAM, exceeding {budget} B budget cap"
                    )));
                }
            }
        }
        state.reserved = state
            .reserved
            .checked_add(bytes)
            .ok_or_else(|| Error::unsupported("CUDA reserved accounting overflow"))?;
        state.peak_charged = state.peak_charged.max(next_charged);
        Ok(Credit {
            accounting: Arc::clone(self),
            bytes,
        })
    }

    /// Atomically transfers freed device bytes from `allocated` directly into
    /// a `Credit` in `reserved`, keeping `allocated + reserved` constant so no
    /// competing thread can claim the freed ceiling during replacement.
    pub(in crate::cuda) fn reclaim_to_credit(self: &Arc<Self>, bytes: usize) -> Credit {
        if bytes == 0 {
            return Credit {
                accounting: Arc::clone(self),
                bytes: 0,
            };
        }
        if let Ok(mut state) = self.state.lock() {
            debug_assert!(state.allocated >= bytes);
            state.allocated = state.allocated.saturating_sub(bytes);
            state.reserved = state.reserved.saturating_add(bytes);
        }
        Credit {
            accounting: Arc::clone(self),
            bytes,
        }
    }

    pub(in crate::cuda) fn account_free(&self, bytes: usize) {
        if let Ok(mut state) = self.state.lock() {
            debug_assert!(state.allocated >= bytes);
            state.allocated = state.allocated.saturating_sub(bytes);
        }
    }

    pub(in crate::cuda) fn remaining_budget(&self) -> Option<usize> {
        self.state.lock().ok().and_then(|s| s.remaining_budget())
    }

    pub(in crate::cuda) fn snapshot(&self) -> AccountingSnapshot {
        self.state
            .lock()
            .map(|s| AccountingSnapshot {
                allocated: s.allocated,
                peak_allocated: s.peak_allocated,
                reserved: s.reserved,
                peak_charged: s.peak_charged,
            })
            .unwrap_or_default()
    }

    fn commit(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        if let Ok(mut state) = self.state.lock() {
            debug_assert!(state.reserved >= bytes);
            state.reserved = state.reserved.saturating_sub(bytes);
            state.allocated = state.allocated.saturating_add(bytes);
            state.peak_allocated = state.peak_allocated.max(state.allocated);
            let charged = state.allocated.saturating_add(state.reserved);
            state.peak_charged = state.peak_charged.max(charged);
        }
    }

    fn release_reserved(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        if let Ok(mut state) = self.state.lock() {
            debug_assert!(state.reserved >= bytes);
            state.reserved = state.reserved.saturating_sub(bytes);
        }
    }
}

/// RAII token representing `bytes` already reserved in `AllocationAccounting`.
pub(crate) struct Credit {
    accounting: Arc<AllocationAccounting>,
    bytes: usize,
}

impl Credit {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn split(&mut self, part: usize) -> Result<Self> {
        if part > self.bytes {
            return Err(Error::invalid("CUDA credit split exceeds reserved bytes"));
        }
        self.bytes -= part;
        Ok(Self {
            accounting: Arc::clone(&self.accounting),
            bytes: part,
        })
    }

    pub(in crate::cuda) fn belongs_to(&self, accounting: &Arc<AllocationAccounting>) -> bool {
        Arc::ptr_eq(&self.accounting, accounting)
    }

    /// Merges another credit from the exact same accounting owner.
    /// Rejects cross-owner tokens and arithmetic overflow in both debug and release builds
    /// without mutating `self` or double-releasing `other`.
    pub(crate) fn merge(&mut self, mut other: Self) -> Result<()> {
        if !Arc::ptr_eq(&self.accounting, &other.accounting) {
            return Err(Error::invalid("CUDA credit belongs to a different context"));
        }
        self.bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or_else(|| Error::unsupported("CUDA credit size overflow"))?;
        other.bytes = 0;
        Ok(())
    }

    pub(in crate::cuda) fn commit(mut self) {
        let bytes = self.bytes;
        self.bytes = 0;
        self.accounting.commit(bytes);
    }

    /// Keeps bytes permanently charged in `reserved` when physical cleanup after
    /// an initialization failure could not be confirmed, without bumping committed
    /// `allocated` or `peak_allocated`.
    pub(in crate::cuda) fn retain_charged(mut self) {
        self.bytes = 0;
    }
}

/// Finalizes an allocated buffer's zero-initialization and failure cleanup accounting,
/// returning `Some(credit)` on confirmed cleanup so callers can retain promised headroom
/// without exposing an uncharged gap, or `None` with conservative charge retention when
/// device cleanup cannot be confirmed.
pub(in crate::cuda) fn finalize_buffer_init_retaining(
    credit: Credit,
    zero: bool,
    zero_op: impl FnOnce() -> Result<()>,
    free_op: impl FnOnce() -> bool,
) -> std::result::Result<(), (Error, Option<Credit>)> {
    if zero && let Err(err) = zero_op() {
        if free_op() {
            return Err((err, Some(credit)));
        }
        credit.retain_charged();
        return Err((err, None));
    }
    credit.commit();
    Ok(())
}

/// Finalizes an allocated buffer's zero-initialization and failure cleanup accounting.
/// Returns budget only when cleanup is confirmed; retains charge conservatively on
/// unconfirmed cleanup without falsely bumping committed `allocated`/`peak_allocated`.
#[cfg(test)]
pub(in crate::cuda) fn finalize_buffer_init(
    credit: Credit,
    zero: bool,
    zero_op: impl FnOnce() -> Result<()>,
    free_op: impl FnOnce() -> bool,
) -> Result<()> {
    finalize_buffer_init_retaining(credit, zero, zero_op, free_op).map_err(|(err, _)| err)
}

impl Drop for Credit {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let bytes = self.bytes;
            self.bytes = 0;
            self.accounting.release_reserved(bytes);
        }
    }
}

#[cfg(test)]
#[path = "accounting_tests.rs"]
mod tests;
