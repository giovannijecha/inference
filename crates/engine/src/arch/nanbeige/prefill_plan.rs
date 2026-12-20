//! Pre-mutation VRAM tile planning for `nanbeige` single and packed prefill.

use super::{
    weights::Network,
    workspace::{CudaScratch, INITIAL_SCRATCH_CAP},
};
use crate::{Error, Result, cuda::Cuda};

/// Explicit outcome of pre-mutation tile capacity planning so non-capacity
/// errors (device queries, poisoned locks, arithmetic overflow) propagate
/// directly instead of triggering fallback replanning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TilePlan {
    /// Largest feasible tile in `1..=want`.
    Fit(usize),
    /// Even `tile == 1` exceeds remaining device budget or live driver reserve.
    NoFit {
        min_budget_bytes: usize,
        avail_budget: Option<usize>,
        min_live_bytes: usize,
        avail_live: usize,
    },
}

impl TilePlan {
    pub(super) fn into_result(self) -> Result<usize> {
        match self {
            Self::Fit(tile) => Ok(tile),
            Self::NoFit {
                min_budget_bytes,
                avail_budget,
                min_live_bytes,
                avail_live,
            } => {
                if let Some(b) = avail_budget
                    && min_budget_bytes > b
                {
                    return Err(Error::unsupported(format!(
                        "nanbeige prefill requires at least {min_budget_bytes} B additional VRAM, exceeding {b} B remaining budget"
                    )));
                }
                Err(Error::unsupported(format!(
                    "nanbeige prefill requires at least {min_live_bytes} B free VRAM above {} MiB driver reserve (available: {avail_live} B)",
                    crate::runtime::placement::window::DRIVER_HEADROOM >> 20
                )))
            }
        }
    }
}

impl Network<Cuda> {
    pub(super) fn layer_projection_matrices(&self) -> Vec<&crate::cuda::Matrix> {
        let mut out = Vec::with_capacity(self.layers.len() * 4 + 1);
        for layer in &self.layers {
            out.push(&layer.q);
            out.push(&layer.o);
            out.push(&layer.gate);
            out.push(&layer.down);
        }
        out.push(&self.output);
        out
    }

    /// Returns `(budget_add, live_net_add)` bytes required by `with_scratch(tile)`
    /// under the current `shared_scratch` state.
    pub(super) fn scratch_tile_cost(&self, tile: usize) -> Result<(usize, usize)> {
        let need = tile.max(1);
        let target_cap = need
            .next_power_of_two()
            .clamp(INITIAL_SCRATCH_CAP, 1024)
            .max(need);
        let target_bytes = CudaScratch::required_bytes(&self.config, target_cap);
        let guard = self
            .shared_scratch
            .lock()
            .map_err(|_| Error::invalid("nanbeige scratch lock"))?;
        if let Some(idle) = guard.idle.as_ref() {
            if idle.cap >= need {
                Ok((0, 0))
            } else {
                let delta = target_bytes
                    .saturating_sub(CudaScratch::required_bytes(&self.config, idle.cap));
                Ok((delta, delta))
            }
        } else if let Some(promise) = guard.promise.as_ref() {
            Ok((target_bytes.saturating_sub(promise.bytes()), target_bytes))
        } else {
            Ok((target_bytes, target_bytes))
        }
    }

    /// Selects the largest prefill tile in `1..=want` whose scratch, lazy
    /// packing, and caller `extra_bytes` fit within remaining device budget and
    /// live driver headroom before mutating workspace state.
    pub(super) fn plan_feasible_tile(&self, want: usize, extra_bytes: usize) -> Result<TilePlan> {
        #[cfg(test)]
        if let Some(outcome) = take_plan_override_for_test() {
            return outcome;
        }
        let want = want.max(1);
        let avail_budget = self.device.remaining_budget();
        let avail_live = self
            .device
            .memory()?
            .free
            .saturating_sub(crate::runtime::placement::window::DRIVER_HEADROOM);
        let matrices = self.layer_projection_matrices();
        let fits = |tile: usize| -> Result<bool> {
            let (s_bud, s_live) = self.scratch_tile_cost(tile)?;
            let p_add = self.device.packing_peak_bytes(&matrices, tile)?;
            let bud_need = s_bud.saturating_add(p_add).saturating_add(extra_bytes);
            let live_need = s_live.saturating_add(p_add).saturating_add(extra_bytes);
            Ok(avail_budget.is_none_or(|b| bud_need <= b) && live_need <= avail_live)
        };
        if fits(want)? {
            return Ok(TilePlan::Fit(want));
        }
        let idle_cap = self
            .shared_scratch
            .lock()
            .map_err(|_| Error::invalid("nanbeige scratch lock"))?
            .idle
            .as_ref()
            .map(|s| s.cap);
        let (decode_cap, live_pack_cap) = self.device.packing_capacities()?;
        let mut candidates = Vec::with_capacity(24);
        if let Some(cap) = idle_cap {
            candidates.push(cap);
        }
        candidates.extend([1024, 512, 256, 128, 64, 32, 16, 8, 7, 1]);
        for cols in [
            self.config.width,
            self.config.heads.query_width(),
            self.config.hidden,
        ] {
            for cap in [decode_cap, live_pack_cap] {
                if let Some(q) = cap.checked_div(cols) {
                    let aligned = q & !7;
                    if aligned > 0 {
                        candidates.push(aligned);
                    }
                }
            }
        }
        candidates.retain(|&t| t >= 1 && t < want);
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        candidates.dedup();
        for tile in candidates {
            if fits(tile)? {
                return Ok(TilePlan::Fit(tile));
            }
        }
        let (s_bud, s_live) = self.scratch_tile_cost(1)?;
        let p_add = self.device.packing_peak_bytes(&matrices, 1)?;
        Ok(TilePlan::NoFit {
            min_budget_bytes: s_bud.saturating_add(p_add).saturating_add(extra_bytes),
            avail_budget,
            min_live_bytes: s_live.saturating_add(p_add).saturating_add(extra_bytes),
            avail_live,
        })
    }
}

#[cfg(test)]
std::thread_local! {
    static PLAN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PLAN_OVERRIDE: std::cell::RefCell<Option<Result<TilePlan>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn reset_plan_seam_for_test(next_once: Option<Result<TilePlan>>) {
    PLAN_CALLS.set(0);
    PLAN_OVERRIDE.with(|slot| *slot.borrow_mut() = next_once);
}

#[cfg(test)]
pub(super) fn plan_calls_for_test() -> usize {
    PLAN_CALLS.get()
}

#[cfg(test)]
fn take_plan_override_for_test() -> Option<Result<TilePlan>> {
    PLAN_CALLS.set(PLAN_CALLS.get() + 1);
    PLAN_OVERRIDE.with(|slot| slot.borrow_mut().take())
}
