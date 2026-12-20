//! Session-owned CUDA Graph capture, bounded resource budget, and replay for
//! Inkling's fully GPU-resident looped core during single-token decode (`count == 1`).

use super::{
    cuda_pool::SharedInklingPool,
    weights::Network,
    workspace::{CudaConvState, CudaScratch, CudaWorkspace},
};
use crate::{
    Error, LoadOptions, Result,
    cuda::{Cuda, attention::paged::choose_paged_decode_splits, moe::cache::DisjointExpertCache},
    ops::Ops,
};

pub(super) const DRIVER_HEADROOM_BYTES: usize = 1024 << 20;
pub(super) const CORE_GRAPH_CAPTURE_MARGIN: usize = 8 << 20;
pub(super) const OUTER_GRAPH_CAPTURE_MARGIN: usize = 4 << 20;
pub(super) const BATCH_AUX_HEADROOM_BYTES: usize = 32 << 20;
pub(super) const DEFAULT_MAX_GRAPH_SESSIONS: usize = 2;

#[cfg(test)]
std::thread_local! {
    static FORCE_EAGER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static INJECT_CAPTURE_ERR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn set_force_eager(val: bool) {
    FORCE_EAGER.set(val);
}

#[cfg(test)]
pub(super) fn set_inject_capture_err(val: bool) {
    INJECT_CAPTURE_ERR.set(val);
}

/// Model-scoped bounded budget capping simultaneous single-token graph owners
/// and enforcing live VRAM driver headroom before any new graph capture.
pub(crate) struct GraphBudget {
    max_sessions: usize,
    active_sessions: usize,
    extra_margin_bytes: usize,
}

impl Default for GraphBudget {
    fn default() -> Self {
        Self {
            max_sessions: DEFAULT_MAX_GRAPH_SESSIONS,
            active_sessions: 0,
            extra_margin_bytes: 0,
        }
    }
}

impl GraphBudget {
    pub(super) fn try_acquire_slot(&mut self, already_holds: &mut bool) -> bool {
        if *already_holds {
            return true;
        }
        if self.active_sessions < self.max_sessions {
            self.active_sessions += 1;
            *already_holds = true;
            true
        } else {
            false
        }
    }

    pub(crate) fn release_slot(&mut self, already_holds: &mut bool) {
        if *already_holds {
            self.active_sessions = self.active_sessions.saturating_sub(1);
            *already_holds = false;
        }
    }

    pub(super) fn can_capture(
        &self,
        dev: &Cuda,
        options: &LoadOptions,
        margin_bytes: usize,
        is_recapture: bool,
    ) -> bool {
        let Ok(mem) = dev.memory() else {
            return false;
        };
        let extra = if is_recapture { 0 } else { margin_bytes };
        let floor = DRIVER_HEADROOM_BYTES
            .saturating_add(extra)
            .saturating_add(self.extra_margin_bytes);
        if mem.free < floor {
            return false;
        }
        options
            .remaining_device_budget(mem.allocated)
            .is_none_or(|rem| rem >= extra.saturating_add(self.extra_margin_bytes))
    }

    #[cfg(test)]
    pub(crate) fn active_sessions(&self) -> usize {
        self.active_sessions
    }

    #[cfg(test)]
    pub(crate) fn configure_for_test(&mut self, max_sessions: usize, extra_margin_bytes: usize) {
        self.max_sessions = max_sessions;
        self.extra_margin_bytes = extra_margin_bytes;
    }
}

/// Complete key of dynamic kernel parameters and monotonic allocation lifetimes
/// baked into a captured resident core graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CoreGraphKey {
    pub(crate) scratch_alloc_id: u64,
    pub(crate) moe_route_alloc_id: u64,
    pub(crate) moe_scale_alloc_id: u64,
    pub(crate) g_splits: usize,
    pub(crate) w_splits: usize,
    pub(crate) entry_n_bank: usize,
    pub(crate) entry_has_partial: bool,
    pub(crate) entry_n_prev: usize,
    pub(crate) tile: usize,
    pub(crate) max_g_blocks: usize,
    pub(crate) win_blocks: usize,
    pub(crate) bank_main_ptr: u64,
    pub(crate) partials_ptr: u64,
    pub(crate) g_bt_ptr: u64,
    pub(crate) w_bt_ptr: u64,
    pub(crate) pool_addr: usize,
    pub(crate) conv_base_ptr: u64,
    pub(crate) moe_cap_routes: usize,
}

/// Lifecycle counters for verifying real capture, replay, recapture, and fallback.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct CoreGraphStats {
    pub(crate) captures: u64,
    pub(crate) recaptures: u64,
    pub(crate) replays: u64,
    pub(crate) fallbacks: u64,
}

/// Session-private captured CUDA Graph covering all looped passes of the resident core.
pub(crate) struct CoreGraph {
    pub(crate) key: CoreGraphKey,
    pub(crate) schedule: <Cuda as Ops>::Schedule,
    pub(crate) exit_state: (usize, bool, usize),
}

/// Shared capture + first-launch helper used by both core and outer graph paths.
/// Guarantees clean schedule disposal on error and never double-executes work.
pub(super) fn capture_and_launch(
    dev: &Cuda,
    schedule: &mut <Cuda as Ops>::Schedule,
    stats: &mut CoreGraphStats,
    is_recapture: bool,
    capture_body: impl FnOnce() -> Result<()>,
) -> Result<()> {
    dev.capture_schedule(schedule, capture_body)?;
    dev.launch_schedule(schedule)?;
    stats.captures += 1;
    if is_recapture {
        stats.recaptures += 1;
    }
    Ok(())
}

impl Network<Cuda> {
    #[cfg(test)]
    pub(super) fn set_graph_budget_for_test(&self, max_sessions: usize, extra_margin_bytes: usize) {
        self.graph_budget
            .lock()
            .unwrap()
            .configure_for_test(max_sessions, extra_margin_bytes);
    }

    pub(super) fn try_budget_graph_capture(
        &self,
        has_slot: &mut bool,
        margin_bytes: usize,
        is_recapture: bool,
    ) -> bool {
        let Ok(mut budget) = self.graph_budget.lock() else {
            return false;
        };
        if !budget.can_capture(&self.device, &self.options, margin_bytes, is_recapture) {
            return false;
        }
        budget.try_acquire_slot(has_slot)
    }

    /// Derives core-graph eligibility dynamically from `cfg.loop_spec` and verified
    /// identity-mapped full GPU residency across every physical layer in `[start, end)`.
    pub(super) fn is_core_graph_eligible(
        &self,
        moe_cache: &DisjointExpertCache,
        work: &CudaWorkspace,
        s: &CudaScratch,
    ) -> bool {
        #[cfg(test)]
        if FORCE_EAGER.get() {
            return false;
        }
        let cfg = &self.config;
        let loop_start = cfg.loop_spec.start();
        let loop_end = cfg.loop_spec.end();
        if cfg!(feature = "cuda-timing")
            || loop_start >= loop_end
            || cfg.loop_spec.count() == 0
            || cfg.top_k == 0
            || cfg.top_k > 64
            || work.conv.len() < cfg.logical_layers()
            || s.max_g_blocks < work.global_blocks.len().max(1)
            || s.win_blocks < work.window_blocks.len().max(1)
            || (self.device.is_balanced()
                && !cfg
                    .core_decode_packing_elems()
                    .is_some_and(|n| self.device.decode_packing_fits(n)))
        {
            return false;
        }
        (loop_start..loop_end).all(|phys| {
            moe_cache.is_layer_resident_identity(phys)
                && (self.layers[phys].gu_scales_host.is_none()
                    || self.layers[phys].gu_scales_dev.is_some())
        })
    }

    /// Captures or replays the resident core graph. Returns `Ok(false)` (without mutating
    /// state) when bounded graph admission or VRAM headroom requires safe eager fallback.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_core_graphed(
        &self,
        start_pos: usize,
        pool_addr: usize,
        conv: &mut [CudaConvState],
        kv_map: &[(bool, usize)],
        s: &mut CudaScratch,
        moe_cache: &mut DisjointExpertCache,
        pool: &mut SharedInklingPool,
        core_graph: &mut Option<CoreGraph>,
        has_graph_slot: &mut bool,
        stats: &mut CoreGraphStats,
        n_bank: &mut usize,
        has_partial: &mut bool,
        n_prev: &mut usize,
    ) -> Result<bool> {
        let cfg = &self.config;
        let dev = &self.device;
        let loop_start = cfg.loop_spec.start();
        let loop_end = cfg.loop_spec.end();
        let core_steps = cfg.loop_spec.count() * (loop_end - loop_start);
        let any_gu_scales = (loop_start..loop_end).any(|p| self.layers[p].gu_scales_dev.is_some());

        moe_cache.prepare_resident_situ_scratch(dev, cfg.top_k, any_gu_scales)?;
        let Some((route_alloc_id, scale_alloc_id, cap_routes)) =
            moe_cache.resident_situ_scratch_key(any_gu_scales)
        else {
            return Err(Error::invalid("resident MoE scratch unavailable for graph"));
        };

        let g_splits = choose_paged_decode_splits(start_pos + 1, 1);
        let w_splits = choose_paged_decode_splits((start_pos + 1).min(cfg.window), 1);
        let key = CoreGraphKey {
            scratch_alloc_id: s.alloc_id,
            moe_route_alloc_id: route_alloc_id,
            moe_scale_alloc_id: scale_alloc_id,
            g_splits,
            w_splits,
            entry_n_bank: *n_bank,
            entry_has_partial: *has_partial,
            entry_n_prev: *n_prev,
            tile: s.tile,
            max_g_blocks: s.max_g_blocks,
            win_blocks: s.win_blocks,
            bank_main_ptr: s.bank_main.pointer(),
            partials_ptr: s.partials.pointer(),
            g_bt_ptr: s.g_bt_dev.pointer(),
            w_bt_ptr: s.w_bt_dev.pointer(),
            pool_addr,
            conv_base_ptr: conv[loop_start].k_conv.pointer(),
            moe_cap_routes: cap_routes,
        };

        if let Some(cg) = core_graph.as_ref()
            && cg.key == key
            && Cuda::schedule_ready(&cg.schedule)
        {
            if let Err(err) = dev.launch_schedule(&cg.schedule) {
                *core_graph = None;
                return Err(err);
            }
            (*n_bank, *has_partial, *n_prev) = cg.exit_state;
            moe_cache.record_resident_replay_hits((core_steps * cfg.top_k) as u64);
            stats.replays += 1;
            return Ok(true);
        }

        let is_recapture = core_graph.is_some();
        if !self.try_budget_graph_capture(has_graph_slot, CORE_GRAPH_CAPTURE_MARGIN, is_recapture) {
            *core_graph = None;
            stats.fallbacks += 1;
            return Ok(false);
        }

        let mut schedule = core_graph.take().and_then(|cg| cg.schedule);
        let (hits_before, gpu_ns_before) = moe_cache.resident_stats_snapshot();
        let mut cap_n_bank = *n_bank;
        let mut cap_has_partial = *has_partial;
        let mut cap_n_prev = *n_prev;

        let res = capture_and_launch(dev, &mut schedule, stats, is_recapture, || {
            for (sched, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers) {
                if sched.loop_pass.is_none() {
                    continue;
                }
                #[cfg(test)]
                if INJECT_CAPTURE_ERR.get() && sched.physical_layer == loop_start {
                    return Err(Error::device("injected core graph capture failure"));
                }
                self.run_one_cuda_layer(
                    sched,
                    layer,
                    start_pos,
                    1,
                    true,
                    conv,
                    kv_map,
                    s,
                    moe_cache,
                    pool,
                    &mut cap_n_bank,
                    &mut cap_has_partial,
                    &mut cap_n_prev,
                )?;
            }
            Ok(())
        });
        if let Err(err) = res {
            moe_cache.restore_resident_stats(hits_before, gpu_ns_before);
            *core_graph = None;
            return Err(err);
        }

        let exit_state = (cap_n_bank, cap_has_partial, cap_n_prev);
        (*n_bank, *has_partial, *n_prev) = exit_state;
        *core_graph = Some(CoreGraph {
            key,
            schedule,
            exit_state,
        });
        Ok(true)
    }
}

#[cfg(test)]
#[path = "graph_eligibility_tests.rs"]
mod eligibility_tests;
