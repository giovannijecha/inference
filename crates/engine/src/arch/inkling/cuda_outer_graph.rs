//! Session-owned CUDA Graph capture and replay for Inkling's outer-layer
//! dense prefix (attention + short-conv + paged KV + FFN pre-MoE up to and
//! including `router_logits`) during single-token decode (`count == 1`).

use super::{
    cuda_graph::{CoreGraphStats, OUTER_GRAPH_CAPTURE_MARGIN, capture_and_launch},
    cuda_pool::SharedInklingPool,
    weights::{Layer, Network},
    workspace::{CudaConvState, CudaScratch, CudaWorkspace},
};
use crate::{
    Result,
    cuda::{Cuda, attention::paged::choose_paged_decode_splits},
    execution::looped::LogicalStep,
    ops::Ops,
};

#[cfg(test)]
std::thread_local! {
    static FORCE_OUTER_EAGER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static INJECT_OUTER_CAPTURE_ERR: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_force_outer_eager(val: bool) {
    FORCE_OUTER_EAGER.set(val);
}

#[cfg(test)]
pub(super) fn set_inject_outer_capture_err(phys: Option<usize>) {
    INJECT_OUTER_CAPTURE_ERR.set(phys);
}

/// Complete key of dynamic kernel parameters and monotonic allocation lifetimes
/// baked into one outer layer's captured dense-prefix CUDA Graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OuterPrefixGraphKey {
    pub(crate) scratch_alloc_id: u64,
    pub(crate) phys: usize,
    pub(crate) splits: usize,
    pub(crate) entry_n_bank: usize,
    pub(crate) entry_has_partial: bool,
    pub(crate) entry_n_prev: usize,
    pub(crate) tile: usize,
    pub(crate) max_blocks: usize,
    pub(crate) bank_main_ptr: u64,
    pub(crate) bt_ptr: u64,
    pub(crate) partials_ptr: u64,
    pub(crate) pool_addr: usize,
    pub(crate) conv_k_ptr: u64,
    pub(crate) conv_attn_post_ptr: u64,
}

/// Session-private captured CUDA Graph covering one outer layer's dense prefix.
pub(crate) struct OuterPrefixGraph {
    pub(crate) key: OuterPrefixGraphKey,
    pub(crate) schedule: <Cuda as Ops>::Schedule,
    pub(crate) exit_state: (usize, bool, usize),
}

/// Session-owned collection of per-physical-layer outer dense-prefix graphs and stats.
pub(crate) struct OuterGraphState {
    pub(crate) graphs: Vec<Option<OuterPrefixGraph>>,
    pub(crate) stats: Vec<CoreGraphStats>,
}

impl OuterGraphState {
    pub(crate) fn new(num_physical_layers: usize) -> Self {
        let mut graphs = Vec::with_capacity(num_physical_layers);
        graphs.resize_with(num_physical_layers, || None);
        Self {
            graphs,
            stats: vec![CoreGraphStats::default(); num_physical_layers],
        }
    }

    /// Destroys every captured outer executable while keeping lifetime counters intact.
    pub(crate) fn clear_graphs(&mut self) {
        for slot in &mut self.graphs {
            *slot = None;
        }
    }

    #[cfg(test)]
    pub(crate) fn any_active(&self) -> bool {
        self.graphs.iter().any(Option::is_some)
    }

    #[cfg(test)]
    pub(crate) fn total_stats(&self) -> CoreGraphStats {
        let mut out = CoreGraphStats::default();
        for st in &self.stats {
            out.captures += st.captures;
            out.recaptures += st.recaptures;
            out.replays += st.replays;
            out.fallbacks += st.fallbacks;
        }
        out
    }
}

impl Network<Cuda> {
    /// Checks whether single-token decode may safely capture/replay outer dense prefixes.
    /// Layer boundaries are derived dynamically from `cfg.loop_spec` in the caller.
    pub(super) fn is_outer_graph_eligible(&self, work: &CudaWorkspace, s: &CudaScratch) -> bool {
        #[cfg(test)]
        if FORCE_OUTER_EAGER.get() {
            return false;
        }
        let cfg = &self.config;
        !cfg!(feature = "cuda-timing")
            && work.conv.len() >= cfg.logical_layers()
            && work.outer_graphs.graphs.len() >= self.layers.len()
            && s.max_g_blocks >= work.global_blocks.len().max(1)
            && s.win_blocks >= work.window_blocks.len().max(1)
            && (!self.device.is_balanced()
                || cfg
                    .outer_decode_packing_elems()
                    .is_some_and(|n| self.device.decode_packing_fits(n)))
    }

    /// Captures or replays one outer layer's dense prefix up to and including `router_logits`.
    /// Returns `Ok(false)` (without mutating state) if bounded graph admission or VRAM
    /// headroom requires safe eager fallback.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_outer_prefix_graphed(
        &self,
        sched: LogicalStep,
        layer: &Layer<Cuda>,
        start_pos: usize,
        pool_addr: usize,
        conv_all: &mut [CudaConvState],
        kv_map: &[(bool, usize)],
        s: &mut CudaScratch,
        pool: &mut SharedInklingPool,
        outer_state: &mut OuterGraphState,
        has_graph_slot: &mut bool,
        n_bank: &mut usize,
        has_partial: &mut bool,
        n_prev: &mut usize,
    ) -> Result<bool> {
        let cfg = &self.config;
        let dev = &self.device;
        let logical = sched.logical_layer;
        let phys = sched.physical_layer;
        let (is_g, _) = kv_map[logical];
        let eff_len = if is_g {
            start_pos + 1
        } else {
            (start_pos + 1).min(cfg.window)
        };
        let splits = choose_paged_decode_splits(eff_len, 1);
        let (bt_ptr, max_blocks) = if is_g {
            (s.g_bt_dev.pointer(), s.max_g_blocks)
        } else {
            (s.w_bt_dev.pointer(), s.win_blocks)
        };
        let key = OuterPrefixGraphKey {
            scratch_alloc_id: s.alloc_id,
            phys,
            splits,
            entry_n_bank: *n_bank,
            entry_has_partial: *has_partial,
            entry_n_prev: *n_prev,
            tile: s.tile,
            max_blocks,
            bank_main_ptr: s.bank_main.pointer(),
            bt_ptr,
            partials_ptr: s.partials.pointer(),
            pool_addr,
            conv_k_ptr: conv_all[logical].k_conv.pointer(),
            conv_attn_post_ptr: conv_all[logical].attn_post.pointer(),
        };

        if let Some(og) = outer_state.graphs[phys].as_ref()
            && og.key == key
            && Cuda::schedule_ready(&og.schedule)
        {
            if let Err(err) = dev.launch_schedule(&og.schedule) {
                outer_state.graphs[phys] = None;
                return Err(err);
            }
            (*n_bank, *has_partial, *n_prev) = og.exit_state;
            outer_state.stats[phys].replays += 1;
            return Ok(true);
        }

        let is_recapture = outer_state.graphs[phys].is_some();
        if !self.try_budget_graph_capture(has_graph_slot, OUTER_GRAPH_CAPTURE_MARGIN, is_recapture)
        {
            outer_state.graphs[phys] = None;
            outer_state.stats[phys].fallbacks += 1;
            return Ok(false);
        }

        let mut schedule = outer_state.graphs[phys].take().and_then(|og| og.schedule);
        let mut cap_n_bank = *n_bank;
        let mut cap_has_partial = *has_partial;
        let mut cap_n_prev = *n_prev;

        let res = capture_and_launch(
            dev,
            &mut schedule,
            &mut outer_state.stats[phys],
            is_recapture,
            || {
                #[cfg(test)]
                if INJECT_OUTER_CAPTURE_ERR.get() == Some(phys) {
                    return Err(crate::Error::device(
                        "injected outer prefix graph capture failure",
                    ));
                }
                self.run_layer_dense_prefix(
                    sched,
                    layer,
                    start_pos,
                    1,
                    conv_all,
                    kv_map,
                    s,
                    pool,
                    &mut cap_n_bank,
                    &mut cap_has_partial,
                    &mut cap_n_prev,
                )
            },
        );
        if let Err(err) = res {
            outer_state.graphs[phys] = None;
            return Err(err);
        }

        let exit_state = (cap_n_bank, cap_has_partial, cap_n_prev);
        (*n_bank, *has_partial, *n_prev) = exit_state;
        outer_state.graphs[phys] = Some(OuterPrefixGraph {
            key,
            schedule,
            exit_state,
        });
        Ok(true)
    }
}
