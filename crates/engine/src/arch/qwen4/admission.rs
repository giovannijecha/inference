//! Unified Qwen4 VRAM/host tier selection, placement admission, and live
//! reserve guards on CUDA.

use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    config::{Config, LayerKind},
    footprint::{
        offload_slabs_vram_bytes, packing_upper_bound_bytes, planned_tile_capacity,
        session_kv_vram_bytes, session_workspace_bytes,
    },
};
use crate::{
    Error, LoadOptions, Result,
    cuda::{Cuda, kv, moe::cache::LayerExpertSpec},
    runtime::{
        kv::{KvPrecision, SparseKvTier},
        placement::{
            planner::{
                DEFAULT_HOST_RESERVE_BYTES, HardwareBudget, ModelMemoryProfile, MoeLayerFootprint,
                PlacementPlan, SAFE_HOST_CACHE_RESERVE_BYTES, plan_placement_split,
            },
            window,
        },
    },
};

/// `StreamSlabs` activation threshold matching `cuda::moe::stream::STREAM_PREFILL_MIN_TOKENS`.
const STREAM_PREFILL_MIN_TOKENS: usize = 8;

/// CUDA-only cache namespace, speculation policy, and live-reserve metadata bundled onto `Network<D>`.
pub(super) struct CudaMeta {
    pub(super) execution_key: [u8; 32],
    pub(super) admission: CudaAdmission,
    pub(super) speculation: crate::SpeculationMode,
}

impl CudaMeta {
    pub(super) fn empty() -> Self {
        Self {
            execution_key: [0; 32],
            admission: CudaAdmission::unplanned(),
            speculation: crate::SpeculationMode::default(),
        }
    }
}

/// Immutable admission metadata stored on `Network<Cuda>` for live session and
/// late-materialization reserve verification.
pub(super) struct CudaAdmission {
    pub(super) options: LoadOptions,
    pub(super) pre_moe_free: usize,
    pub(super) offload_slabs_bytes: usize,
    slabs_materialized: AtomicBool,
}

impl CudaAdmission {
    pub(super) fn new(
        options: LoadOptions,
        pre_moe_free: usize,
        offload_slabs_bytes: usize,
    ) -> Self {
        Self {
            options,
            pre_moe_free,
            offload_slabs_bytes,
            slabs_materialized: AtomicBool::new(offload_slabs_bytes == 0),
        }
    }

    pub(super) fn unplanned() -> Self {
        Self::new(LoadOptions::default(), 0, 0)
    }

    pub(super) fn unmaterialized_slabs_bytes(&self) -> usize {
        if self.slabs_materialized.load(Ordering::Acquire) {
            0
        } else {
            self.offload_slabs_bytes
        }
    }

    pub(super) fn mark_slabs_materialized(&self) {
        self.slabs_materialized.store(true, Ordering::Release);
    }

    /// Validates live free VRAM and explicit caps right after model weights and
    /// MoE pools are allocated, before publishing `Network<Cuda>`.
    pub(super) fn verify_post_load(&self, cuda: &Cuda, mandatory_late_bytes: usize) -> Result<()> {
        kv::verify_live_reserve(
            cuda,
            &self.options,
            self.pre_moe_free,
            window::DRIVER_HEADROOM,
            mandatory_late_bytes,
        )
    }

    /// Pre-flight guard before allocating a `Workspace<Cuda>` so an infeasible
    /// session fails before creating an allocation-time peak.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_workspace_pre(
        &self,
        cuda: &Cuda,
        cfg: &Config,
        context: usize,
        tile: usize,
        kv_precision: KvPrecision,
        kv_tier: SparseKvTier,
        has_mtp: bool,
    ) -> Result<()> {
        let is_balanced = cuda.is_balanced();
        let ws_bytes = session_workspace_bytes(cfg, tile, has_mtp, is_balanced);
        let kv_bytes =
            session_kv_vram_bytes(cfg, context, kv_precision, kv_tier, has_mtp, is_balanced);
        let slabs = self.unmaterialized_slabs_bytes();
        let total_need = ws_bytes.saturating_add(kv_bytes).saturating_add(slabs);
        let mem = cuda.memory()?;
        if let Some(rem) = cuda.remaining_budget()
            && total_need > rem
        {
            return Err(Error::unsupported(format!(
                "Qwen4 workspace requires {} MiB VRAM, exceeding {} MiB remaining budget",
                total_need >> 20,
                rem >> 20
            )));
        }
        if mem.free.saturating_sub(total_need) < window::DRIVER_HEADROOM {
            return Err(Error::unsupported(format!(
                "Qwen4 workspace requires {} MiB VRAM, leaving {} MiB free below {} MiB driver reserve",
                total_need >> 20,
                mem.free.saturating_sub(total_need) >> 20,
                window::DRIVER_HEADROOM >> 20
            )));
        }
        Ok(())
    }

    /// Post-allocation guard right after `Workspace<Cuda>` buffers are created
    /// and before publishing the workspace to the caller.
    pub(super) fn verify_workspace_post(
        &self,
        cuda: &Cuda,
        cfg: &Config,
        tile: usize,
    ) -> Result<()> {
        let remaining_late = self
            .unmaterialized_slabs_bytes()
            .saturating_add(packing_upper_bound_bytes(cfg, tile, cuda.is_balanced()));
        kv::verify_live_reserve(
            cuda,
            &self.options,
            self.pre_moe_free,
            window::DRIVER_HEADROOM,
            remaining_late,
        )
    }

    /// Guards the first lazy `StreamSlabs` allocation on `count >= 8` prefill.
    pub(super) fn verify_stream_slabs_pre(&self, cuda: &Cuda, count: usize) -> Result<()> {
        if count < STREAM_PREFILL_MIN_TOKENS {
            return Ok(());
        }
        let need = self.unmaterialized_slabs_bytes();
        if need == 0 {
            return Ok(());
        }
        let mem = cuda.memory()?;
        if let Some(rem) = cuda.remaining_budget()
            && need > rem
        {
            return Err(Error::unsupported(format!(
                "Qwen4 MoE streaming slabs require {} MiB VRAM, exceeding {} MiB remaining budget",
                need >> 20,
                rem >> 20
            )));
        }
        if mem.free.saturating_sub(need) < window::DRIVER_HEADROOM {
            return Err(Error::unsupported(format!(
                "Qwen4 MoE streaming slabs require {} MiB VRAM, leaving {} MiB free below {} MiB driver reserve",
                need >> 20,
                mem.free.saturating_sub(need) >> 20,
                window::DRIVER_HEADROOM >> 20
            )));
        }
        Ok(())
    }
}

/// Complete deterministic placement decision produced before MoE pool allocation.
#[derive(Clone, Debug)]
pub(super) struct Qwen4AdmissionPlan {
    pub(super) kv_tier: SparseKvTier,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) usable_vram: usize,
    pub(super) workspace_bytes: usize,
    pub(super) planned_kv_vram_bytes: usize,
    pub(super) main_kv_bytes: usize,
    pub(super) idx_k_bytes: usize,
    pub(super) offload_slabs_bytes: usize,
    pub(super) plan: PlacementPlan,
}

/// Pure, unified Qwen4 VRAM/host tier selection and placement admission.
/// Deducts `window::DRIVER_HEADROOM + LATE_ALLOCATIONS` once from live `vram_free`,
/// never double-deducts it from explicit logical caps, and keeps tier selection
/// consistent with final MoE placement.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_qwen4_admission(
    config: &Config,
    specs: &[LayerExpertSpec],
    is_balanced: bool,
    preferred_kv: KvPrecision,
    mtp_enabled: bool,
    options: &LoadOptions,
    vram_free: usize,
    vram_allocated: usize,
    avail_host: usize,
) -> Result<Qwen4AdmissionPlan> {
    let full_attn_layers = config
        .layers
        .iter()
        .filter(|k| matches!(k, LayerKind::FullSparseGqa { .. }))
        .count()
        + usize::from(mtp_enabled);
    let default_ctx = if is_balanced { 131_072 } else { 65_536 };
    let plan_ctx = options
        .context
        .unwrap_or(default_ctx)
        .clamp(256, config.context_limit);
    let tile = planned_tile_capacity(plan_ctx, is_balanced, mtp_enabled);

    let kv_w = config.heads.kv_width();
    let idx_elem_bytes = if is_balanced { 2 } else { 4 };
    let idx_k_bytes = full_attn_layers
        .saturating_mul((plan_ctx / config.indexer.compress_ratio).max(1))
        .saturating_mul(config.indexer.head_dim)
        .saturating_mul(idx_elem_bytes);
    let main_kv_bytes = full_attn_layers
        .saturating_mul(plan_ctx)
        .saturating_mul(preferred_kv.bytes_per_token(kv_w));
    let kv_vram_f16 = session_kv_vram_bytes(
        config,
        plan_ctx,
        KvPrecision::F16,
        SparseKvTier::Vram,
        mtp_enabled,
        is_balanced,
    );
    let kv_vram_q8 = session_kv_vram_bytes(
        config,
        plan_ctx,
        KvPrecision::Q8_0,
        SparseKvTier::Vram,
        mtp_enabled,
        is_balanced,
    );
    let kv_vram_q4 = session_kv_vram_bytes(
        config,
        plan_ctx,
        KvPrecision::Q4_0,
        SparseKvTier::Vram,
        mtp_enabled,
        is_balanced,
    );
    let kv_vram_pref = session_kv_vram_bytes(
        config,
        plan_ctx,
        preferred_kv,
        SparseKvTier::Vram,
        mtp_enabled,
        is_balanced,
    );

    let moe_layers: Vec<MoeLayerFootprint> = specs
        .iter()
        .map(|s| MoeLayerFootprint {
            num_experts: s.num_experts,
            active_experts: config.expert_used_count,
            expert_bytes: s.slot_bytes(),
            execution_weight: 1,
        })
        .collect();
    let total_moe_bytes: usize = moe_layers
        .iter()
        .fold(0_usize, |acc, l| acc.saturating_add(l.total_bytes()));
    let min_active_moe: usize = moe_layers
        .iter()
        .fold(0_usize, |acc, l| acc.saturating_add(l.min_active_bytes()));
    let max_slot_bytes = specs.iter().map(|s| s.slot_bytes()).max().unwrap_or(0);

    let remaining_cap = options.remaining_device_budget(vram_allocated);
    let usable_vram = window::available(vram_free, remaining_cap);

    let base_ws = session_workspace_bytes(config, tile, mtp_enabled, is_balanced);
    let resident_fits = total_moe_bytes
        .saturating_add(base_ws)
        .saturating_add(kv_vram_pref)
        <= usable_vram;
    let offload_slabs_bytes = if resident_fits {
        0
    } else {
        offload_slabs_vram_bytes(max_slot_bytes, tile, config.expert_used_count)
    };
    let workspace_bytes = base_ws.saturating_add(offload_slabs_bytes);

    let vram_kv_only = session_kv_vram_bytes(
        config,
        plan_ctx,
        preferred_kv,
        SparseKvTier::PinnedHost,
        mtp_enabled,
        is_balanced,
    );

    let kv_tier = if main_kv_bytes <= (1024 << 20)
        && kv_vram_pref <= usable_vram / 2
        && workspace_bytes
            .saturating_add(kv_vram_pref)
            .saturating_add(min_active_moe)
            <= usable_vram
    {
        SparseKvTier::Vram
    } else {
        let est_gpu_cache =
            usable_vram.saturating_sub(workspace_bytes.saturating_add(vram_kv_only));
        let disjoint_moe_host = total_moe_bytes.saturating_sub(est_gpu_cache);
        let safe_host_total = avail_host.saturating_sub(SAFE_HOST_CACHE_RESERVE_BYTES);
        let host_cap = options
            .host_cache_bytes
            .map_or(safe_host_total, |explicit| explicit.min(safe_host_total));
        if disjoint_moe_host.saturating_add(main_kv_bytes) <= host_cap {
            SparseKvTier::PinnedHost
        } else {
            SparseKvTier::SsdBacked
        }
    };

    let planned_kv_vram_bytes = if kv_tier == SparseKvTier::Vram {
        kv_vram_pref
    } else {
        vram_kv_only
    };
    let profile = ModelMemoryProfile {
        non_moe_bytes: 0,
        moe_layers,
        workspace_bytes,
        kv_bytes_f16: if kv_tier == SparseKvTier::Vram {
            if preferred_kv == KvPrecision::F32 {
                kv_vram_pref.div_ceil(2)
            } else {
                kv_vram_f16
            }
        } else {
            vram_kv_only
        },
        kv_bytes_q8: if kv_tier == SparseKvTier::Vram {
            kv_vram_q8
        } else {
            vram_kv_only
        },
        kv_bytes_q4: if kv_tier == SparseKvTier::Vram {
            kv_vram_q4
        } else {
            vram_kv_only
        },
    };
    let host_for_moe = if kv_tier == SparseKvTier::PinnedHost {
        avail_host.saturating_sub(main_kv_bytes)
    } else {
        avail_host
    };
    let (host_avail, host_reserve) = match options.host_cache_bytes {
        Some(explicit) => (
            explicit.min(host_for_moe.saturating_sub(DEFAULT_HOST_RESERVE_BYTES)),
            0,
        ),
        None => (host_for_moe, SAFE_HOST_CACHE_RESERVE_BYTES),
    };
    let plan = plan_placement_split(
        &profile,
        HardwareBudget {
            free_vram_bytes: usable_vram,
            avail_host_ram_bytes: host_avail,
            vram_reserve_bytes: 0,
            host_reserve_bytes: host_reserve,
        },
        preferred_kv,
        false,
        false,
        mtp_enabled,
    )?;

    Ok(Qwen4AdmissionPlan {
        kv_tier,
        usable_vram,
        workspace_bytes,
        planned_kv_vram_bytes,
        main_kv_bytes,
        idx_k_bytes,
        offload_slabs_bytes: if matches!(plan, PlacementPlan::Resident { .. }) {
            0
        } else {
            offload_slabs_bytes
        },
        plan,
    })
}
