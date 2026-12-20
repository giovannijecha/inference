//! Exact VRAM byte-footprint formulas for Qwen4 (`qwen4exp`) workspaces,
//! recurrent states, MTP rollback buffers, sparse KV, and offloaded MoE slabs.

use super::config::{Config, LayerKind};
use crate::{
    ops::Heads,
    runtime::{
        kv::{BLOCK_TOKENS, KvPrecision, SparseKvTier},
        workspace::stable_tile_capacity,
    },
};

/// Fixed VRAM staging blocks matching `cuda::attention::tiered_sparse::TIERED_STAGING_BLOCKS`.
const TIERED_STAGING_BLOCKS: usize = 8192;
/// Metadata overhead inside `TieredStaging` (`block_table`, `orig_ids`, write buffers).
const TIERED_STAGING_META_BYTES: usize = 1 << 20;
/// `StreamSlabs` constants matching `cuda::moe::stream_slab`.
const MAX_STREAM_BATCH_EXPERTS: usize = 32;
const TARGET_SLAB_BYTES: usize = 48 << 20;
/// `Logits` fixed sampling/reduction scratch matching `cuda::sampling::SAMPLE_BUF_BYTES` + partials.
const LOGITS_AUX_BYTES: usize = 32_768;

/// Exact tile capacity matching `Network::workspace` on CUDA.
pub(super) fn planned_tile_capacity(context: usize, is_balanced: bool, mtp_enabled: bool) -> usize {
    let base_cap = if is_balanced { 512 } else { 128 };
    let base_tile = base_cap.min(context);
    stable_tile_capacity(
        context,
        base_tile,
        true,
        256,
        super::PREFILL_TILE,
        if mtp_enabled { 3 } else { 1 },
        64,
    )
}

/// Exact bytes of one `CudaDeltaState` (`f32_state = true`).
pub(super) fn delta_state_bytes(cfg: &Config) -> usize {
    let hist = cfg
        .ssm_qkv_dim()
        .saturating_mul(cfg.ssm_conv_kernel.saturating_sub(1))
        .max(1);
    let rec = cfg
        .ssm_num_v_heads
        .saturating_mul(cfg.ssm_key_head_dim)
        .saturating_mul(cfg.ssm_value_head_dim);
    hist.saturating_add(rec).saturating_mul(4)
}

/// Exact bytes of one PLE dilated convolution state buffer.
pub(super) fn ple_conv_state_bytes(cfg: &Config) -> usize {
    let Some(ple) = &cfg.ple else {
        return 0;
    };
    let len = ple
        .conv_kernel
        .saturating_sub(1)
        .saturating_mul(ple.conv_dilation)
        .saturating_mul(cfg.stream_width())
        .max(1);
    len.saturating_mul(4)
}

/// Exact bytes of `Scratch::allocate(cfg, cap)` + `CudaSparseScratch`.
pub(super) fn scratch_vram_bytes(cfg: &Config, cap: usize) -> usize {
    let cap = cap.max(1);
    let w = cfg.width;
    let sw = cfg.stream_width();
    let routes = cap.saturating_mul(cfg.expert_used_count);
    let idx_q = cap
        .saturating_mul(cfg.indexer.num_q_heads)
        .saturating_mul(cfg.indexer.head_dim);
    let f32_elems = 0_usize
        .saturating_add(cap.saturating_mul(w).saturating_mul(6))
        .saturating_add(cap.saturating_mul(sw).saturating_mul(6))
        .saturating_add(cap.saturating_mul(cfg.hc_low_rank + cfg.hc_count))
        .saturating_add(cap.saturating_mul(cfg.hc_low_rank))
        .saturating_add(cap.saturating_mul(cfg.hc_count))
        .saturating_add(cap.saturating_mul(cfg.ssm_qkv_gate_dim()))
        .saturating_add(cap.saturating_mul(2 * cfg.ssm_num_v_heads))
        .saturating_add(cap.saturating_mul(cfg.ssm_qkv_dim()))
        .saturating_add(cap.saturating_mul(cfg.ssm_value_dim()))
        .saturating_add(cap.saturating_mul(2 * cfg.heads.query_width()))
        .saturating_add(
            cap.saturating_mul(cfg.heads.query_width())
                .saturating_mul(3),
        )
        .saturating_add(cap.saturating_mul(cfg.heads.kv_width()).saturating_mul(3))
        .saturating_add(idx_q)
        .saturating_add(cap.saturating_mul(cfg.indexer.head_dim))
        .saturating_add(cap.saturating_mul(cfg.expert_count))
        .saturating_add(routes.saturating_mul(cfg.expert_ffn).saturating_mul(2))
        .saturating_add(routes.saturating_mul(w))
        .saturating_add(cap)
        .saturating_add(cap.saturating_mul(cfg.shared_ffn).saturating_mul(2));
    let sparse_elems = idx_q
        .saturating_add(cap.saturating_mul(512))
        .saturating_add(cap.saturating_mul(cfg.indexer.top_blocks().max(1)))
        .saturating_add(cap.saturating_mul(3))
        .saturating_add(4 * 32 * 8 * 258);
    let aux_elems = (cap + 1)
        .saturating_add(cap.saturating_mul(cfg.rotary_dim))
        .saturating_add(sparse_elems);
    f32_elems.saturating_add(aux_elems).saturating_mul(4)
}

/// Exact bytes of `MtpWorkspace::allocate(cfg, cap)` excluding `attn_state` KV
/// (accounted in `full_attn_layers = main_full + 1`).
pub(super) fn mtp_workspace_vram_bytes(cfg: &Config, cap: usize) -> usize {
    let cap = cap.max(1);
    let w = cfg.width;
    let sw = cfg.stream_width();
    let delta_layers = cfg
        .layers
        .iter()
        .filter(|k| matches!(k, LayerKind::DeltaNet))
        .count();
    let full_layers = cfg.layers.len().saturating_sub(delta_layers);
    let snap_delta_bytes = delta_layers
        .saturating_mul(delta_state_bytes(cfg))
        .saturating_mul(2);
    let has_ple = cfg.ple.as_ref().is_some_and(|p| !p.layers.is_empty());
    let snap_ple_bytes = if has_ple {
        ple_conv_state_bytes(cfg).saturating_mul(2)
    } else {
        0
    };
    let idx_snap = cfg
        .indexer
        .compress_ratio
        .saturating_mul(cfg.indexer.head_dim)
        .saturating_mul(4);
    let snap_idx_bytes = full_layers
        .saturating_mul(2)
        .saturating_add(1)
        .saturating_mul(idx_snap);
    let snap_idx_k_bytes = full_layers
        .saturating_mul(3)
        .saturating_mul(cfg.indexer.head_dim.max(1))
        .saturating_mul(4);
    let max_row = cfg
        .ssm_qkv_gate_dim()
        .max(2 * cfg.heads.query_width())
        .max(sw);
    let max_b = cfg.heads.kv_width().max(2 * cfg.ssm_num_v_heads).max(sw);
    let row_out = cfg.ssm_value_dim().max(cfg.heads.query_width()).max(sw);
    let buf_elems = 0_usize
        .saturating_add(sw.saturating_mul(5))
        .saturating_add(cap.saturating_mul(sw).saturating_mul(3))
        .saturating_add(cap.saturating_mul(w).saturating_mul(2))
        .saturating_add(cap.saturating_mul(cfg.hc_count * 2 * w))
        .saturating_add(2 + cfg.rotary_dim + max_row + max_b + row_out)
        .saturating_add(3_usize.saturating_mul(cfg.vocab))
        .saturating_add(13);
    snap_delta_bytes
        .saturating_add(snap_ple_bytes)
        .saturating_add(snap_idx_bytes)
        .saturating_add(snap_idx_k_bytes)
        .saturating_add(buf_elems.saturating_mul(4))
}

/// Exact bytes of `StreamSlabs` + `RouteScratch` for offloaded MoE layers.
pub(super) fn offload_slabs_vram_bytes(max_slot_bytes: usize, tile: usize, top_k: usize) -> usize {
    if max_slot_bytes == 0 {
        return 0;
    }
    let batch_experts = (TARGET_SLAB_BYTES / max_slot_bytes).clamp(8, MAX_STREAM_BATCH_EXPERTS);
    let slabs = batch_experts
        .saturating_mul(max_slot_bytes)
        .saturating_mul(2);
    let cap = tile.saturating_mul(top_k).next_power_of_two().max(64);
    let route_scratch = cap.saturating_mul(4 + 4 + 2 * 36);
    slabs.saturating_add(route_scratch)
}

/// Conservative upper bound on lazy `Cuda::packing` for Qwen4's widest dense projection.
pub(super) fn packing_upper_bound_bytes(cfg: &Config, tile: usize, is_balanced: bool) -> usize {
    let max_cols = cfg
        .stream_width()
        .max(cfg.ssm_value_dim())
        .max(cfg.heads.query_width())
        .max(cfg.shared_ffn)
        .max(cfg.width);
    let padded_count = tile.max(1).next_multiple_of(8);
    let elems = padded_count.saturating_mul(max_cols);
    let meta = (elems / 32).saturating_mul(4);
    if is_balanced {
        elems.saturating_add(meta.saturating_mul(2))
    } else {
        elems
            .saturating_mul(9)
            .saturating_add(meta.saturating_mul(2))
    }
}

/// Exact non-KV VRAM footprint of one active `Workspace<Cuda>` (excluding `StreamSlabs`).
pub(super) fn session_workspace_bytes(
    cfg: &Config,
    tile: usize,
    mtp_enabled: bool,
    is_balanced: bool,
) -> usize {
    let delta_layers = cfg
        .layers
        .iter()
        .filter(|k| matches!(k, LayerKind::DeltaNet))
        .count();
    let delta_bytes = delta_layers.saturating_mul(delta_state_bytes(cfg));
    let ple_layers = cfg.ple.as_ref().map_or(0, |p| p.layers.len());
    let ple_bytes = ple_layers.saturating_mul(ple_conv_state_bytes(cfg));
    let logits_bytes = cfg.vocab.saturating_mul(4).saturating_add(LOGITS_AUX_BYTES);
    let mtp_bytes = if mtp_enabled {
        mtp_workspace_vram_bytes(cfg, tile)
    } else {
        0
    };
    scratch_vram_bytes(cfg, tile)
        .saturating_add(delta_bytes)
        .saturating_add(ple_bytes)
        .saturating_add(logits_bytes)
        .saturating_add(mtp_bytes)
        .saturating_add(packing_upper_bound_bytes(cfg, tile, is_balanced))
}

/// Exact VRAM bytes of `TieredStaging` when `kv_tier != Vram`.
pub(super) fn tiered_staging_vram_bytes(heads: Heads, precision: KvPrecision) -> usize {
    let tokens = TIERED_STAGING_BLOCKS.saturating_mul(BLOCK_TOKENS);
    tokens
        .saturating_mul(precision.bytes_per_token(heads.kv_width()))
        .saturating_add(TIERED_STAGING_META_BYTES)
}

/// Exact VRAM bytes of sparse attention KV + indexer for a session of `context` tokens.
pub(super) fn session_kv_vram_bytes(
    cfg: &Config,
    context: usize,
    kv_precision: KvPrecision,
    kv_tier: SparseKvTier,
    has_mtp: bool,
    is_balanced: bool,
) -> usize {
    let full_layers = cfg
        .layers
        .iter()
        .filter(|k| matches!(k, LayerKind::FullSparseGqa { .. }))
        .count()
        .saturating_add(usize::from(has_mtp));
    let blocks = context.div_ceil(BLOCK_TOKENS);
    let idx_elem = if is_balanced { 2 } else { 4 };
    let idx_k = (context / cfg.indexer.compress_ratio)
        .max(1)
        .saturating_mul(cfg.indexer.head_dim)
        .saturating_mul(idx_elem);
    let tail_k = cfg
        .indexer
        .compress_ratio
        .saturating_mul(cfg.indexer.head_dim)
        .saturating_mul(4);
    let per_layer_idx = idx_k.saturating_add(tail_k);
    let total_idx = full_layers.saturating_mul(per_layer_idx);
    match kv_tier {
        SparseKvTier::Vram => {
            let aligned_tokens = blocks.saturating_mul(BLOCK_TOKENS);
            let kv_main = full_layers
                .saturating_mul(aligned_tokens)
                .saturating_mul(kv_precision.bytes_per_token(cfg.heads.kv_width()));
            let bt = full_layers.saturating_mul(blocks).saturating_mul(4);
            kv_main.saturating_add(bt).saturating_add(total_idx)
        }
        SparseKvTier::PinnedHost | SparseKvTier::SsdBacked => {
            total_idx.saturating_add(tiered_staging_vram_bytes(cfg.heads, kv_precision))
        }
    }
}
