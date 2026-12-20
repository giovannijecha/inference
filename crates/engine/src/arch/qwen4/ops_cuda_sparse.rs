//! CUDA sparse-attention state and reusable per-session scratch types for `arch/qwen4`.

use crate::{
    Result,
    cpu::attention::sparse_indexer::SparseIndexConfig,
    cuda::{
        Cuda,
        attention::{
            paged::PagedKvArena,
            sparse_indexer::CudaSparseIndexerCache,
            tiered_sparse::{TieredSparseKv, TieredStaging},
        },
        device::buffer::Buffer,
    },
    ops::{Heads, Ops},
    runtime::kv::{BLOCK_TOKENS, KvPrecision, SparseKvTier},
};

pub(crate) enum CudaSparseKvStore {
    Vram {
        arena: PagedKvArena,
        block_table: Buffer,
        num_blocks: usize,
    },
    Tiered(TieredSparseKv),
}

pub(crate) struct CudaSparseAttnState {
    pub(crate) store: CudaSparseKvStore,
    pub(crate) indexer: CudaSparseIndexerCache,
}

/// Reusable device scratch shared across all sparse-attention layers in a
/// session, eliminating per-step `cuMemAlloc`/`cuMemFree` stream stalls.
pub(crate) struct CudaSparseScratch {
    pub(super) q_idx_prepped: Buffer,
    pub(super) q_cap: usize,
    pub(super) scores: Buffer,
    pub(super) scores_cap: usize,
    pub(super) sel_blocks: Buffer,
    pub(super) sel_cap: usize,
    pub(super) sel_counts: Buffer,
    pub(super) seq_dev: Buffer,
    pub(super) pos_dev: Buffer,
    pub(super) split_partials: Buffer,
    pub(super) count_cap: usize,
    pub(super) host_pos: Vec<u32>,
    pub(super) tiered_staging: Option<TieredStaging>,
}

impl CudaSparseScratch {
    pub(super) fn allocate(cuda: &Cuda, idx_cfg: SparseIndexConfig, cap: usize) -> Result<Self> {
        let cap = cap.max(1);
        let q_cap = cap * idx_cfg.num_q_heads * idx_cfg.head_dim;
        let scores_cap = cap * 512;
        let sel_cap = cap * idx_cfg.top_blocks().max(1);
        Ok(Self {
            q_idx_prepped: cuda.scratch(q_cap)?,
            q_cap,
            scores: cuda.scratch(scores_cap)?,
            scores_cap,
            sel_blocks: cuda.allocate(sel_cap, false)?,
            sel_cap,
            sel_counts: cuda.allocate(cap, false)?,
            seq_dev: cuda.allocate(cap, true)?,
            pos_dev: cuda.allocate(cap, false)?,
            split_partials: cuda.scratch(4 * 32 * 8 * 258)?,
            count_cap: cap,
            host_pos: Vec::with_capacity(cap),
            tiered_staging: None,
        })
    }
}

impl CudaSparseAttnState {
    pub(super) fn allocate(
        cuda: &Cuda,
        heads: Heads,
        context: usize,
        kv_precision: KvPrecision,
        kv_tier: SparseKvTier,
        idx_cfg: SparseIndexConfig,
    ) -> Result<Self> {
        let num_blocks = context.div_ceil(BLOCK_TOKENS);
        let store = match kv_tier {
            SparseKvTier::Vram => {
                let arena = PagedKvArena::allocate(cuda, num_blocks, heads, kv_precision)?;
                let block_table = cuda.allocate(num_blocks, false)?;
                block_table.upload_ids(&(0..num_blocks as u32).collect::<Vec<_>>())?;
                CudaSparseKvStore::Vram {
                    arena,
                    block_table,
                    num_blocks,
                }
            }
            SparseKvTier::PinnedHost | SparseKvTier::SsdBacked => CudaSparseKvStore::Tiered(
                TieredSparseKv::allocate(kv_tier, heads, kv_precision, num_blocks)?,
            ),
        };
        Ok(Self {
            store,
            indexer: CudaSparseIndexerCache::allocate(cuda, idx_cfg, context)?,
        })
    }
}
