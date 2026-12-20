//! CUDA dispatch and device cache for generic block-compressed sparse
//! attention indexing and selected-row causal gated GQA.

#![allow(dead_code)] // Optional device operation.

use crate::{
    Error, Result,
    cpu::attention::sparse_indexer::SparseIndexConfig,
    cuda::{
        Cuda,
        attention::paged::{PagedKvArena, PagedKvStorage},
        device::{
            buffer::Buffer,
            dispatch::{dim, grid, launch, require},
        },
    },
};

/// Device-side rollback snapshot of a `CudaSparseIndexerCache` (zero D2H syncs).
pub(crate) struct CudaSparseIndexerSnapshot {
    pub(crate) len: usize,
    pub(crate) tail_k: Buffer,
}

/// Device-resident compressed key cache and trailing raw key buffer for one layer.
pub(crate) struct CudaSparseIndexerCache {
    pub(crate) config: SparseIndexConfig,
    pub(crate) comp_k: Buffer,
    pub(crate) comp_k_f16: bool,
    pub(crate) tail_k: Buffer,
    pub(crate) max_blocks: usize,
    pub(crate) len: usize,
}

impl CudaSparseIndexerCache {
    pub(crate) fn allocate(
        cuda: &Cuda,
        config: SparseIndexConfig,
        max_tokens: usize,
    ) -> Result<Self> {
        Self::allocate_with_f16(cuda, config, max_tokens, cuda.is_balanced())
    }

    pub(crate) fn allocate_with_f16(
        cuda: &Cuda,
        config: SparseIndexConfig,
        max_tokens: usize,
        comp_k_f16: bool,
    ) -> Result<Self> {
        config.validate()?;
        require(config.head_dim <= 256 && (!comp_k_f16 || config.head_dim.is_multiple_of(2)))?;
        let max_blocks = max_tokens / config.compress_ratio;
        let elems = max_blocks.max(1) * config.head_dim;
        let words = if comp_k_f16 { elems / 2 } else { elems };
        let comp_k = cuda.allocate(words, false)?;
        let tail_k = cuda.allocate(config.compress_ratio * config.head_dim, false)?;
        tail_k.clear()?;
        Ok(Self {
            config,
            comp_k,
            comp_k_f16,
            tail_k,
            max_blocks,
            len: 0,
        })
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.len = 0;
        self.tail_k.clear()
    }

    pub(crate) fn alloc_snapshot(
        cuda: &Cuda,
        config: SparseIndexConfig,
    ) -> Result<CudaSparseIndexerSnapshot> {
        let tail_k = cuda.allocate(config.compress_ratio * config.head_dim, false)?;
        Ok(CudaSparseIndexerSnapshot { len: 0, tail_k })
    }

    pub(crate) fn snapshot_into(&self, dst: &mut CudaSparseIndexerSnapshot) -> Result<()> {
        if dst.tail_k.len() != self.tail_k.len() {
            return Err(Error::invalid("CUDA sparse indexer snapshot mismatch"));
        }
        dst.tail_k.copy_from(&self.tail_k)?;
        dst.len = self.len;
        Ok(())
    }

    pub(crate) fn restore(&mut self, snap: &CudaSparseIndexerSnapshot) -> Result<()> {
        if snap.tail_k.len() != self.tail_k.len() {
            return Err(Error::invalid("CUDA sparse indexer snapshot mismatch"));
        }
        self.tail_k.copy_from(&snap.tail_k)?;
        self.len = snap.len;
        Ok(())
    }
}

/// Scratch buffers for scoring and selecting top-K compressed blocks for `count` queries.
pub(crate) struct SparseSelectScratch<'a> {
    pub(crate) q_prepped: &'a mut Buffer,
    pub(crate) scores: &'a mut Buffer,
    pub(crate) selected_blocks: &'a mut Buffer,
    pub(crate) selected_counts: &'a mut Buffer,
    pub(crate) score_stride: usize,
}

/// Arguments for selected-row causal gated GQA over a `PagedKvArena`.
pub(crate) struct PagedSparseAttnArgs<'a> {
    pub(crate) q: &'a Buffer,
    pub(crate) gate: Option<&'a Buffer>,
    pub(crate) output: &'a mut Buffer,
    pub(crate) block_table: &'a Buffer,
    pub(crate) selected_blocks: &'a Buffer,
    pub(crate) selected_counts: &'a Buffer,
    pub(crate) start_pos: usize,
    pub(crate) count: usize,
    pub(crate) top_blocks: usize,
    pub(crate) compress_ratio: usize,
    pub(crate) split_partials: Option<&'a mut Buffer>,
}

impl Cuda {
    /// Appends `count` raw indexer keys `[count, head_dim]` into `cache`, compressing any
    /// newly completed `compress_ratio`-token blocks and updating the trailing buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sparse_index_append_k(
        &self,
        cache: &mut CudaSparseIndexerCache,
        k_in: &Buffer,
        k_norm: &Buffer,
        freqs: &Buffer,
        count: usize,
        eps: f32,
    ) -> Result<()> {
        let cfg = cache.config;
        let prev_len = cache.len;
        let new_len = prev_len + count;
        let prev_blocks = prev_len / cfg.compress_ratio;
        let new_blocks = new_len / cfg.compress_ratio;
        require(
            count > 0
                && new_blocks <= cache.max_blocks
                && k_in.len() >= count * cfg.head_dim
                && k_norm.len() == cfg.head_dim,
        )?;
        let num_new = new_blocks - prev_blocks;
        if num_new > 0 {
            if cache.comp_k_f16 {
                launch!(self, SparseIndexCompressKF16, [dim(num_new), 1, 1], 256;
                    k_in.pointer(), cache.tail_k.pointer(), k_norm.pointer(), freqs.pointer(),
                    cache.comp_k.pointer(), dim(prev_len), dim(cfg.head_dim),
                    dim(cfg.rotary_dim), dim(cfg.compress_ratio), eps)?;
            } else {
                launch!(self, SparseIndexCompressK, [dim(num_new), 1, 1], 256;
                    k_in.pointer(), cache.tail_k.pointer(), k_norm.pointer(), freqs.pointer(),
                    cache.comp_k.pointer(), dim(prev_len), dim(cfg.head_dim),
                    dim(cfg.rotary_dim), dim(cfg.compress_ratio), eps)?;
            }
        }
        let tail_len = new_len % cfg.compress_ratio;
        if tail_len > 0 {
            let elems = tail_len * cfg.head_dim;
            launch!(self, SparseIndexUpdateTail, grid(elems, 256), 256;
                k_in.pointer(), cache.tail_k.pointer(),
                dim(prev_len), dim(count), dim(cfg.head_dim), dim(cfg.compress_ratio))?;
        }
        cache.len = new_len;
        Ok(())
    }

    /// Prepares `count` indexer queries at `start_pos..start_pos + count`, scores all complete
    /// causal blocks in `cache`, and selects the exact top-K block indices in ascending order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sparse_index_select_blocks(
        &self,
        cache: &CudaSparseIndexerCache,
        q_raw: &Buffer,
        q_norm: &Buffer,
        freqs: &Buffer,
        start_pos: usize,
        count: usize,
        eps: f32,
        scratch: SparseSelectScratch<'_>,
    ) -> Result<()> {
        let cfg = cache.config;
        let top_blocks = cfg.top_blocks();
        let max_complete = (start_pos + count) / cfg.compress_ratio;
        const SUB_TILE: usize = 128;
        let sub_max = count.min(SUB_TILE);
        require(
            count > 0
                && max_complete <= cache.len / cfg.compress_ratio
                && q_raw.len() >= count * cfg.num_q_heads * cfg.head_dim
                && q_norm.len() == cfg.head_dim
                && scratch.q_prepped.len() >= sub_max * cfg.num_q_heads * cfg.head_dim
                && scratch.selected_blocks.len() >= count * top_blocks
                && scratch.selected_counts.len() >= count
                && (max_complete <= top_blocks
                    || (scratch.score_stride >= max_complete
                        && scratch.scores.len() >= sub_max * scratch.score_stride)),
        )?;

        let q_row_bytes = (cfg.num_q_heads * cfg.head_dim * 4) as u64;
        let sel_row_bytes = (top_blocks * 4) as u64;
        let mut off = 0_usize;
        while off < count {
            let sub = (count - off).min(SUB_TILE);
            let sub_start = start_pos + off;
            let sub_complete = (sub_start + sub) / cfg.compress_ratio;
            let q_ptr = q_raw.pointer() + off as u64 * q_row_bytes;
            let sel_ptr = scratch.selected_blocks.pointer() + off as u64 * sel_row_bytes;
            let cnt_ptr = scratch.selected_counts.pointer() + (off * 4) as u64;
            if sub_complete > top_blocks {
                launch!(self, SparseIndexPrepQ, [dim(sub * cfg.num_q_heads), 1, 1], 256;
                    q_ptr, q_norm.pointer(), freqs.pointer(),
                    scratch.q_prepped.pointer(), dim(sub_start),
                    dim(cfg.num_q_heads), dim(cfg.head_dim), dim(cfg.rotary_dim), eps)?;
                if cache.comp_k_f16 {
                    if sub >= 16 && cfg.head_dim == 128 {
                        launch!(self, SparseIndexScoreQTc,
                            [dim(sub_complete.div_ceil(64)), dim(sub.div_ceil(64)), 1], 256;
                            scratch.q_prepped.pointer(), cache.comp_k.pointer(),
                            scratch.scores.pointer(), dim(sub_start), dim(sub), dim(sub_complete),
                            dim(scratch.score_stride), dim(cfg.num_q_heads),
                            dim(cfg.compress_ratio))?;
                    } else {
                        launch!(self, SparseIndexScoreQF16,
                            [dim(sub_complete.div_ceil(8)), 1, 1], 256;
                            scratch.q_prepped.pointer(), cache.comp_k.pointer(),
                            scratch.scores.pointer(), dim(sub_start), dim(sub),
                            dim(scratch.score_stride), dim(cfg.num_q_heads),
                            dim(cfg.head_dim), dim(cfg.compress_ratio))?;
                    }
                } else {
                    launch!(self, SparseIndexScoreQ, [dim(sub_complete.div_ceil(8)), dim(sub), 1], 256;
                        scratch.q_prepped.pointer(), cache.comp_k.pointer(), scratch.scores.pointer(),
                        dim(sub_start), dim(scratch.score_stride),
                        dim(cfg.num_q_heads), dim(cfg.head_dim), dim(cfg.compress_ratio))?;
                }
            }
            launch!(self, SparseIndexTopkBlocks, [dim(sub), 1, 1], 256;
                scratch.scores.pointer(), sel_ptr,
                cnt_ptr, dim(sub_start),
                dim(scratch.score_stride), dim(cfg.compress_ratio), dim(top_blocks))?;
            off += sub;
        }
        Ok(())
    }

    /// Prepares `[Q, Gate]` split + per-head RMSNorm + partial RoPE into F32 buffers
    /// ready for any `PagedKvArena` precision write (`F32`, `F16`, `Q8_0`, `Q4_0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gated_prep_qk_only(
        &self,
        q_and_gate: &Buffer,
        q_out: &mut Buffer,
        gate_out: &mut Buffer,
        k_in: &Buffer,
        k_out: &mut Buffer,
        q_norm: &Buffer,
        k_norm: &Buffer,
        rotations: &Buffer,
        heads: crate::ops::Heads,
        count: usize,
        rotary_dim: usize,
        eps: f32,
    ) -> Result<()> {
        require(
            count > 0
                && heads.width <= 256
                && rotary_dim <= heads.width
                && rotary_dim.is_multiple_of(2)
                && q_and_gate.len() >= count * 2 * heads.query_width()
                && q_out.len() >= count * heads.query_width()
                && gate_out.len() >= count * heads.query_width()
                && k_in.len() >= count * heads.kv_width()
                && k_out.len() >= count * heads.kv_width(),
        )?;
        let blocks = dim(count * (heads.query + heads.kv));
        launch!(self, GatedPrepQkOnly, [blocks, 1, 1], 256;
            q_and_gate.pointer(), q_out.pointer(), gate_out.pointer(),
            k_in.pointer(), k_out.pointer(), q_norm.pointer(), k_norm.pointer(),
            rotations.pointer(), dim(count), dim(heads.query), dim(heads.kv),
            dim(heads.width), dim(rotary_dim), eps)
    }

    /// Scatters `count` block-table entries on device: `block_table[orig_ids[i]] = i`.
    pub(crate) fn scatter_block_table(
        &self,
        block_table: &mut Buffer,
        orig_ids: &Buffer,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        require(orig_ids.len() >= count)?;
        launch!(self, ScatterBlockTable, grid(count, 256), 256;
            block_table.pointer(), orig_ids.pointer(), dim(count))
    }

    /// Runs selected-row causal gated GQA over `arena` (`F32`, `F16`, or `Q4_0` paged KV).
    pub(crate) fn run_paged_sparse_attention(
        &self,
        arena: &PagedKvArena,
        mut args: PagedSparseAttnArgs<'_>,
    ) -> Result<()> {
        let h = arena.heads;
        require(
            args.count > 0
                && h.width <= 256
                && args.q.len() >= args.count * h.query_width()
                && args.output.len() >= args.count * h.query_width()
                && args.selected_blocks.len() >= args.count * args.top_blocks
                && args.selected_counts.len() >= args.count,
        )?;
        let gate_ptr = args.gate.map_or(0_u64, Buffer::pointer);
        let has_gate = u32::from(args.gate.is_some());
        match &arena.storage {
            PagedKvStorage::F32 { k_arena, v_arena } => {
                launch!(self, PagedSparseAttnF32, [dim(h.query), dim(args.count), 1], 256;
                    args.q.pointer(), gate_ptr, k_arena.pointer(), v_arena.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    args.selected_blocks.pointer(), args.selected_counts.pointer(),
                    dim(args.start_pos), dim(args.top_blocks), dim(args.compress_ratio),
                    dim(h.query), dim(h.kv), dim(h.width), has_gate)
            }
            PagedKvStorage::F16 { k_arena, v_arena } => {
                launch!(self, PagedSparseAttnF16, [dim(h.query), dim(args.count), 1], 256;
                    args.q.pointer(), gate_ptr, k_arena.pointer(), v_arena.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    args.selected_blocks.pointer(), args.selected_counts.pointer(),
                    dim(args.start_pos), dim(args.top_blocks), dim(args.compress_ratio),
                    dim(h.query), dim(h.kv), dim(h.width), has_gate)
            }
            PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                if self.is_balanced()
                    && args.count <= 4
                    && args.start_pos >= 128
                    && h.width == 256
                    && (h.query / h.kv).is_multiple_of(4)
                    && let Some(partials) = args.split_partials.as_deref_mut()
                {
                    let splits: usize = if args.count == 1 { 16 } else { 8 };
                    let need_partials = args.count * h.query * splits * (h.width + 2);
                    if partials.len() >= need_partials {
                        launch!(self, PagedSparseAttnQ4Gqa4Partial,
                            [dim(h.query / 4), dim(splits), dim(args.count)], 256;
                            args.q.pointer(),
                            k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                            partials.pointer(), args.block_table.pointer(),
                            args.selected_blocks.pointer(), args.selected_counts.pointer(),
                            dim(args.start_pos), dim(args.top_blocks), dim(args.compress_ratio),
                            dim(h.query), dim(h.kv), dim(splits))?;
                        return launch!(self, PagedSparseAttnQ4Merge, [dim(h.query), dim(args.count), 1], 256;
                            partials.pointer(), gate_ptr, args.output.pointer(),
                            dim(h.query), dim(h.width), dim(splits), has_gate);
                    }
                }
                const SPARSE_Q4_SPLITS: usize = 8;
                let need_partials = h.query * SPARSE_Q4_SPLITS * (h.width + 2);
                if args.count == 1
                    && args.start_pos >= 128
                    && let Some(partials) = args.split_partials
                    && partials.len() >= need_partials
                {
                    launch!(self, PagedSparseAttnQ4Partial,
                        [dim(h.query), dim(SPARSE_Q4_SPLITS), 1], 256;
                        args.q.pointer(),
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        partials.pointer(), args.block_table.pointer(),
                        args.selected_blocks.pointer(), args.selected_counts.pointer(),
                        dim(args.start_pos), dim(args.top_blocks), dim(args.compress_ratio),
                        dim(h.query), dim(h.kv), dim(h.width), dim(SPARSE_Q4_SPLITS))?;
                    return launch!(self, PagedSparseAttnQ4Merge, [dim(h.query), 1, 1], 256;
                        partials.pointer(), gate_ptr, args.output.pointer(),
                        dim(h.query), dim(h.width), dim(SPARSE_Q4_SPLITS), has_gate);
                }
                if self.is_balanced()
                    && args.count >= 5
                    && h.width == 256
                    && (h.query / h.kv).is_multiple_of(4)
                {
                    return launch!(self, PagedSparseAttnQ4Gqa4, [dim(h.query / 4), dim(args.count), 1], 256;
                        args.q.pointer(), gate_ptr,
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.output.pointer(), args.block_table.pointer(),
                        args.selected_blocks.pointer(), args.selected_counts.pointer(),
                        dim(args.start_pos), dim(args.top_blocks), dim(args.compress_ratio),
                        dim(h.query), dim(h.kv), has_gate);
                }
                launch!(self, PagedSparseAttnQ4, [dim(h.query), dim(args.count), 1], 256;
                    args.q.pointer(), gate_ptr,
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    args.selected_blocks.pointer(), args.selected_counts.pointer(),
                    dim(args.start_pos), dim(args.top_blocks), dim(args.compress_ratio),
                    dim(h.query), dim(h.kv), dim(h.width), has_gate)
            }
            PagedKvStorage::Q8 { .. } => Err(Error::unsupported(
                "paged sparse attention supports F32, F16, and Q4_0 KV",
            )),
        }
    }
}
