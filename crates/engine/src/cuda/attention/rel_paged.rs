//! Generic paged relative-position + attention-sink GQA CUDA dispatch
//! supporting sliding-window ring-wrapped or global linear KV arenas across
//! F32, F16, Q8_0, and Q4_0 precisions.

#[cfg(test)]
#[path = "rel_paged_tests.rs"]
mod tests;

use crate::{
    Result,
    cuda::{
        Cuda,
        attention::paged::{PagedKvArena, PagedKvStorage},
        device::{
            buffer::Buffer,
            dispatch::{dim, launch, require},
        },
    },
};

fn kv_storage_ptrs(storage: &PagedKvStorage) -> (u64, u64, u64, u64, u32) {
    match storage {
        PagedKvStorage::F32 { k_arena, v_arena } => (k_arena.pointer(), 0, v_arena.pointer(), 0, 0),
        PagedKvStorage::F16 { k_arena, v_arena } => (k_arena.pointer(), 0, v_arena.pointer(), 0, 1),
        PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => (
            k_q.pointer(),
            k_s.pointer(),
            v_q.pointer(),
            v_s.pointer(),
            2,
        ),
        PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => (
            k_q.pointer(),
            k_s.pointer(),
            v_q.pointer(),
            v_s.pointer(),
            3,
        ),
    }
}

/// Parameters for batched split-KV relative-bias + sink paged decode.
pub(crate) struct RelPagedDecodeArgs<'a> {
    pub(crate) q: &'a Buffer,
    pub(crate) rel_q: &'a Buffer,
    pub(crate) rel_bias: &'a Buffer,
    pub(crate) sinks: &'a Buffer,
    pub(crate) partials: &'a mut Buffer,
    pub(crate) output: &'a mut Buffer,
    pub(crate) seq_lens: &'a Buffer,
    pub(crate) block_tables: &'a Buffer,
    pub(crate) max_blocks: usize,
    pub(crate) batch: usize,
    pub(crate) d_rel: usize,
    pub(crate) rel_extent: usize,
    pub(crate) window: Option<usize>,
    pub(crate) ring_len: usize,
    pub(crate) num_splits: usize,
}

/// Parameters for causal relative-bias + sink paged prefill.
pub(crate) struct RelPagedPrefillArgs<'a> {
    pub(crate) q: &'a Buffer,
    pub(crate) rel_q: &'a Buffer,
    pub(crate) rel_bias: &'a Buffer,
    pub(crate) sinks: &'a Buffer,
    pub(crate) output: &'a mut Buffer,
    pub(crate) seq_ids: &'a Buffer,
    pub(crate) positions: &'a Buffer,
    pub(crate) block_tables: &'a Buffer,
    pub(crate) max_blocks: usize,
    pub(crate) count: usize,
    pub(crate) d_rel: usize,
    pub(crate) rel_extent: usize,
    pub(crate) window: Option<usize>,
    pub(crate) ring_len: usize,
    /// When set, all `count` tokens belong to sequence 0 at contiguous positions
    /// `start_pos..start_pos + count`, enabling the Tensor-Core GQA-3 D=128 fast path.
    pub(crate) contiguous_start: Option<usize>,
}

impl Cuda {
    /// Ring-aware KV write into `PagedKvArena` (`ring_len > 0` wraps `pos % ring_len`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_rel_paged_kv_write(
        &self,
        arena: &mut PagedKvArena,
        k_in: &Buffer,
        v_in: &Buffer,
        seq_ids: &Buffer,
        positions: &Buffer,
        block_tables: &Buffer,
        max_blocks: usize,
        count: usize,
        ring_len: usize,
    ) -> Result<()> {
        let h = arena.heads;
        require(
            count > 0
                && max_blocks > 0
                && h.width <= 256
                && (ring_len == 0 || ring_len.is_multiple_of(16))
                && k_in.len() >= count * h.kv_width()
                && v_in.len() >= count * h.kv_width()
                && seq_ids.len() >= count
                && positions.len() >= count,
        )?;
        let (k_ptr, ks_ptr, v_ptr, vs_ptr, kv_mode) = kv_storage_ptrs(&arena.storage);
        launch!(self, RelPagedKvWrite, [dim(count * h.kv), 1, 1], 256;
            k_in.pointer(), v_in.pointer(),
            k_ptr, ks_ptr, v_ptr, vs_ptr,
            seq_ids.pointer(), positions.pointer(), block_tables.pointer(),
            dim(max_blocks), dim(count), dim(h.kv), dim(h.width),
            dim(ring_len), kv_mode)
    }

    /// Batched split-KV relative-bias + attention-sink paged decode (`head_dim <= 128`, `d_rel <= 32`).
    pub(crate) fn run_rel_paged_attn_decode(
        &self,
        arena: &PagedKvArena,
        args: RelPagedDecodeArgs<'_>,
    ) -> Result<()> {
        let h = arena.heads;
        let splits = args.num_splits.max(1);
        require(
            args.batch > 0
                && args.max_blocks > 0
                && h.width <= 128
                && args.d_rel > 0
                && args.d_rel <= 32
                && (args.ring_len == 0 || args.ring_len.is_multiple_of(16))
                && args.q.len() >= args.batch * h.query_width()
                && args.rel_q.len() >= args.batch * h.query * args.d_rel
                && args.rel_bias.len() >= args.rel_extent * args.d_rel
                && args.sinks.len() >= args.batch * h.query
                && args.partials.len() >= args.batch * h.query * splits * (h.width + 2)
                && args.output.len() >= args.batch * h.query_width()
                && args.seq_lens.len() >= args.batch,
        )?;
        if self.compute == crate::CudaCompute::Balanced
            && h.width == 128
            && h.query == 3 * h.kv
            && !matches!(arena.storage, PagedKvStorage::F32 { .. })
        {
            match &arena.storage {
                PagedKvStorage::F16 { k_arena, v_arena } => {
                    launch!(self, RelPagedDecodeF16Gqa3D128, [dim(h.kv), dim(args.batch), dim(splits)], 256;
                        args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
                        k_arena.pointer(), v_arena.pointer(), args.partials.pointer(),
                        args.seq_lens.pointer(), args.block_tables.pointer(), dim(args.max_blocks),
                        dim(h.query), dim(h.kv), dim(args.d_rel), dim(args.rel_extent),
                        dim(args.window.unwrap_or(0)), dim(args.ring_len), dim(splits))?;
                }
                PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    launch!(self, RelPagedDecodeQ8Gqa3D128, [dim(h.kv), dim(args.batch), dim(splits)], 256;
                        args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.partials.pointer(), args.seq_lens.pointer(), args.block_tables.pointer(),
                        dim(args.max_blocks), dim(h.query), dim(h.kv), dim(args.d_rel),
                        dim(args.rel_extent), dim(args.window.unwrap_or(0)), dim(args.ring_len), dim(splits))?;
                }
                PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                    launch!(self, RelPagedDecodeQ4Gqa3D128, [dim(h.kv), dim(args.batch), dim(splits)], 256;
                        args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.partials.pointer(), args.seq_lens.pointer(), args.block_tables.pointer(),
                        dim(args.max_blocks), dim(h.query), dim(h.kv), dim(args.d_rel),
                        dim(args.rel_extent), dim(args.window.unwrap_or(0)), dim(args.ring_len), dim(splits))?;
                }
                PagedKvStorage::F32 { .. } => unreachable!(),
            }
        } else {
            let (k_ptr, ks_ptr, v_ptr, vs_ptr, kv_mode) = kv_storage_ptrs(&arena.storage);
            launch!(self, RelPagedAttnDecode, [dim(h.query), dim(args.batch), dim(splits)], 256;
                args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
                k_ptr, ks_ptr, v_ptr, vs_ptr,
                args.partials.pointer(), args.seq_lens.pointer(),
                args.block_tables.pointer(), dim(args.max_blocks),
                dim(h.query), dim(h.kv), dim(h.width), dim(args.d_rel),
                dim(args.rel_extent), dim(args.window.unwrap_or(0)), dim(args.ring_len),
                dim(splits), kv_mode)?;
        }
        launch!(self, RelPagedAttnDecodeMerge, [dim(h.query), dim(args.batch), 1], 128;
            args.partials.pointer(), args.sinks.pointer(), args.output.pointer(),
            dim(h.query), dim(h.width), dim(splits))
    }

    /// Causal relative-bias + attention-sink paged prefill (`head_dim <= 128`, `d_rel <= 32`).
    pub(crate) fn run_rel_paged_attn_prefill(
        &self,
        arena: &PagedKvArena,
        args: RelPagedPrefillArgs<'_>,
    ) -> Result<()> {
        let h = arena.heads;
        require(
            args.count > 0
                && args.max_blocks > 0
                && h.width <= 128
                && args.d_rel > 0
                && args.d_rel <= 32
                && (args.ring_len == 0 || args.ring_len.is_multiple_of(16))
                && args.q.len() >= args.count * h.query_width()
                && args.rel_q.len() >= args.count * h.query * args.d_rel
                && args.rel_bias.len() >= args.rel_extent * args.d_rel
                && args.sinks.len() >= args.count * h.query
                && args.output.len() >= args.count * h.query_width()
                && args.seq_ids.len() >= args.count
                && args.positions.len() >= args.count,
        )?;
        if self.compute == crate::CudaCompute::Balanced
            && h.width == 128
            && h.query == 3 * h.kv
            && (args.ring_len == 0 || args.ring_len.is_multiple_of(32))
            && let Some(start_pos) = args.contiguous_start
            && !matches!(arena.storage, PagedKvStorage::F32 { .. })
        {
            let grid = [dim(args.count.div_ceil(32)), dim(h.kv), 1];
            return match &arena.storage {
                PagedKvStorage::F16 { k_arena, v_arena } => {
                    launch!(self, RelPagedPrefillF16Gqa3D128, grid, 192;
                        args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
                        args.sinks.pointer(), k_arena.pointer(), v_arena.pointer(),
                        args.output.pointer(), args.block_tables.pointer(),
                        dim(start_pos), dim(args.count), dim(h.query), dim(h.kv),
                        dim(args.d_rel), dim(args.rel_extent),
                        dim(args.window.unwrap_or(0)), dim(args.ring_len))
                }
                PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    launch!(self, RelPagedPrefillQ8Gqa3D128, grid, 192;
                        args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
                        args.sinks.pointer(), k_q.pointer(), k_s.pointer(),
                        v_q.pointer(), v_s.pointer(),
                        args.output.pointer(), args.block_tables.pointer(),
                        dim(start_pos), dim(args.count), dim(h.query), dim(h.kv),
                        dim(args.d_rel), dim(args.rel_extent),
                        dim(args.window.unwrap_or(0)), dim(args.ring_len))
                }
                PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                    launch!(self, RelPagedPrefillQ4Gqa3D128, grid, 192;
                        args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
                        args.sinks.pointer(), k_q.pointer(), k_s.pointer(),
                        v_q.pointer(), v_s.pointer(),
                        args.output.pointer(), args.block_tables.pointer(),
                        dim(start_pos), dim(args.count), dim(h.query), dim(h.kv),
                        dim(args.d_rel), dim(args.rel_extent),
                        dim(args.window.unwrap_or(0)), dim(args.ring_len))
                }
                PagedKvStorage::F32 { .. } => unreachable!(),
            };
        }
        let (k_ptr, ks_ptr, v_ptr, vs_ptr, kv_mode) = kv_storage_ptrs(&arena.storage);
        launch!(self, RelPagedAttnPrefill, [dim(h.query), dim(args.count), 1], 256;
            args.q.pointer(), args.rel_q.pointer(), args.rel_bias.pointer(),
            args.sinks.pointer(),
            k_ptr, ks_ptr, v_ptr, vs_ptr,
            args.output.pointer(), args.seq_ids.pointer(), args.positions.pointer(),
            args.block_tables.pointer(), dim(args.max_blocks),
            dim(args.count), dim(h.query), dim(h.kv), dim(h.width),
            dim(args.d_rel), dim(args.rel_extent), dim(args.window.unwrap_or(0)),
            dim(args.ring_len), kv_mode)
    }
}
