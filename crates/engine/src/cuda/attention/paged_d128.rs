//! Dispatch for GQA-shared D=128 dynamic split-KV decode and Tensor-Core prefill.

use crate::{
    Result,
    cuda::{
        Cuda,
        attention::paged::{PagedDecodeArgs, PagedKvArena, PagedKvStorage, PagedPrefillArgs},
        device::dispatch::{dim, launch, require},
    },
};

/// Maximum dynamic split-KV partitions for long-context paged decode.
pub(crate) const MAX_PAGED_DECODE_SPLITS: usize = 64;

/// Chooses split-KV parallelism proportional to populated sequence length.
pub(crate) fn choose_paged_decode_splits(max_seq_len: usize, batch: usize) -> usize {
    if batch <= 1 {
        max_seq_len.div_ceil(512).clamp(4, MAX_PAGED_DECODE_SPLITS)
    } else {
        let cap = (MAX_PAGED_DECODE_SPLITS / batch).clamp(1, 32);
        max_seq_len.div_ceil(512).clamp(1, cap)
    }
}

impl Cuda {
    /// Tries the GQA-shared dynamic split-KV D=128 decode path (`G = 6` or `G = 3`).
    /// Returns `Ok(true)` if dispatched, `Ok(false)` to fall back to generic decode.
    pub(super) fn try_paged_decode_gqa_d128(
        &self,
        arena: &PagedKvArena,
        args: &mut PagedDecodeArgs<'_>,
        splits: usize,
        gate_ptr: u64,
        win: u32,
    ) -> Result<bool> {
        let h = arena.heads;
        if h.width != 128 || matches!(arena.storage, PagedKvStorage::F32 { .. }) {
            return Ok(false);
        }
        let group = h.query / h.kv;
        let g = if group.is_multiple_of(6) {
            6usize
        } else if group.is_multiple_of(3) {
            3usize
        } else {
            return Ok(false);
        };
        let needed_partials = args.batch * h.query * splits * (h.width + 2);
        require(
            args.batch > 0
                && args.max_blocks > 0
                && args.partials.len() >= needed_partials
                && args.output.len() >= args.batch * h.query_width(),
        )?;
        let direct = splits == 1
            && matches!(
                args.gate_mode,
                crate::cuda::attention::paged::PagedGateMode::None
            );
        let dst_ptr = if direct {
            args.output.pointer()
        } else {
            args.partials.pointer()
        };
        let split_arg = if direct { 0u32 } else { dim(splits) };
        let grid = [dim(h.query / g), dim(args.batch), dim(splits)];
        match (&arena.storage, g) {
            (PagedKvStorage::F16 { k_arena, v_arena }, 6) => {
                launch!(self, PagedAttnDecodeF16Gqa6D128, grid, 256;
                    args.q.pointer(), k_arena.pointer(), v_arena.pointer(),
                    dst_ptr, args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), win, split_arg)?;
            }
            (PagedKvStorage::F16 { k_arena, v_arena }, 3) => {
                launch!(self, PagedAttnDecodeF16Gqa3D128, grid, 256;
                    args.q.pointer(), k_arena.pointer(), v_arena.pointer(),
                    dst_ptr, args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), win, split_arg)?;
            }
            (PagedKvStorage::Q8 { k_q, k_s, v_q, v_s }, 6) => {
                launch!(self, PagedAttnDecodeQ8Gqa6D128, grid, 256;
                    args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    dst_ptr, args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), win, split_arg)?;
            }
            (PagedKvStorage::Q8 { k_q, k_s, v_q, v_s }, 3) => {
                launch!(self, PagedAttnDecodeQ8Gqa3D128, grid, 256;
                    args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    dst_ptr, args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), win, split_arg)?;
            }
            (PagedKvStorage::Q4 { k_q, k_s, v_q, v_s }, 6) => {
                launch!(self, PagedAttnDecodeQ4Gqa6D128, grid, 256;
                    args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    dst_ptr, args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), win, split_arg)?;
            }
            (PagedKvStorage::Q4 { k_q, k_s, v_q, v_s }, 3) => {
                launch!(self, PagedAttnDecodeQ4Gqa3D128, grid, 256;
                    args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    dst_ptr, args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), win, split_arg)?;
            }
            _ => return Ok(false),
        }
        if !direct {
            launch!(self, PagedAttnDecodeMergeSplits, [dim(h.query), dim(args.batch), 1], 256;
                args.partials.pointer(), gate_ptr, args.output.pointer(),
                dim(h.query), dim(h.width), args.gate_mode as u32, dim(splits))?;
        }
        Ok(true)
    }

    /// Tries the GQA-shared Tensor-Core D=128 prefill path (`G = 6` or `G = 3`).
    pub(super) fn try_paged_prefill_gqa_d128(
        &self,
        arena: &PagedKvArena,
        args: &mut PagedPrefillArgs<'_>,
        gate_ptr: u64,
    ) -> Result<bool> {
        let h = arena.heads;
        if !self.is_balanced() || args.count < 2 || h.width != 128 {
            return Ok(false);
        }
        let group = h.query / h.kv;
        let win = dim(args.window.unwrap_or(0));
        match &arena.storage {
            PagedKvStorage::F16 { k_arena, v_arena } if group.is_multiple_of(6) => {
                let grid = [dim(args.count.div_ceil(32)), dim(h.query / 6), 1];
                launch!(self, PagedAttnPrefillF16Gqa6D128, grid, 384;
                    args.q.pointer(), gate_ptr, k_arena.pointer(), v_arena.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), win, args.gate_mode as u32)?;
                Ok(true)
            }
            PagedKvStorage::F16 { k_arena, v_arena } if group.is_multiple_of(3) => {
                let grid = [dim(args.count.div_ceil(32)), dim(h.query / 3), 1];
                launch!(self, PagedAttnPrefillF16Gqa3D128, grid, 192;
                    args.q.pointer(), gate_ptr, k_arena.pointer(), v_arena.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), win, args.gate_mode as u32)?;
                Ok(true)
            }
            PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } if group.is_multiple_of(6) => {
                let grid = [dim(args.count.div_ceil(32)), dim(h.query / 6), 1];
                launch!(self, PagedAttnPrefillQ8Gqa6D128, grid, 384;
                    args.q.pointer(), gate_ptr,
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), win, args.gate_mode as u32)?;
                Ok(true)
            }
            PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } if group.is_multiple_of(3) => {
                let grid = [dim(args.count.div_ceil(32)), dim(h.query / 3), 1];
                launch!(self, PagedAttnPrefillQ8Gqa3D128, grid, 192;
                    args.q.pointer(), gate_ptr,
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), win, args.gate_mode as u32)?;
                Ok(true)
            }
            PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } if group.is_multiple_of(6) => {
                let grid = [dim(args.count.div_ceil(32)), dim(h.query / 6), 1];
                launch!(self, PagedAttnPrefillQ4Gqa6D128, grid, 384;
                    args.q.pointer(), gate_ptr,
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), win, args.gate_mode as u32)?;
                Ok(true)
            }
            PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } if group.is_multiple_of(3) => {
                let grid = [dim(args.count.div_ceil(32)), dim(h.query / 3), 1];
                launch!(self, PagedAttnPrefillQ4Gqa3D128, grid, 192;
                    args.q.pointer(), gate_ptr,
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), win, args.gate_mode as u32)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
