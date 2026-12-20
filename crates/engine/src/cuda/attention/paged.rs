//! Block-paged KV (`B = 16`, F16 and Q8_0) VRAM arena and batched CUDA dispatch.
#![allow(dead_code)]

#[cfg(test)]
use crate::runtime::kv::BLOCK_TOKENS;
#[cfg(test)]
#[path = "paged_prefill_tests.rs"]
mod prefill_tests;
#[cfg(test)]
#[path = "paged_tests.rs"]
mod tests;

use crate::{
    Result,
    cuda::{
        Cuda,
        device::{
            buffer::Buffer,
            dispatch::{dim, launch, require},
        },
    },
    ops::Heads,
    runtime::kv::KvPrecision,
};

/// Output gate mode for paged attention kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub(crate) enum PagedGateMode {
    None = 0,
    ScalarPerHead = 1,
    Elementwise = 2,
}

/// Device-resident block-paged KV storage for one attention layer (`B = 16`).
pub(crate) enum PagedKvStorage {
    F32 {
        k_arena: Buffer,
        v_arena: Buffer,
    },
    F16 {
        k_arena: Buffer,
        v_arena: Buffer,
    },
    Q8 {
        k_q: Buffer,
        k_s: Buffer,
        v_q: Buffer,
        v_s: Buffer,
    },
    Q4 {
        k_q: Buffer,
        k_s: Buffer,
        v_q: Buffer,
        v_s: Buffer,
    },
}

/// Shared VRAM arena holding `num_blocks` physical `B = 16`-token blocks for one layer.
pub(crate) struct PagedKvArena {
    pub(crate) storage: PagedKvStorage,
    pub(crate) num_blocks: usize,
    pub(crate) heads: Heads,
}

impl PagedKvArena {
    pub(crate) fn allocate(
        cuda: &Cuda,
        num_blocks: usize,
        heads: Heads,
        precision: KvPrecision,
    ) -> Result<Self> {
        use crate::cuda::kv::pack::{PagedKvPlaneBytes, plane_bytes};
        let storage = match plane_bytes(num_blocks, heads, precision)? {
            PagedKvPlaneBytes::Pair { k, v } if precision == KvPrecision::F32 => {
                PagedKvStorage::F32 {
                    k_arena: Buffer::new(&cuda.context, k, false)?,
                    v_arena: Buffer::new(&cuda.context, v, false)?,
                }
            }
            PagedKvPlaneBytes::Pair { k, v } => PagedKvStorage::F16 {
                k_arena: Buffer::new(&cuda.context, k, false)?,
                v_arena: Buffer::new(&cuda.context, v, false)?,
            },
            PagedKvPlaneBytes::Quantized { k_q, k_s, v_q, v_s }
                if precision == KvPrecision::Q8_0 =>
            {
                PagedKvStorage::Q8 {
                    k_q: Buffer::new(&cuda.context, k_q, false)?,
                    k_s: Buffer::new(&cuda.context, k_s, false)?,
                    v_q: Buffer::new(&cuda.context, v_q, false)?,
                    v_s: Buffer::new(&cuda.context, v_s, false)?,
                }
            }
            PagedKvPlaneBytes::Quantized { k_q, k_s, v_q, v_s } => PagedKvStorage::Q4 {
                k_q: Buffer::new(&cuda.context, k_q, false)?,
                k_s: Buffer::new(&cuda.context, k_s, false)?,
                v_q: Buffer::new(&cuda.context, v_q, false)?,
                v_s: Buffer::new(&cuda.context, v_s, false)?,
            },
        };
        Ok(Self {
            storage,
            num_blocks,
            heads,
        })
    }
}

pub(crate) use super::paged_d128::{MAX_PAGED_DECODE_SPLITS, choose_paged_decode_splits};

/// Parameters for batched split-KV paged decode across `batch` sequences.
pub(crate) struct PagedDecodeArgs<'a> {
    pub(crate) q: &'a Buffer,
    pub(crate) gate: Option<&'a Buffer>,
    pub(crate) gate_mode: PagedGateMode,
    pub(crate) partials: &'a mut Buffer,
    pub(crate) output: &'a mut Buffer,
    pub(crate) seq_lens: &'a Buffer,
    pub(crate) block_tables: &'a Buffer,
    pub(crate) max_blocks: usize,
    pub(crate) batch: usize,
    pub(crate) window: Option<usize>,
    pub(crate) num_splits: usize,
}

/// Parameters for in-place paged prefill with zero-copy prefix reuse.
pub(crate) struct PagedPrefillArgs<'a> {
    pub(crate) q: &'a Buffer,
    pub(crate) gate: Option<&'a Buffer>,
    pub(crate) gate_mode: PagedGateMode,
    pub(crate) output: &'a mut Buffer,
    pub(crate) block_table: &'a Buffer,
    pub(crate) start_pos: usize,
    pub(crate) count: usize,
    pub(crate) window: Option<usize>,
}

/// Parameters for batched 1-token Gated DeltaNet decode across `batch` sequences.
pub(crate) struct DeltaNetBatchArgs<'a> {
    pub(crate) conv_state_ptrs: &'a Buffer,
    pub(crate) h_state_ptrs: &'a Buffer,
    pub(crate) qkv_in: &'a Buffer,
    pub(crate) qkv_stride: usize,
    pub(crate) conv_scratch: &'a mut Buffer,
    pub(crate) z_in: &'a Buffer,
    pub(crate) z_stride: usize,
    pub(crate) z_offset: usize,
    pub(crate) beta_in: &'a Buffer,
    pub(crate) beta_stride: usize,
    pub(crate) beta_offset: usize,
    pub(crate) alpha_in: &'a Buffer,
    pub(crate) alpha_stride: usize,
    pub(crate) alpha_offset: usize,
    pub(crate) conv_weight: &'a Buffer,
    pub(crate) ssm_a: &'a Buffer,
    pub(crate) dt_bias: &'a Buffer,
    pub(crate) norm_weight: &'a Buffer,
    pub(crate) output: &'a mut Buffer,
    pub(crate) batch: usize,
    pub(crate) num_k_heads: usize,
    pub(crate) num_v_heads: usize,
    pub(crate) kd: usize,
    pub(crate) vd: usize,
    pub(crate) conv_dim: usize,
    pub(crate) cyclic_k_heads: bool,
    pub(crate) epsilon: f32,
}

impl Cuda {
    /// Computes RoPE `(sin, cos)` pairs for `count` arbitrary positions in one launch.
    pub(crate) fn run_batch_rotations(
        &self,
        freqs: &Buffer,
        positions: &Buffer,
        dst: &mut Buffer,
        pairs: usize,
        count: usize,
    ) -> Result<()> {
        require(count > 0 && pairs > 0 && dst.len() >= count * pairs * 2)?;
        let threads = dim(pairs.min(256));
        launch!(self, BatchRotations, [dim(count), 1, 1], threads;
            freqs.pointer(), positions.pointer(), dst.pointer(), dim(pairs), dim(count))
    }

    /// Writes `count` K/V token rows at arbitrary `(seq_id, pos)` into a paged arena.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_paged_kv_write(
        &self,
        arena: &mut PagedKvArena,
        k_in: &Buffer,
        v_in: &Buffer,
        seq_ids: &Buffer,
        positions: &Buffer,
        block_tables: &Buffer,
        max_blocks: usize,
        count: usize,
    ) -> Result<()> {
        let h = arena.heads;
        require(count > 0 && max_blocks > 0)?;
        let blocks = dim(count * h.kv);
        match &arena.storage {
            PagedKvStorage::F32 { k_arena, v_arena } => {
                launch!(self, PagedKvWriteF32, [blocks, 1, 1], 256;
                    k_in.pointer(), v_in.pointer(), k_arena.pointer(), v_arena.pointer(),
                    seq_ids.pointer(), positions.pointer(), block_tables.pointer(),
                    dim(max_blocks), dim(count), dim(h.kv), dim(h.width))
            }
            PagedKvStorage::F16 { k_arena, v_arena } => {
                launch!(self, PagedKvWriteF16, [blocks, 1, 1], 256;
                    k_in.pointer(), v_in.pointer(), k_arena.pointer(), v_arena.pointer(),
                    seq_ids.pointer(), positions.pointer(), block_tables.pointer(),
                    dim(max_blocks), dim(count), dim(h.kv), dim(h.width))
            }
            PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                launch!(self, PagedKvWriteQ8, [blocks, 1, 1], 256;
                    k_in.pointer(), v_in.pointer(),
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    seq_ids.pointer(), positions.pointer(), block_tables.pointer(),
                    dim(max_blocks), dim(count), dim(h.kv), dim(h.width))
            }
            PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                launch!(self, PagedKvWriteQ4, [blocks, 1, 1], 256;
                    k_in.pointer(), v_in.pointer(),
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    seq_ids.pointer(), positions.pointer(), block_tables.pointer(),
                    dim(max_blocks), dim(count), dim(h.kv), dim(h.width))
            }
        }
    }

    /// Fused gated Q/gate split + per-head RMSNorm + partial RoPE + paged F16 KV write.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_paged_gated_prep_qk(
        &self,
        arena: &mut PagedKvArena,
        q_and_gate: &Buffer,
        q_out: &mut Buffer,
        gate_out: &mut Buffer,
        k_in: &Buffer,
        v_in: &Buffer,
        q_norm: &Buffer,
        k_norm: &Buffer,
        rotations: &Buffer,
        seq_ids: &Buffer,
        positions: &Buffer,
        block_tables: &Buffer,
        max_blocks: usize,
        count: usize,
        rotary_dim: usize,
        epsilon: f32,
    ) -> Result<()> {
        let h = arena.heads;
        let PagedKvStorage::F16 { k_arena, v_arena } = &arena.storage else {
            return Err(crate::Error::unsupported(
                "paged gated prep requires F16 KV",
            ));
        };
        let blocks = dim(count * (h.query + h.kv));
        launch!(self, PagedGatedPrepQkF16, [blocks, 1, 1], 256;
            q_and_gate.pointer(), q_out.pointer(), gate_out.pointer(),
            k_in.pointer(), v_in.pointer(), q_norm.pointer(), k_norm.pointer(),
            rotations.pointer(), k_arena.pointer(), v_arena.pointer(),
            seq_ids.pointer(), positions.pointer(), block_tables.pointer(),
            dim(max_blocks), dim(count), dim(h.query), dim(h.kv),
            dim(h.width), dim(rotary_dim), epsilon)
    }

    /// Runs split-KV batched decode over `args.batch` independent sequences.
    /// Uses GQA-shared vectorized `num_splits` (up to 64) for `D = 256`, `GQA % 4 == 0`
    /// on `Q8_0` and `Q4_0` KV to eliminate 4x redundant DRAM KV reads.
    pub(crate) fn run_paged_decode(
        &self,
        arena: &PagedKvArena,
        mut args: PagedDecodeArgs<'_>,
    ) -> Result<()> {
        let h = arena.heads;
        let splits = args.num_splits.clamp(1, MAX_PAGED_DECODE_SPLITS);
        let win = dim(args.window.unwrap_or(0));
        let gate_ptr = args.gate.map_or(0, Buffer::pointer);
        if self.try_paged_decode_gqa_d128(arena, &mut args, splits, gate_ptr, win)? {
            return Ok(());
        }
        let use_gqa4_d256 = h.width == 256
            && h.query.is_multiple_of(4)
            && (h.query / h.kv).is_multiple_of(4)
            && matches!(
                arena.storage,
                PagedKvStorage::Q8 { .. } | PagedKvStorage::Q4 { .. }
            );
        let eff_splits = if use_gqa4_d256 { splits } else { 4 };
        let needed_partials = args.batch * h.query * eff_splits * (h.width + 2);
        require(
            args.batch > 0
                && args.max_blocks > 0
                && args.partials.len() >= needed_partials
                && args.output.len() >= args.batch * h.query_width(),
        )?;
        if use_gqa4_d256 {
            let grid = [dim(h.query / 4), dim(args.batch), dim(eff_splits)];
            match &arena.storage {
                PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    launch!(self, PagedAttnDecodeQ8Gqa4D256, grid, 256;
                        args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.partials.pointer(), args.seq_lens.pointer(),
                        args.block_tables.pointer(), dim(args.max_blocks),
                        dim(h.query), dim(h.kv), win, dim(eff_splits))?;
                }
                PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                    launch!(self, PagedAttnDecodeQ4Gqa4D256, grid, 256;
                        args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.partials.pointer(), args.seq_lens.pointer(),
                        args.block_tables.pointer(), dim(args.max_blocks),
                        dim(h.query), dim(h.kv), win, dim(eff_splits))?;
                }
                _ => unreachable!("checked above"),
            }
            return launch!(self, PagedAttnDecodeMergeSplits, [dim(h.query), dim(args.batch), 1], 256;
                args.partials.pointer(), gate_ptr, args.output.pointer(),
                dim(h.query), dim(h.width), args.gate_mode as u32, dim(eff_splits));
        }
        match &arena.storage {
            PagedKvStorage::F32 { k_arena, v_arena } => {
                launch!(self, PagedAttnDecodeF32, [dim(h.query), dim(args.batch), 4], 256;
                    args.q.pointer(), k_arena.pointer(), v_arena.pointer(),
                    args.partials.pointer(), args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), dim(h.width), win)?;
            }
            PagedKvStorage::F16 { k_arena, v_arena } => {
                launch!(self, PagedAttnDecodeF16, [dim(h.query), dim(args.batch), 4], 256;
                    args.q.pointer(), k_arena.pointer(), v_arena.pointer(),
                    args.partials.pointer(), args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), dim(h.width), win)?;
            }
            PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                launch!(self, PagedAttnDecodeQ8, [dim(h.query), dim(args.batch), 4], 256;
                    args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.partials.pointer(), args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), dim(h.width), win)?;
            }
            PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                launch!(self, PagedAttnDecodeQ4, [dim(h.query), dim(args.batch), 4], 256;
                    args.q.pointer(), k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.partials.pointer(), args.seq_lens.pointer(),
                    args.block_tables.pointer(), dim(args.max_blocks),
                    dim(h.query), dim(h.kv), dim(h.width), win)?;
            }
        }
        launch!(self, PagedAttnDecodeMerge, [dim(h.query), dim(args.batch), 1], 256;
            args.partials.pointer(), gate_ptr, args.output.pointer(),
            dim(h.query), dim(h.width), args.gate_mode as u32)
    }

    /// Runs in-place paged FlashAttention prefill over F16, Q8_0, or Q4_0 `args.block_table`.
    pub(crate) fn run_paged_prefill(
        &self,
        arena: &PagedKvArena,
        mut args: PagedPrefillArgs<'_>,
    ) -> Result<()> {
        let h = arena.heads;
        require(args.count > 0 && args.output.len() >= args.count * h.query_width())?;
        let gate_ptr = args.gate.map_or(0, Buffer::pointer);
        if self.try_paged_prefill_gqa_d128(arena, &mut args, gate_ptr)? {
            return Ok(());
        }
        let grid = [dim(h.query), dim(args.count.div_ceil(8)), 1];
        match &arena.storage {
            PagedKvStorage::F16 { k_arena, v_arena } => {
                launch!(self, PagedAttnPrefillF16, grid, 256;
                    args.q.pointer(), gate_ptr, k_arena.pointer(), v_arena.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), dim(h.width),
                    dim(args.window.unwrap_or(0)), args.gate_mode as u32)
            }
            PagedKvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                if self.is_balanced()
                    && args.count >= 2
                    && h.width == 256
                    && h.query.is_multiple_of(4)
                    && (h.query / h.kv).is_multiple_of(4)
                {
                    let gqa_grid = [dim(h.query / 4), dim(args.count.div_ceil(16)), 1];
                    return launch!(self, PagedAttnPrefillQ8Gqa4D256, gqa_grid, 512;
                        args.q.pointer(), gate_ptr,
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.output.pointer(), args.block_table.pointer(),
                        dim(args.start_pos), dim(args.count),
                        dim(h.query), dim(h.kv),
                        dim(args.window.unwrap_or(0)), args.gate_mode as u32);
                }
                if self.is_balanced()
                    && args.count >= 2
                    && h.width <= 256
                    && h.width.is_multiple_of(32)
                {
                    let tc_grid = [dim(h.query), dim(args.count.div_ceil(32)), 1];
                    return launch!(self, PagedAttnPrefillQ8Tc, tc_grid, 256;
                        args.q.pointer(), gate_ptr,
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.output.pointer(), args.block_table.pointer(),
                        dim(args.start_pos), dim(args.count),
                        dim(h.query), dim(h.kv), dim(h.width),
                        dim(args.window.unwrap_or(0)), args.gate_mode as u32);
                }
                launch!(self, PagedAttnPrefillQ8, grid, 256;
                    args.q.pointer(), gate_ptr,
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), dim(h.width),
                    dim(args.window.unwrap_or(0)), args.gate_mode as u32)
            }
            PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                if self.is_balanced()
                    && args.count >= 2
                    && h.width == 256
                    && h.query.is_multiple_of(4)
                    && (h.query / h.kv).is_multiple_of(4)
                {
                    let gqa_grid = [dim(h.query / 4), dim(args.count.div_ceil(16)), 1];
                    return launch!(self, PagedAttnPrefillQ4Gqa4D256, gqa_grid, 512;
                        args.q.pointer(), gate_ptr,
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.output.pointer(), args.block_table.pointer(),
                        dim(args.start_pos), dim(args.count),
                        dim(h.query), dim(h.kv),
                        dim(args.window.unwrap_or(0)), args.gate_mode as u32);
                }
                if self.is_balanced()
                    && args.count >= 2
                    && h.width <= 256
                    && h.width.is_multiple_of(32)
                {
                    let tc_grid = [dim(h.query), dim(args.count.div_ceil(32)), 1];
                    return launch!(self, PagedAttnPrefillQ4Tc, tc_grid, 256;
                        args.q.pointer(), gate_ptr,
                        k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                        args.output.pointer(), args.block_table.pointer(),
                        dim(args.start_pos), dim(args.count),
                        dim(h.query), dim(h.kv), dim(h.width),
                        dim(args.window.unwrap_or(0)), args.gate_mode as u32);
                }
                launch!(self, PagedAttnPrefillQ4, grid, 256;
                    args.q.pointer(), gate_ptr,
                    k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer(),
                    args.output.pointer(), args.block_table.pointer(),
                    dim(args.start_pos), dim(args.count),
                    dim(h.query), dim(h.kv), dim(h.width),
                    dim(args.window.unwrap_or(0)), args.gate_mode as u32)
            }
            PagedKvStorage::F32 { k_arena, v_arena } => launch!(
                self, PagedAttnPrefillF32, grid, 256;
                args.q.pointer(), gate_ptr, k_arena.pointer(), v_arena.pointer(),
                args.output.pointer(), args.block_table.pointer(), dim(args.start_pos),
                dim(args.count), dim(h.query), dim(h.kv), dim(h.width),
                dim(args.window.unwrap_or(0)), args.gate_mode as u32
            ),
        }
    }

    /// Runs batched 1-token Gated DeltaNet (`conv1d_silu` + recurrence) across `args.batch` sequences.
    pub(crate) fn run_deltanet_decode_batch(&self, args: DeltaNetBatchArgs<'_>) -> Result<()> {
        require(args.batch > 0 && args.kd <= 128 && args.vd <= 128)?;
        launch!(self, Conv1dSiluDecodeBatch, [dim(args.conv_dim.div_ceil(256)), dim(args.batch), 1], 256;
            args.conv_state_ptrs.pointer(), args.qkv_in.pointer(),
            args.conv_weight.pointer(), args.conv_scratch.pointer(),
            dim(args.batch), dim(args.conv_dim), dim(args.qkv_stride))?;
        let block = if args.kd == 128 && args.vd == 128 {
            512
        } else {
            128
        };
        launch!(self, DeltaNetDecodeBatch, [dim(args.num_v_heads), dim(args.batch), 1], block;
            args.h_state_ptrs.pointer(), args.conv_scratch.pointer(),
            args.z_in.pointer(), args.beta_in.pointer(), args.alpha_in.pointer(),
            args.ssm_a.pointer(), args.dt_bias.pointer(), args.norm_weight.pointer(),
            args.output.pointer(), dim(args.batch),
            dim(args.num_k_heads), dim(args.num_v_heads),
            dim(args.kd), dim(args.vd), dim(args.conv_dim),
            dim(args.z_stride), dim(args.z_offset),
            dim(args.beta_stride), dim(args.beta_offset),
            dim(args.alpha_stride), dim(args.alpha_offset),
            u32::from(args.cyclic_k_heads), args.epsilon, u32::from(self.is_balanced()))
    }
}
