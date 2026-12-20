//! Small-batch (`2 <= count <= 16`) CUDA balanced decode dispatch:
//! single weight read reused across up to 8 active tokens in registers with
//! full SM occupancy for Q4_K panels, Q8_0, Q6_K panels, Q5_K raw, BF16, F32.

use crate::{
    Result,
    cuda::{
        BalancedPacking, Cuda, Matrix,
        device::{
            buffer::Buffer,
            dispatch::{dim, launch},
        },
    },
    ops::WeightType,
};

impl Cuda {
    fn is_small_mmq_matrix(matrix: &Matrix, count: usize) -> bool {
        (matrix.kind == WeightType::Q4K && matrix.q4_panels)
            || (count >= 3
                && ((matrix.kind == WeightType::Q5K && matrix.columns.is_multiple_of(256))
                    || (matrix.kind == WeightType::Q6K && matrix.q6_panels)))
            || (count > 4
                && ((matrix.kind == WeightType::Q8_0 && matrix.columns.is_multiple_of(32))
                    || (matrix.kind == WeightType::Q6K
                        && !matrix.q6_panels
                        && matrix.columns.is_multiple_of(256))))
    }

    fn is_row_dp4a_matrix(matrix: &Matrix, count: usize) -> bool {
        (count <= 2
            && ((matrix.kind == WeightType::Q5K && matrix.columns.is_multiple_of(256))
                || (matrix.kind == WeightType::Q6K && matrix.q6_panels)))
            || (count <= 4
                && ((matrix.kind == WeightType::Q8_0 && matrix.columns.is_multiple_of(32))
                    || (matrix.kind == WeightType::Q6K
                        && !matrix.q6_panels
                        && matrix.columns.is_multiple_of(256))))
    }

    fn small_mmq_t8_threads(rows: usize, columns: usize) -> u32 {
        if rows <= 3072 && columns >= 1024 {
            256
        } else {
            128
        }
    }

    fn row_dp4a_threads(rows: usize, columns: usize) -> u32 {
        let blocks = columns / 32;
        if rows <= 256 && blocks >= 16 {
            512
        } else if rows <= 1024 && blocks >= 8 {
            256
        } else {
            128
        }
    }

    fn launch_small_mmq_with_scratch(
        &self,
        matrix: &Matrix,
        output: &mut Buffer,
        count: usize,
        scratch: &BalancedPacking,
    ) -> Result<()> {
        let blocks = dim(matrix.rows).div_ceil(16);
        let t8_threads = Self::small_mmq_t8_threads(matrix.rows, matrix.columns);
        match (matrix.kind, count <= 8) {
            (WeightType::Q4K, true) if matrix.q4_panels => {
                launch!(self, MmqSmallQ4KT8, [blocks, 1, 1], t8_threads;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q4K, false) if matrix.q4_panels => {
                launch!(self, MmqSmallQ4KT16, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q8_0, _) => {
                launch!(self, MmqSmallQ8_0, [blocks, 1, 1], 128;
                    matrix.data.pointer(), matrix.scale_pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q6K, true) if matrix.q6_panels => {
                launch!(self, MmqSmallQ6PanelT8, [blocks, 1, 1], t8_threads;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q6K, false) if matrix.q6_panels => {
                launch!(self, MmqSmallQ6PanelT16, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q5K, true) => {
                launch!(self, MmqSmallQ5KRawT8, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q5K, false) => {
                launch!(self, MmqSmallQ5KRawT16, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q6K, true) => {
                launch!(self, MmqSmallQ6KRawT8, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            (WeightType::Q6K, false) => {
                launch!(self, MmqSmallQ6KRawT16, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            _ => unreachable!("non-small-mmq matrix passed to launch_small_mmq_with_scratch"),
        }
    }

    fn launch_row_dp4a_with_scratch(
        &self,
        matrix: &Matrix,
        output: &mut Buffer,
        count: usize,
        scratch: &BalancedPacking,
    ) -> Result<()> {
        match matrix.kind {
            WeightType::Q8_0 => {
                let threads = Self::row_dp4a_threads(matrix.rows, matrix.columns);
                launch!(self, BatchDecodeQ8_0Dp4a, [dim(matrix.rows).div_ceil(16), 1, 1], threads;
                    matrix.data.pointer(), matrix.scale_pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            WeightType::Q6K if matrix.q6_panels => {
                let threads = Self::row_dp4a_threads(matrix.rows, matrix.columns);
                launch!(self, BatchDecodeQ6PanelDp4a, [dim(matrix.rows).div_ceil(16), 1, 1], threads;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            WeightType::Q5K => {
                let blocks = dim(matrix.rows).div_ceil(4);
                launch!(self, BatchDecodeQ5KDp4a, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            WeightType::Q6K => {
                let blocks = dim(matrix.rows).div_ceil(4);
                launch!(self, BatchDecodeQ6KRawDp4a, [blocks, 1, 1], 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            _ => unreachable!("non-row-dp4a matrix passed to launch_row_dp4a_with_scratch"),
        }
    }

    fn launch_small_bf16(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        if count <= 2 {
            return launch!(self, BatchDecodeBf16Vec4, [dim(matrix.rows).div_ceil(4), 1, 1], 128;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count));
        }
        if matrix.rows <= 256 {
            return launch!(self, BatchDecodeBf16SmallRows, [dim(matrix.rows), 1, 1], 128;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count));
        }
        if matrix.rows <= 3072 && matrix.columns >= 128 {
            let blocks = dim(matrix.rows).div_ceil(16);
            if count <= 8 {
                return launch!(self, MmWideBf16_16rT8, [blocks, 1, 1], 128;
                    matrix.data.pointer(), input.pointer(), output.pointer(),
                    dim(matrix.columns), dim(matrix.rows), dim(count));
            }
            return launch!(self, MmWideBf16_16rT16, [blocks, 1, 1], 128;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count));
        }
        if count > 8 && matrix.rows >= 16384 {
            return launch!(self, MmWideBf16_128T16, [dim(matrix.rows).div_ceil(128), 1, 1], 256;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count), 1u32);
        }
        if count > 8 && matrix.rows >= 4096 {
            return launch!(self, MmWideBf16_32T16, [dim(matrix.rows).div_ceil(32), 1, 1], 64;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count), 1u32);
        }
        let row_blocks = matrix.rows.div_ceil(64);
        let elems = count * matrix.rows;
        let max_sk = (matrix.columns / 64).max(1);
        let split_k = if let Some(scratch) = self.bf16_split_scratch.as_ref()
            && row_blocks < 64
            && max_sk >= 2
            && elems > 0
        {
            let budget = scratch.len() / elems;
            if budget >= 2 {
                128usize.div_ceil(row_blocks).min(8).min(budget).min(max_sk)
            } else {
                1
            }
        } else {
            1
        };
        let dst_ptr = if split_k > 1 {
            self.bf16_split_scratch
                .as_ref()
                .expect("split-K scratch")
                .pointer()
        } else {
            output.pointer()
        };
        if count <= 8 {
            launch!(self, MmWideBf16T8, [dim(row_blocks), dim(split_k), 1], 128;
                matrix.data.pointer(), input.pointer(), dst_ptr,
                dim(matrix.columns), dim(matrix.rows), dim(count), dim(split_k))?;
        } else {
            launch!(self, MmWideBf16T16, [dim(row_blocks), dim(split_k), 1], 128;
                matrix.data.pointer(), input.pointer(), dst_ptr,
                dim(matrix.columns), dim(matrix.rows), dim(count), dim(split_k))?;
        }
        if split_k > 1 {
            let items = if elems.is_multiple_of(4) {
                elems / 4
            } else {
                elems
            };
            launch!(self, ReduceSplitKF32, [dim(items).div_ceil(256), 1, 1], 256;
                dst_ptr, output.pointer(), dim(elems), dim(split_k))?;
        }
        Ok(())
    }

    fn launch_batch_vec_direct(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<bool> {
        let tok_blocks = dim(count).div_ceil(8);
        if matrix.kind == WeightType::Bf16 && matrix.columns.is_multiple_of(8) {
            self.launch_small_bf16(matrix, input, output, count)?;
            return Ok(true);
        }
        if matrix.kind == WeightType::F32 && matrix.columns.is_multiple_of(4) && matrix.rows <= 256
        {
            launch!(self, BatchDecodeF32Vec, [dim(matrix.rows), tok_blocks, 1], 256;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count))?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Dispatches fused Q4_K or BF16 gate + up + SwiGLU small-batch Tensor-Core
    /// decode (`2 <= count <= 16`).
    pub(in crate::cuda) fn balanced_batch_decode_gated(
        &self,
        gate_w: &Matrix,
        up_w: &Matrix,
        input: &Buffer,
        gate: &mut Buffer,
        count: usize,
    ) -> Result<bool> {
        if count > 16 || gate_w.columns != up_w.columns || gate_w.rows != up_w.rows {
            return Ok(false);
        }
        if count <= 4
            && gate_w.kind == WeightType::Q8_0
            && up_w.kind == WeightType::Q8_0
            && gate_w.columns.is_multiple_of(32)
        {
            let threads = Self::row_dp4a_threads(gate_w.rows, gate_w.columns);
            self.with_q8_1_row_packing(input, gate_w.columns, count, |scratch| {
                launch!(self, BatchDecodeQ8_0SwiGluDp4a, [dim(gate_w.rows).div_ceil(16), 1, 1], threads;
                    gate_w.data.pointer(), gate_w.scale_pointer(),
                    up_w.data.pointer(), up_w.scale_pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    gate.pointer(), dim(gate_w.columns), dim(gate_w.rows), dim(count))
            })?;
            return Ok(true);
        }
        if gate_w.q4_panels && up_w.q4_panels {
            self.with_q8_1_packing(input, gate_w.columns, count, |scratch| {
                if count <= 8 {
                    launch!(self, MmqSmallQ4KSwiGluT8, [dim(gate_w.rows).div_ceil(16), 1, 1], 128;
                        gate_w.data.pointer(), up_w.data.pointer(),
                        scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                        gate.pointer(), dim(gate_w.columns), dim(gate_w.rows), dim(count))
                } else {
                    launch!(self, MmqSmallQ4KSwiGluT16, [dim(gate_w.rows).div_ceil(16), 1, 1], 128;
                        gate_w.data.pointer(), up_w.data.pointer(),
                        scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                        gate.pointer(), dim(gate_w.columns), dim(gate_w.rows), dim(count))
                }
            })?;
            return Ok(true);
        }
        if gate_w.kind == WeightType::Bf16
            && up_w.kind == WeightType::Bf16
            && gate_w.columns.is_multiple_of(8)
        {
            if count <= 2 {
                launch!(self, BatchDecodeBf16SwiGlu4, [dim(gate_w.rows).div_ceil(4), 1, 1], 128;
                    gate_w.data.pointer(), up_w.data.pointer(), input.pointer(), gate.pointer(),
                    dim(gate_w.columns), dim(gate_w.rows), dim(count))?;
            } else if count <= 8 {
                let blocks = dim(gate_w.rows).div_ceil(64);
                launch!(self, MmWideBf16SwiGluT8, [blocks, 1, 1], 128;
                    gate_w.data.pointer(), up_w.data.pointer(), input.pointer(), gate.pointer(),
                    dim(gate_w.columns), dim(gate_w.rows), dim(count))?;
            } else {
                let blocks = dim(gate_w.rows).div_ceil(64);
                launch!(self, MmWideBf16SwiGluT16, [blocks, 1, 1], 128;
                    gate_w.data.pointer(), up_w.data.pointer(), input.pointer(), gate.pointer(),
                    dim(gate_w.columns), dim(gate_w.rows), dim(count))?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Dispatches small-batch (`2 <= count <= 16`) single-read decode GEMM.
    pub(in crate::cuda) fn balanced_batch_decode_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<bool> {
        if Self::is_row_dp4a_matrix(matrix, count) {
            self.with_q8_1_row_packing(input, matrix.columns, count, |scratch| {
                self.launch_row_dp4a_with_scratch(matrix, output, count, scratch)
            })?;
            return Ok(true);
        }
        if Self::is_small_mmq_matrix(matrix, count) {
            self.with_q8_1_packing(input, matrix.columns, count, |scratch| {
                self.launch_small_mmq_with_scratch(matrix, output, count, scratch)
            })?;
            return Ok(true);
        }
        self.launch_batch_vec_direct(matrix, input, output, count)
    }

    /// Dispatches a grouped small-batch (`2 <= count <= 16`) projection sharing
    /// one Q8_1 packing pass across all compatible matrices.
    pub(in crate::cuda) fn balanced_batch_decode_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        let columns = matrices[0].columns;
        let all_bf16 = matrices.iter().all(|m| {
            m.kind == WeightType::Bf16 && m.columns == columns && columns.is_multiple_of(8)
        });
        if all_bf16 {
            for (matrix, output) in matrices.into_iter().zip(outputs) {
                self.launch_small_bf16(matrix, input, output, count)?;
            }
            return Ok(());
        }
        let any_row = matrices
            .iter()
            .any(|m| m.columns == columns && Self::is_row_dp4a_matrix(m, count));
        let any_mmq = matrices
            .iter()
            .any(|m| m.columns == columns && Self::is_small_mmq_matrix(m, count));
        if any_row && !any_mmq {
            return self.with_q8_1_row_packing(input, columns, count, |row_scratch| {
                for (matrix, output) in matrices.into_iter().zip(outputs) {
                    if matrix.columns == columns && Self::is_row_dp4a_matrix(matrix, count) {
                        self.launch_row_dp4a_with_scratch(matrix, output, count, row_scratch)?;
                    } else if !self.launch_batch_vec_direct(matrix, input, output, count)?
                        && (count < 8
                            || !self.balanced_project_matrix(matrix, input, output, count)?)
                    {
                        self.project_matrix(matrix, input, output, count)?;
                    }
                }
                Ok(())
            });
        }
        if any_mmq {
            self.with_q8_1_packing(input, columns, count, |scratch| {
                for (matrix, output) in matrices.into_iter().zip(outputs) {
                    if matrix.columns == columns && Self::is_small_mmq_matrix(matrix, count) {
                        self.launch_small_mmq_with_scratch(matrix, output, count, scratch)?;
                    } else if Self::is_row_dp4a_matrix(matrix, count) {
                        self.with_q8_1_row_packing(input, matrix.columns, count, |row_scratch| {
                            self.launch_row_dp4a_with_scratch(matrix, output, count, row_scratch)
                        })?;
                    } else if !self.launch_batch_vec_direct(matrix, input, output, count)?
                        && (count < 8
                            || !self.balanced_project_matrix(matrix, input, output, count)?)
                    {
                        self.project_matrix(matrix, input, output, count)?;
                    }
                }
                Ok(())
            })
        } else {
            for (matrix, output) in matrices.into_iter().zip(outputs) {
                if !self.balanced_batch_decode_matrix(matrix, input, output, count)?
                    && (count < 8 || !self.balanced_project_matrix(matrix, input, output, count)?)
                {
                    self.project_matrix(matrix, input, output, count)?;
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
