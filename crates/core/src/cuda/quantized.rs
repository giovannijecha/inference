//! Opt-in dynamically quantized Q8_0 projections; sequence state stays F32.

use super::{
    Cuda, Matrix, Packing, QuantPacking,
    buffer::Buffer,
    dispatch::{dim, launch},
};
use crate::{Error, Result};

impl Cuda {
    fn cohort_split_k(columns: usize, rows: usize) -> bool {
        columns >= 1024 && rows <= 8192
    }

    fn quantized_cohort_packed(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
        [digits, scales, flags]: [u64; 3],
    ) -> Result<()> {
        let rows = dim(matrix.rows);
        let columns = dim(matrix.columns);
        let grid = [rows.div_ceil(16), 1, 1];
        if Self::cohort_split_k(matrix.columns, matrix.rows) {
            launch!(self, CohortQuantizedSplitK, grid, 128;
                matrix.data.pointer(), input.pointer(), digits, scales, flags,
                output.pointer(), columns, rows, dim(count))
        } else {
            launch!(self, BatchQuantized, grid, 32;
                matrix.data.pointer(), input.pointer(), digits, scales, flags,
                output.pointer(), columns, rows, dim(count))
        }
    }

    pub(super) fn quantized_cohort_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        self.with_quantized(input, matrix.columns, count, |encoding| {
            self.quantized_cohort_packed(matrix, input, output, count, encoding)
        })
    }

    pub(super) fn quantized_cohort_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        if N == 0 {
            return Ok(());
        }
        self.with_quantized(input, matrices[0].columns, count, |encoding| {
            if N == 4
                && matrices
                    .iter()
                    .all(|m| Self::cohort_split_k(m.columns, m.rows))
            {
                let [digits, scales, flags] = encoding;
                let weights = matrices.map(|matrix| matrix.data.pointer());
                let rows = matrices.map(|matrix| dim(matrix.rows));
                let targets = outputs.map(|output| output.pointer());
                let blocks = rows.iter().map(|&rows| rows.div_ceil(16)).sum();
                return launch!(self, CohortQuantizedGroup4SplitK, [blocks, 1, 1], 128;
                    weights[0], weights[1], weights[2], weights[3], input.pointer(),
                    digits, scales, flags, targets[0], targets[1], targets[2], targets[3],
                    dim(matrices[0].columns), rows[0], rows[1], rows[2], rows[3], dim(count));
            }
            for (matrix, output) in matrices.into_iter().zip(outputs) {
                self.quantized_cohort_packed(matrix, input, output, count, encoding)?;
            }
            Ok(())
        })
    }

    pub(super) fn quantized_cohort_gated(
        &self,
        gate: &Matrix,
        up: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        output.set_producer_encoded(false);
        self.with_quantized(input, gate.columns, count, |[digits, scales, flags]| {
            let rows = dim(gate.rows);
            let columns = dim(gate.columns);
            let grid = [rows.div_ceil(16), 1, 1];
            if Self::cohort_split_k(gate.columns, gate.rows) {
                launch!(self, CohortQuantizedSwiGluSplitK, grid, 128;
                    gate.data.pointer(), up.data.pointer(), input.pointer(), digits,
                    scales, flags, output.pointer(), columns, rows, dim(count))
            } else {
                launch!(self, BatchQuantizedSwiGlu, grid, 32;
                    gate.data.pointer(), up.data.pointer(), input.pointer(), digits,
                    scales, flags, output.pointer(), columns, rows, dim(count))
            }
        })
    }

    fn with_quantized(
        &self,
        input: &Buffer,
        columns: usize,
        count: usize,
        consume: impl FnOnce([u64; 3]) -> Result<()>,
    ) -> Result<()> {
        let planes = self.quant_planes();
        let prepare = |[digits, scales, flags]: [u64; 3]| {
            let tokens = if count == 1 {
                1
            } else {
                count.next_multiple_of(8)
            };
            if count >= 64 {
                let threads = if columns >= 4096 { 512 } else { 256 };
                return launch!(self, PackQuantizedTokens, [dim(tokens), 1, 1], threads;
                    input.pointer(), digits, scales, flags, dim(columns), dim(count));
            }
            let items = tokens * (columns / 32);
            launch!(self, PackQuantized, [dim(items).div_ceil(4), 1, 1], 128;
                input.pointer(), digits, scales, flags, dim(columns), dim(count))
        };
        if count == 1 {
            let encoding = input.quant_encoding(columns, planes).ok_or_else(|| {
                Error::device("quantized decode requires workspace-owned vector encoding")
            })?;
            if !input.producer_encoded() {
                prepare(encoding)?;
            }
            return consume(encoding);
        }
        if let Some(encoding) = input.quant_batch_storage(columns, count, planes) {
            if !input.producer_encoded() || !count.is_multiple_of(8) {
                prepare(encoding)?;
            }
            return consume(encoding);
        }
        if self.context.capturing() {
            return Err(Error::device(
                "captured Q16 batch requires workspace-owned encoding",
            ));
        }
        // Default-stream ordering and the lock protect batch encoding until
        // all its consumers are enqueued; graphs use per-session space.
        let capacity = count.next_multiple_of(8) * columns;
        let mut packing = self
            .packing
            .lock()
            .map_err(|_| Error::device("CUDA quantized packing lock"))?;
        if !matches!(packing.as_ref(), Some(Packing::Quantized(scratch)) if scratch.capacity >= capacity)
        {
            drop(packing.take());
            let groups = capacity / 32;
            *packing = Some(Packing::Quantized(QuantPacking {
                capacity,
                digits: Buffer::new(&self.context, capacity * planes, false)?,
                scales: self.allocate(groups, false)?,
                // One aggregate flag per token fits in a second plane even
                // for the minimum matrix width of 32 values.
                flags: self.allocate(groups * 2, false)?,
            }));
        }
        let Some(Packing::Quantized(scratch)) = packing.as_ref() else {
            unreachable!("quantized packing")
        };
        let encoding = [
            scratch.digits.pointer(),
            scratch.scales.pointer(),
            scratch.flags.pointer(),
        ];
        prepare(encoding)?;
        consume(encoding)
    }

    fn quantized_packed(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
        [digits, scales, flags]: [u64; 3],
    ) -> Result<()> {
        let rows = dim(matrix.rows);
        let columns = dim(matrix.columns);
        if count == 1 {
            let threads = if columns >= 4096 && rows <= 4096 {
                512
            } else {
                256
            };
            launch!(self, ProjectQuantized, [rows.div_ceil(16), 1, 1], threads;
                matrix.data.pointer(), input.pointer(), digits, scales, flags,
                output.pointer(), columns, rows)
        } else {
            let threads = if count <= 32 { 128 } else { 256 };
            let grid = [rows.div_ceil(16), dim(count).div_ceil(threads / 4), 1];
            if rows.is_multiple_of(16) && count == 32 {
                launch!(self, BatchQuantizedSplitK, [rows / 16, 1, 1], 256;
                    matrix.data.pointer(), matrix.scale_pointer(), input.pointer(), digits, scales, flags,
                    output.pointer(), columns, rows, dim(count))
            } else if rows.is_multiple_of(32) && count.is_multiple_of(64) {
                // Wide output and long K shapes prefer different warp counts
                // on the measured device; all launches cover complete tiles.
                let threads = if count >= 256 && columns <= 2048 && rows >= 4096 {
                    64
                } else if columns >= 4096 && rows <= 4096 && count.is_multiple_of(96) {
                    192
                } else {
                    128
                };
                launch!(self, BatchQuantizedTiled32, [rows / 32, dim(count) / (threads / 2), 1], threads;
                    matrix.data.pointer(), matrix.scale_pointer(), input.pointer(), digits, scales, flags,
                    output.pointer(), columns, rows, dim(count))
            } else if rows.is_multiple_of(16) && count.is_multiple_of(64) {
                launch!(self, BatchQuantizedTiled16, [rows / 16, dim(count / 64), 1], 128;
                    matrix.data.pointer(), matrix.scale_pointer(), input.pointer(), digits, scales, flags,
                    output.pointer(), columns, rows, dim(count))
            } else if rows.is_multiple_of(16) && dim(count).is_multiple_of(threads / 4) {
                launch!(self, BatchQuantizedFull, grid, threads;
                    matrix.data.pointer(), matrix.scale_pointer(), input.pointer(), digits, scales, flags,
                    output.pointer(), columns, rows, dim(count))
            } else {
                launch!(self, BatchQuantized, grid, threads;
                    matrix.data.pointer(), input.pointer(), digits, scales, flags,
                    output.pointer(), columns, rows, dim(count))
            }
        }
    }

    pub(super) fn quantized_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        self.with_quantized(input, matrix.columns, count, |encoding| {
            self.quantized_packed(matrix, input, output, count, encoding)
        })
    }

    pub(super) fn quantized_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        let columns = matrices[0].columns;
        self.with_quantized(input, columns, count, |encoding| {
            if count == 1 && N == 4 {
                let [digits, scales, flags] = encoding;
                let w = matrices.map(|m| m.data.pointer());
                let r = matrices.map(|m| dim(m.rows));
                let y = outputs.map(|output| output.pointer());
                let blocks = r.iter().map(|&rows| rows.div_ceil(16)).sum();
                launch!(self, ProjectQuantizedGroup4, [blocks, 1, 1], 256;
                    w[0], w[1], w[2], w[3], input.pointer(), digits, scales, flags,
                    y[0], y[1], y[2], y[3], dim(columns), r[0], r[1], r[2], r[3])
            } else {
                for (matrix, output) in matrices.into_iter().zip(outputs) {
                    self.quantized_packed(matrix, input, output, count, encoding)?;
                }
                Ok(())
            }
        })
    }

    pub(super) fn quantized_gated(
        &self,
        gate: &Matrix,
        up: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        output.set_producer_encoded(false);
        let rows = dim(gate.rows);
        let columns = dim(gate.columns);
        self.with_quantized(input, gate.columns, count, |[digits, scales, flags]| {
            if count == 1 {
                if rows.is_multiple_of(32)
                    && let Some([out_digits, out_scales, out_flags]) = output.quant_encoding(gate.rows, self.quant_planes())
                {
                    if columns >= 1024 && rows >= 4096 {
                        launch!(self, ProjectQuantizedGatePartition, [rows / 32, 1, 1], 256;
                            gate.data.pointer(), up.data.pointer(), input.pointer(), digits, scales, flags,
                            output.pointer(), out_digits, out_scales, out_flags, columns, rows)?;
                    } else {
                        launch!(self, ProjectQuantizedSwiGluEncoded, [rows / 32, 1, 1], 256;
                            gate.data.pointer(), up.data.pointer(), input.pointer(), digits, scales, flags,
                            output.pointer(), out_digits, out_scales, out_flags, columns, rows)?;
                    }
                    output.set_producer_encoded(true);
                    Ok(())
                } else {
                    launch!(self, ProjectQuantizedSwiGlu, [rows.div_ceil(16), 1, 1], 256;
                        gate.data.pointer(), up.data.pointer(), input.pointer(), digits, scales, flags,
                        output.pointer(), columns, rows)
                }
            } else {
                let threads = if count <= 32 { 128 } else { 256 };
                let grid = [rows.div_ceil(16), dim(count).div_ceil(threads / 4), 1];
                if rows.is_multiple_of(16) && count == 32 {
                    launch!(self, BatchQuantizedSwiGluSplitK, [rows / 16, 1, 1], 256;
                        gate.data.pointer(), up.data.pointer(), gate.scale_pointer(), up.scale_pointer(), input.pointer(), digits, scales, flags,
                        output.pointer(), columns, rows, dim(count))
                } else if rows.is_multiple_of(16) && count.is_multiple_of(64) {
                    launch!(self, BatchQuantizedSwiGluTiled, [rows / 16, dim(count / 64), 1], 128;
                        gate.data.pointer(), up.data.pointer(), gate.scale_pointer(), up.scale_pointer(), input.pointer(), digits, scales, flags,
                        output.pointer(), columns, rows, dim(count))
                } else if rows.is_multiple_of(16) && dim(count).is_multiple_of(threads / 4) {
                    launch!(self, BatchQuantizedSwiGluFull, grid, threads;
                        gate.data.pointer(), up.data.pointer(), gate.scale_pointer(), up.scale_pointer(), input.pointer(), digits, scales, flags,
                        output.pointer(), columns, rows, dim(count))
                } else {
                    launch!(self, BatchQuantizedSwiGlu, grid, threads;
                        gate.data.pointer(), up.data.pointer(), input.pointer(), digits, scales, flags,
                        output.pointer(), columns, rows, dim(count))
                }
            }
        })
    }
}
