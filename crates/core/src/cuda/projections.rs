//! Matrices, shared input preparation and projection dispatch on CUDA.

use super::{
    ActivationPacking, Cuda, Matrix, Packing,
    buffer::Buffer,
    dispatch::{dim, launch, require},
};
use crate::{
    Error, Result,
    ops::{Ops, WeightType},
};

impl Cuda {
    fn with_packing(
        &self,
        input: &Buffer,
        columns: usize,
        count: usize,
        consume: impl FnOnce(&ActivationPacking) -> Result<()>,
    ) -> Result<()> {
        let capacity = count.next_multiple_of(8) * columns;
        // Scratch belongs to the model's ordered default stream. A single
        // lock covers preparation and all dependent projections; separate
        // sessions cannot interleave a preparation with its consumers.
        let mut packing = self
            .packing
            .lock()
            .map_err(|_| Error::device("CUDA packing lock"))?;
        if !matches!(packing.as_ref(), Some(Packing::Strict(scratch)) if scratch.capacity >= capacity)
        {
            // Ordered default-stream consumers finish before cuda frees the
            // previous scratch, so a wider tile need not retain both arenas.
            drop(packing.take());
            let groups = capacity / 32;
            *packing = Some(Packing::Strict(ActivationPacking {
                capacity,
                digits: Buffer::new(&self.context, capacity * 5, false)?,
                scales: self.allocate(groups, false)?,
                residuals: self.allocate(capacity, false)?,
                flags: self.allocate(groups, false)?,
            }));
        }
        let Some(Packing::Strict(scratch)) = packing.as_ref() else {
            unreachable!("strict activation scratch")
        };
        let tiles = count.div_ceil(8) * (columns / 32);
        launch!(self, PackActivations, [dim(tiles).div_ceil(8), 1, 1], 256;
            input.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
            scratch.residuals.pointer(), scratch.flags.pointer(), dim(columns), dim(count))?;
        consume(scratch)
    }

    fn packed_projection(
        &self,
        matrix: &Matrix,
        output: &mut Buffer,
        count: usize,
        scratch: &ActivationPacking,
    ) -> Result<()> {
        let threads = if count <= 32 { 128 } else { 256 };
        let rows = dim(matrix.rows);
        let tokens = dim(count);
        let grid = [rows.div_ceil(16), tokens.div_ceil(threads / 4), 1];
        let split = tokens.is_multiple_of(32)
            && (tokens == 32 || matrix.columns >= 4096 || !tokens.is_multiple_of(threads / 4));
        if rows.is_multiple_of(16) && split {
            self.with_raw_scales([matrix], |[scales]| {
                launch!(self, BatchQ8Int8SplitK, [rows / 16, tokens / 32, 1], 256;
                    matrix.data.pointer(), scales, scratch.digits.pointer(), scratch.scales.pointer(),
                    scratch.residuals.pointer(), scratch.flags.pointer(), output.pointer(),
                    dim(matrix.columns), rows, tokens)
            })
        } else if rows.is_multiple_of(16) && tokens.is_multiple_of(threads / 4) {
            self.with_raw_scales([matrix], |[scales]| {
                launch!(self, BatchQ8Int8Full, grid, threads;
                    matrix.data.pointer(), scales, scratch.digits.pointer(), scratch.scales.pointer(),
                    scratch.residuals.pointer(), scratch.flags.pointer(), output.pointer(),
                    dim(matrix.columns), rows, tokens)
            })
        } else {
            launch!(self, BatchQ8Int8, grid, threads;
                matrix.data.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                scratch.residuals.pointer(), scratch.flags.pointer(), output.pointer(),
                dim(matrix.columns), rows, tokens)
        }
    }

    pub(super) fn project_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        check_shape(matrix, input, output, count)?;
        if matrix.kind == WeightType::Q8_0 && self.quant_planes() != 0 {
            return self.quantized_matrix(matrix, input, output, count);
        }
        let w = matrix.data.pointer();
        let x = input.pointer();
        let y = output.pointer();
        let columns = dim(matrix.columns);
        let rows = dim(matrix.rows);
        match (matrix.kind, count) {
            (WeightType::Q8_0, 1) => {
                launch!(self, ProjectQ8, [rows.div_ceil(16), 1, 1], 256; w, x, y, columns, rows)
            }
            (WeightType::F32, 1) => {
                launch!(self, ProjectF32, [rows.div_ceil(4), 1, 1], 128; w, x, y, columns, rows)
            }
            (WeightType::Q8_0, 2..=7) => {
                launch!(self, BatchQ8, [rows.div_ceil(32), dim(count).div_ceil(32), 1], 256;
                    w, x, y, columns, rows, dim(count))
            }
            (WeightType::Q8_0, _) => self.with_packing(input, matrix.columns, count, |scratch| {
                self.packed_projection(matrix, output, count, scratch)
            }),
            (WeightType::F32, _) => {
                launch!(self, BatchF32, [rows.div_ceil(32), dim(count).div_ceil(32), 1], 256;
                    w, x, y, columns, rows, dim(count))
            }
        }
    }

    pub(super) fn project_grouped<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        if N == 0 {
            return Ok(());
        }
        for (&matrix, output) in matrices.iter().zip(&outputs) {
            check_shape(matrix, input, output, count)?;
        }
        let columns = matrices[0].columns;
        let compatible = matrices
            .iter()
            .all(|m| m.kind == WeightType::Q8_0 && m.columns == columns);
        if compatible && self.quant_planes() != 0 {
            self.quantized_group(matrices, input, outputs, count)
        } else if compatible && count >= 8 {
            self.with_packing(input, columns, count, |scratch| {
                for (matrix, output) in matrices.into_iter().zip(outputs) {
                    self.packed_projection(matrix, output, count, scratch)?;
                }
                Ok(())
            })
        } else if compatible && count == 1 && N == 4 {
            let w = matrices.map(|m| m.data.pointer());
            let r = matrices.map(|m| dim(m.rows));
            let y = outputs.map(|output| output.pointer());
            let blocks = r.iter().map(|&rows| rows.div_ceil(16)).sum();
            launch!(self, ProjectQ8Group4, [blocks, 1, 1], 256;
                w[0], w[1], w[2], w[3], input.pointer(), y[0], y[1], y[2], y[3],
                dim(columns), r[0], r[1], r[2], r[3])
        } else {
            for (matrix, output) in matrices.into_iter().zip(outputs) {
                self.project_matrix(matrix, input, output, count)?;
            }
            Ok(())
        }
    }

    pub(super) fn project_gated(
        &self,
        matrices: [&Matrix; 2],
        input: &Buffer,
        gate: &mut Buffer,
        up: &mut Buffer,
        count: usize,
        len: usize,
    ) -> Result<()> {
        let [g, u] = matrices;
        gate.set_producer_encoded(false);
        check_shape(g, input, gate, count)?;
        require(
            g.rows == u.rows
                && len == count * g.rows
                && input.len() >= count * u.columns
                && up.len() >= u.rows,
        )?;
        let threads = if count <= 32 { 128 } else { 256 };
        let compatible =
            g.kind == WeightType::Q8_0 && u.kind == WeightType::Q8_0 && g.columns == u.columns;
        if compatible && self.quant_planes() != 0 {
            return self.quantized_gated(g, u, input, gate, count);
        }
        let split = count.is_multiple_of(32)
            && (count == 32 || g.columns >= 4096 || !count.is_multiple_of(threads / 4));
        if compatible && g.rows.is_multiple_of(16) && split {
            return self.with_packing(input, g.columns, count, |scratch| {
                self.with_raw_scales([g, u], |[gs, us]| {
                    launch!(self, BatchQ8Int8SwiGluSplitK, [dim(g.rows / 16), dim(count / 32), 1], 256;
                        g.data.pointer(), u.data.pointer(), gs, us, scratch.digits.pointer(), scratch.scales.pointer(),
                        scratch.residuals.pointer(), scratch.flags.pointer(), gate.pointer(),
                        dim(g.columns), dim(g.rows), dim(count))
                })
            });
        }
        if compatible && g.rows.is_multiple_of(16) && count.is_multiple_of(threads / 4) {
            return self.with_packing(input, g.columns, count, |scratch| {
                self.with_raw_scales([g, u], |[gs, us]| {
                    launch!(self, BatchQ8Int8SwiGlu, [dim(g.rows / 16), dim(count / (threads / 4)), 1], dim(threads);
                        g.data.pointer(), u.data.pointer(), gs, us, scratch.digits.pointer(), scratch.scales.pointer(),
                        scratch.residuals.pointer(), scratch.flags.pointer(), gate.pointer(),
                        dim(g.columns), dim(g.rows), dim(count))
                })
            });
        }
        if count == 1
            && g.kind == WeightType::Q8_0
            && u.kind == WeightType::Q8_0
            && g.columns == u.columns
        {
            launch!(self, ProjectSwiGluQ8, [dim(g.rows).div_ceil(16), 1, 1], 256;
                g.data.pointer(), u.data.pointer(), input.pointer(), gate.pointer(),
                dim(g.columns), dim(g.rows))
        } else {
            let capacity = up.len() / u.rows;
            if capacity >= count {
                self.project_grouped(matrices, input, [&mut *gate, &mut *up], count)?;
                self.swiglu(gate, up, len)
            } else {
                // The arena's bounded panel holds 32 tokens. Keep every
                // view aligned; tail tokens use the ordinary device paths.
                let chunk = capacity / 4 * 4;
                require(chunk > 0 && g.columns == u.columns)?;
                for offset in (0..count).step_by(chunk) {
                    let n = (count - offset).min(chunk);
                    let source = input.view(offset * g.columns, n * g.columns)?;
                    let mut result = gate.view(offset * g.rows, n * g.rows)?;
                    self.project_grouped(matrices, &source, [&mut result, &mut *up], n)?;
                    self.swiglu(&mut result, up, n * g.rows)?;
                }
                Ok(())
            }
        }
    }
}

fn check_shape(matrix: &Matrix, input: &Buffer, output: &Buffer, count: usize) -> Result<()> {
    require(
        count > 0 && input.len() >= count * matrix.columns && output.len() >= count * matrix.rows,
    )
}
