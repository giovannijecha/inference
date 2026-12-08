//! Matrices, shared input preparation and projection dispatch on CUDA.

#[cfg(test)]
mod packing_tests;
#[cfg(test)]
pub(super) mod q4_affine;
#[cfg(test)]
mod q4_mma_tests;

use super::context::Kernel;
#[cfg(test)]
use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(test)]
static ENCODED_DIAGNOSTIC_SUM: AtomicU8 = AtomicU8::new(0);
#[cfg(test)]
static ENCODED_DIAGNOSTIC_ROLES: AtomicU8 = AtomicU8::new(0xff);

#[cfg(test)]
pub(super) fn encoded_test_selection() -> (u8, u8) {
    (
        ENCODED_DIAGNOSTIC_SUM.load(Ordering::Relaxed),
        ENCODED_DIAGNOSTIC_ROLES.load(Ordering::Relaxed),
    )
}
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
    #[cfg(test)]
    pub(crate) fn set_encoded_diagnostic_sum(mode: u8, roles: u8) {
        assert!(mode <= 5);
        ENCODED_DIAGNOSTIC_SUM.store(mode, Ordering::Relaxed);
        ENCODED_DIAGNOSTIC_ROLES.store(roles, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn project_encoded_diagnostic(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        serial: bool,
    ) -> Result<()> {
        check_shape(matrix, input, output, 1)?;
        let encoding = encoded_kind(matrix)?;
        let kernel = if serial {
            Kernel::ProjectEncodedSerial
        } else {
            Kernel::ProjectEncodedBlockOrdered
        };
        launch!(self, (kernel), [dim(matrix.rows).div_ceil(4), 1, 1], 128;
            matrix.data.pointer(), input.pointer(), output.pointer(),
            dim(matrix.columns), dim(matrix.rows), encoding)
    }

    /// Small routed cohorts can keep single-token accumulation order while
    /// consuming multiple independent rows in the same grid.
    pub(crate) fn project_small_rows(
        &self,
        m: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        check_shape(m, input, output, count)?;
        let w = m.data.pointer();
        let x = input.pointer();
        let y = output.pointer();
        let columns = dim(m.columns);
        let rows = dim(m.rows);
        match m.kind {
            WeightType::Q8_0 => {
                launch!(self, ProjectQ8, [rows.div_ceil(16),dim(count),1],256; w,x,y,columns,rows)
            }
            WeightType::F32 => {
                launch!(self, ProjectF32, [rows.div_ceil(4),dim(count),1],128; w,x,y,columns,rows)
            }
            _ => self.project_matrix(m, input, output, count),
        }
    }

    pub(super) fn with_packing(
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
                #[cfg(test)]
                q4_sums: self.allocate(groups, false)?,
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
        if rows >= 1024 && rows.is_multiple_of(32) && tokens >= 128 && tokens.is_multiple_of(64) {
            let (kernel, height) = if split {
                (Kernel::BatchQ8Int8WideSplit, 32)
            } else {
                (Kernel::BatchQ8Int8Wide, 64)
            };
            launch!(self, (kernel), [rows / 32, tokens / height, 1], 256;
                matrix.data.pointer(), matrix.scale_pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                scratch.residuals.pointer(), scratch.flags.pointer(), output.pointer(), dim(matrix.columns), rows)
        } else if rows.is_multiple_of(16) && split {
            launch!(self, BatchQ8Int8SplitK, [rows / 16, tokens / 32, 1], 256;
                matrix.data.pointer(), matrix.scale_pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                scratch.residuals.pointer(), scratch.flags.pointer(), output.pointer(),
                dim(matrix.columns), rows, tokens)
        } else if rows.is_multiple_of(16) && tokens.is_multiple_of(threads / 4) {
            launch!(self, BatchQ8Int8Full, grid, threads;
                matrix.data.pointer(), matrix.scale_pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                scratch.residuals.pointer(), scratch.flags.pointer(), output.pointer(),
                dim(matrix.columns), rows, tokens)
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
        #[cfg(test)]
        if q4_affine::selected(matrix, count) {
            return self.q4_affine_projection(matrix, input, output, count, None);
        }
        #[cfg(test)]
        {
            let (mode, roles) = encoded_test_selection();
            if mode >= 2
                && roles & 64 != 0
                && matrix.kind == WeightType::F32
                && (matrix.columns, matrix.rows) == (2304, 64)
            {
                if mode == 5 {
                    return launch!(self, ProjectOrderedRows4, [dim(matrix.rows).div_ceil(128),dim(count.div_ceil(4)),1],128;
                        matrix.data.pointer(), input.pointer(), output.pointer(), dim(matrix.columns), dim(matrix.rows), 0u32, dim(count));
                }
                if mode == 4 && matrix.columns.is_multiple_of(32) {
                    return launch!(self, ProjectF32OrderedWarp, [dim(matrix.rows).div_ceil(4),dim(count),1],128;
                        matrix.data.pointer(), input.pointer(), output.pointer(), dim(matrix.columns), dim(matrix.rows));
                }
                return launch!(self, ProjectF32Serial, [dim(matrix.rows).div_ceil(128),dim(count),1],128;
                    matrix.data.pointer(), input.pointer(), output.pointer(),
                    dim(matrix.columns), dim(matrix.rows));
            }
            if mode >= 2 && roles & 32 != 0 && matrix.kind == WeightType::Q8_0 {
                if mode == 5 {
                    return launch!(self, ProjectOrderedRows4, [dim(matrix.rows).div_ceil(128),dim(count.div_ceil(4)),1],128;
                        matrix.data.pointer(), input.pointer(), output.pointer(), dim(matrix.columns), dim(matrix.rows), 8u32, dim(count));
                }
                return launch!(self, ProjectQ8Scalar, [dim(matrix.rows).div_ceil(128),dim(count),1],128;
                    matrix.data.pointer(), input.pointer(), output.pointer(),
                    dim(matrix.columns), dim(matrix.rows));
            }
        }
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
            (_, _) => {
                let encoding = encoded_kind(matrix)?;
                #[cfg(test)]
                {
                    let role = match (matrix.columns, matrix.rows) {
                        (_, 98_304) => 1,
                        (4096, 2304) => 2,
                        (2304, 4096 | 512) => 4,
                        _ => 8,
                    };
                    let mode = if ENCODED_DIAGNOSTIC_ROLES.load(Ordering::Relaxed) & role != 0 {
                        ENCODED_DIAGNOSTIC_SUM.load(Ordering::Relaxed)
                    } else {
                        0
                    };
                    let mode = if mode == 4 && !matrix.columns.is_multiple_of(32) {
                        3
                    } else {
                        mode
                    };
                    if mode == 5 {
                        return launch!(self, ProjectOrderedRows4, [rows.div_ceil(128),dim(count.div_ceil(4)),1],128;
                            w,x,y,columns,rows,encoding,dim(count));
                    }
                    let kernel = match mode {
                        1 => Kernel::ProjectEncodedBlockOrdered,
                        2 => Kernel::ProjectEncodedSerial,
                        3 => Kernel::ProjectEncodedRowSerial,
                        4 => Kernel::ProjectEncodedOrderedWarp,
                        _ => Kernel::ProjectEncoded,
                    };
                    let group = if mode == 3 { 128 } else { 4 };
                    launch!(self, (kernel), [rows.div_ceil(group), dim(count), 1], 128;
                        w, x, y, columns, rows, encoding)
                }
                #[cfg(not(test))]
                {
                    launch!(self, ProjectEncoded, [rows.div_ceil(4), dim(count), 1], 128;
                        w, x, y, columns, rows, encoding)
                }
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
        #[cfg(test)]
        if encoded_test_selection().0 >= 2
            && encoded_test_selection().1 & 32 != 0
            && matrices
                .iter()
                .any(|matrix| matrix.kind == WeightType::Q8_0)
        {
            for (matrix, output) in matrices.into_iter().zip(outputs) {
                self.project_matrix(matrix, input, output, count)?;
            }
            return Ok(());
        }
        #[cfg(test)]
        if matrices.iter().all(|m| m.columns == columns)
            && matrices.iter().any(|m| q4_affine::selected(m, count))
        {
            return self.q4_affine_group(matrices, input, outputs, count);
        }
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
                launch!(self, BatchQ8Int8SwiGluSplitK, [dim(g.rows / 16), dim(count / 32), 1], 256;
                    g.data.pointer(), u.data.pointer(), g.scale_pointer(), u.scale_pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                    scratch.residuals.pointer(), scratch.flags.pointer(), gate.pointer(),
                    dim(g.columns), dim(g.rows), dim(count))
            });
        }
        if compatible && g.rows.is_multiple_of(16) && count.is_multiple_of(threads / 4) {
            return self.with_packing(input, g.columns, count, |scratch| {
                launch!(self, BatchQ8Int8SwiGlu, [dim(g.rows / 16), dim(count / (threads / 4)), 1], dim(threads);
                    g.data.pointer(), u.data.pointer(), g.scale_pointer(), u.scale_pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                    scratch.residuals.pointer(), scratch.flags.pointer(), gate.pointer(),
                    dim(g.columns), dim(g.rows), dim(count))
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

#[cfg(test)]
pub(super) const Q4_PANEL_ENCODING: u32 = 0x104;

pub(super) fn encoded_kind(matrix: &Matrix) -> Result<u32> {
    #[cfg(test)]
    if matrix.q4_panels {
        return Ok(Q4_PANEL_ENCODING);
    }
    let kind = matrix.kind;
    match kind {
        WeightType::Bf16 => Ok(1),
        WeightType::Q4K => Ok(4),
        WeightType::Q5_0 => Ok(5),
        WeightType::Q6K => Ok(6),
        _ => Err(Error::unsupported(format!("CUDA matrix encoding {kind:?}"))),
    }
}

fn check_shape(matrix: &Matrix, input: &Buffer, output: &Buffer, count: usize) -> Result<()> {
    require(
        count > 0 && input.len() >= count * matrix.columns && output.len() >= count * matrix.rows,
    )
}
