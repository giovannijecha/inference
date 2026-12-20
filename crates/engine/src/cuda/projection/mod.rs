//! Matrices, shared input preparation and projection dispatch on CUDA.

mod balanced;
mod balanced_batch;
mod balanced_decode;

use crate::{
    Error, Result,
    cuda::{
        ActivationPacking, Cuda, Matrix, Packing,
        device::{
            buffer::Buffer,
            context::Kernel,
            dispatch::{dim, launch, require},
        },
    },
    ops::{Ops, WeightType},
};

impl Cuda {
    fn balanced_packing_bytes(capacity: usize) -> Option<usize> {
        if capacity == 0 {
            return Some(0);
        }
        let meta = (capacity / 32).checked_mul(4)?;
        capacity.checked_add(meta)?.checked_add(meta)
    }

    fn strict_packing_bytes(capacity: usize) -> Option<usize> {
        if capacity == 0 {
            return Some(0);
        }
        let digits = capacity.checked_mul(5)?;
        let meta = (capacity / 32).checked_mul(4)?;
        let residuals = capacity.checked_mul(4)?;
        digits
            .checked_add(meta)?
            .checked_add(residuals)?
            .checked_add(meta)
    }

    fn matrix_uses_balanced_packing(matrix: &Matrix, count: usize) -> bool {
        (matrix.kind == WeightType::Q8_0 && matrix.columns.is_multiple_of(32))
            || (matrix.kind == WeightType::Q4K && matrix.q4_panels)
            || (matrix.kind == WeightType::Q5K && matrix.columns.is_multiple_of(256))
            || (matrix.kind == WeightType::Q6K
                && (matrix.q6_panels || (count <= 16 && matrix.columns.is_multiple_of(256))))
    }

    /// Returns `(fixed_decode_cap, live_packing_cap)` in activation elements.
    pub(crate) fn packing_capacities(&self) -> Result<(usize, usize)> {
        let decode_cap = self.decode_packing.as_ref().map_or(0, |p| p.capacity);
        let guard = self
            .packing
            .lock()
            .map_err(|_| Error::device("CUDA packing lock"))?;
        let live_cap = match (self.compute, guard.as_ref()) {
            (crate::CudaCompute::Balanced, Some(Packing::Balanced(p))) => p.capacity,
            (crate::CudaCompute::F32, Some(Packing::Strict(p))) => p.capacity,
            _ => 0,
        };
        Ok((decode_cap, live_cap))
    }

    /// Peak additional tracked bytes required by lazy `self.packing` for a pass
    /// of `count` tokens across `matrices` in execution order, accounting for
    /// `decode_packing`, live `self.packing`, and coexisting replacement peak.
    pub(crate) fn packing_peak_bytes(&self, matrices: &[&Matrix], count: usize) -> Result<usize> {
        if count == 0 {
            return Ok(0);
        }
        let (decode_cap, init_cap) = self.packing_capacities()?;
        let mut cur_cap = init_cap;
        if self.compute == crate::CudaCompute::Balanced {
            let init_bytes = Self::balanced_packing_bytes(cur_cap)
                .ok_or_else(|| Error::unsupported("CUDA balanced packing size overflow"))?;
            let mut cur_bytes = init_bytes;
            let mut peak_total = init_bytes;
            for &m in matrices {
                if !Self::matrix_uses_balanced_packing(m, count) {
                    continue;
                }
                let cap = if count == 1 {
                    m.columns
                } else {
                    count
                        .checked_next_multiple_of(8)
                        .and_then(|padded| padded.checked_mul(m.columns))
                        .ok_or_else(|| Error::unsupported("CUDA balanced packing size overflow"))?
                };
                if cap <= decode_cap || cap <= cur_cap {
                    continue;
                }
                let new_bytes = Self::balanced_packing_bytes(cap)
                    .ok_or_else(|| Error::unsupported("CUDA balanced packing size overflow"))?;
                peak_total = peak_total.max(cur_bytes.saturating_add(new_bytes));
                cur_cap = cap;
                cur_bytes = new_bytes;
            }
            return Ok(peak_total.saturating_sub(init_bytes));
        }
        if count < 8 {
            return Ok(0);
        }
        let init_bytes = Self::strict_packing_bytes(cur_cap)
            .ok_or_else(|| Error::unsupported("CUDA strict packing size overflow"))?;
        let mut cur_bytes = init_bytes;
        let mut peak_total = init_bytes;
        for &m in matrices {
            if m.kind != WeightType::Q8_0 {
                continue;
            }
            let cap = count
                .checked_next_multiple_of(8)
                .and_then(|padded| padded.checked_mul(m.columns))
                .ok_or_else(|| Error::unsupported("CUDA strict packing size overflow"))?;
            if cap <= cur_cap {
                continue;
            }
            let new_bytes = Self::strict_packing_bytes(cap)
                .ok_or_else(|| Error::unsupported("CUDA strict packing size overflow"))?;
            peak_total = peak_total.max(cur_bytes.saturating_add(new_bytes));
            cur_cap = cap;
            cur_bytes = new_bytes;
        }
        Ok(peak_total.saturating_sub(init_bytes))
    }

    pub(in crate::cuda) fn with_packing(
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
            // Safe coexisting replacement: reserve all replacement buffers while
            // any previous packing storage remains live so budget refusal or a
            // partial driver failure preserves healthy reusable storage.
            let groups = capacity / 32;
            let digits_b = capacity
                .checked_mul(5)
                .ok_or_else(|| Error::unsupported("CUDA strict packing size overflow"))?;
            let scales_b = groups
                .checked_mul(4)
                .ok_or_else(|| Error::unsupported("CUDA strict packing size overflow"))?;
            let residuals_b = capacity
                .checked_mul(4)
                .ok_or_else(|| Error::unsupported("CUDA strict packing size overflow"))?;
            let total_b = digits_b
                .checked_add(scales_b)
                .and_then(|v| v.checked_add(residuals_b))
                .and_then(|v| v.checked_add(scales_b))
                .ok_or_else(|| Error::unsupported("CUDA strict packing size overflow"))?;
            let mut credit = self.context.reserve(total_b)?;
            let digits =
                Buffer::new_with_credit(&self.context, digits_b, false, credit.split(digits_b)?)?;
            let scales =
                Buffer::new_with_credit(&self.context, scales_b, false, credit.split(scales_b)?)?;
            let residuals = Buffer::new_with_credit(
                &self.context,
                residuals_b,
                false,
                credit.split(residuals_b)?,
            )?;
            let flags =
                Buffer::new_with_credit(&self.context, scales_b, false, credit.split(scales_b)?)?;
            *packing = Some(Packing::Strict(ActivationPacking {
                capacity,
                digits,
                scales,
                residuals,
                flags,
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

    pub(in crate::cuda) fn project_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        check_shape(matrix, input, output, count)?;
        if self.compute == crate::CudaCompute::Balanced {
            if count == 1 && self.balanced_decode_matrix(matrix, input, output)? {
                return Ok(());
            }
            if (2..=16).contains(&count)
                && self.balanced_batch_decode_matrix(matrix, input, output, count)?
            {
                return Ok(());
            }
            if count >= 8 && self.balanced_project_matrix(matrix, input, output, count)? {
                return Ok(());
            }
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
                launch!(self, ProjectEncoded, [rows.div_ceil(4), dim(count), 1], 128;
                    w, x, y, columns, rows, encoding)
            }
        }
    }

    pub(in crate::cuda) fn project_grouped<const N: usize>(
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
        if self.compute == crate::CudaCompute::Balanced {
            if count == 1 {
                return self.balanced_decode_group(matrices, input, outputs);
            }
            if (2..=16).contains(&count) {
                return self.balanced_batch_decode_group(matrices, input, outputs, count);
            }
            if count >= 2 {
                return self.balanced_project_group(matrices, input, outputs, count);
            }
        }
        if compatible && count >= 8 {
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

    pub(in crate::cuda) fn project_gated(
        &self,
        matrices: [&Matrix; 2],
        input: &Buffer,
        gate: &mut Buffer,
        up: &mut Buffer,
        count: usize,
        len: usize,
    ) -> Result<()> {
        let [g, u] = matrices;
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
        if self.compute == crate::CudaCompute::Balanced {
            if count == 1 && self.balanced_decode_gated(g, u, input, gate, up, len)? {
                return Ok(());
            }
            if (2..=16).contains(&count) {
                if self.balanced_batch_decode_gated(g, u, input, gate, count)? {
                    return Ok(());
                }
                let capacity = up.len() / u.rows;
                if capacity >= count {
                    self.balanced_batch_decode_group(
                        matrices,
                        input,
                        [&mut *gate, &mut *up],
                        count,
                    )?;
                    return self.swiglu(gate, up, len);
                }
            }
            if count >= 2 {
                let capacity = up.len() / u.rows;
                if capacity >= count {
                    self.balanced_project_group(matrices, input, [&mut *gate, &mut *up], count)?;
                    return self.swiglu(gate, up, len);
                }
                if self.balanced_project_gated(g, u, input, gate, count)? {
                    return Ok(());
                }
            }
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

pub(in crate::cuda) const Q4_PANEL_ENCODING: u32 = 0x104;
pub(in crate::cuda) const Q6_PANEL_ENCODING: u32 = 0x106;

pub(in crate::cuda) fn encoded_kind(matrix: &Matrix) -> Result<u32> {
    if matrix.q4_panels {
        return Ok(Q4_PANEL_ENCODING);
    }
    if matrix.q6_panels {
        return Ok(Q6_PANEL_ENCODING);
    }
    let kind = matrix.kind;
    match kind {
        WeightType::Bf16 => Ok(1),
        WeightType::F16 => Ok(2),
        WeightType::Q4K => Ok(4),
        WeightType::Q5_0 => Ok(5),
        WeightType::Q6K => Ok(6),
        WeightType::Q5K => Ok(7),
        WeightType::Iq4Nl => Ok(20),
        WeightType::Iq4Xs => Ok(23),
        WeightType::Iq3Xxs => Ok(18),
        WeightType::Iq3S => Ok(21),
        WeightType::Nvfp4 => Ok(40),
        _ => Err(Error::unsupported(format!("CUDA matrix encoding {kind:?}"))),
    }
}

fn check_shape(matrix: &Matrix, input: &Buffer, output: &Buffer, count: usize) -> Result<()> {
    require(
        count > 0 && input.len() >= count * matrix.columns && output.len() >= count * matrix.rows,
    )
}
