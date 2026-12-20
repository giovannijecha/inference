//! Balanced CUDA prefill projections: single-pass Q8_1 INT8 Tensor-Core GEMM
//! (`mmq`) for Q8_0 and packed Q4_K, and BF16 Tensor-Core GEMM for BF16/F16/Q6_K/Q5_K.

use crate::{
    Error, Result,
    cuda::{
        BalancedPacking, Cuda, Matrix, Packing,
        device::{
            buffer::Buffer,
            dispatch::{dim, launch, require},
        },
    },
    ops::WeightType,
};

impl Cuda {
    /// Safe coexisting replacement for balanced Q8_1 packing: reserves the full
    /// multi-buffer replacement while any previous packing remains live so budget
    /// refusal or partial driver failure never discards healthy reusable storage.
    fn ensure_balanced_packing(
        &self,
        packing: &mut Option<Packing>,
        capacity: usize,
    ) -> Result<()> {
        if matches!(packing.as_ref(), Some(Packing::Balanced(scratch)) if scratch.capacity >= capacity)
        {
            return Ok(());
        }
        let groups = capacity / 32;
        let meta_b = groups
            .checked_mul(4)
            .ok_or_else(|| Error::unsupported("CUDA balanced packing size overflow"))?;
        let total_b = capacity
            .checked_add(meta_b)
            .and_then(|v| v.checked_add(meta_b))
            .ok_or_else(|| Error::unsupported("CUDA balanced packing size overflow"))?;
        let mut credit = self.context.reserve(total_b)?;
        let digits =
            Buffer::new_with_credit(&self.context, capacity, false, credit.split(capacity)?)?;
        let scales = Buffer::new_with_credit(&self.context, meta_b, false, credit.split(meta_b)?)?;
        let sums = Buffer::new_with_credit(&self.context, meta_b, false, credit.split(meta_b)?)?;
        *packing = Some(Packing::Balanced(BalancedPacking {
            capacity,
            digits,
            scales,
            sums,
        }));
        Ok(())
    }

    pub(in crate::cuda) fn with_q8_1_packing(
        &self,
        input: &Buffer,
        columns: usize,
        count: usize,
        consume: impl FnOnce(&BalancedPacking) -> Result<()>,
    ) -> Result<()> {
        require(columns.is_multiple_of(32) && count > 0)?;
        let padded_tokens = count.next_multiple_of(8);
        let capacity = padded_tokens * columns;
        let items = (count.div_ceil(8)) * (columns / 32);
        if let Some(scratch) = self.decode_packing.as_ref()
            && scratch.capacity >= capacity
        {
            launch!(self, PackQ8_1, [dim(items).div_ceil(8), 1, 1], 256;
                input.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                scratch.sums.pointer(), dim(columns), dim(count))?;
            return consume(scratch);
        }
        let mut packing = self
            .packing
            .lock()
            .map_err(|_| Error::device("CUDA balanced packing lock"))?;
        self.ensure_balanced_packing(&mut packing, capacity)?;
        let Some(Packing::Balanced(scratch)) = packing.as_ref() else {
            unreachable!("balanced Q8_1 scratch")
        };
        launch!(self, PackQ8_1, [dim(items).div_ceil(8), 1, 1], 256;
            input.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
            scratch.sums.pointer(), dim(columns), dim(count))?;
        consume(scratch)
    }

    pub(crate) fn with_q8_1_row_packing(
        &self,
        input: &Buffer,
        columns: usize,
        rows_in: usize,
        consume: impl FnOnce(&BalancedPacking) -> Result<()>,
    ) -> Result<()> {
        require(columns.is_multiple_of(32) && rows_in > 0)?;
        let capacity = rows_in * columns;
        if let Some(scratch) = self.decode_packing.as_ref()
            && scratch.capacity >= capacity
        {
            if !(rows_in == 1 && input.balanced_norm_target()) {
                let items = rows_in * (columns / 32);
                launch!(self, PackQ8_1Rows, [dim(items).div_ceil(8), 1, 1], 256;
                    input.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
                    scratch.sums.pointer(), dim(columns), dim(rows_in))?;
            }
            return consume(scratch);
        }
        let mut packing = self
            .packing
            .lock()
            .map_err(|_| Error::device("CUDA balanced packing lock"))?;
        self.ensure_balanced_packing(&mut packing, capacity)?;
        let Some(Packing::Balanced(scratch)) = packing.as_ref() else {
            unreachable!("balanced Q8_1 row scratch")
        };
        let items = rows_in * (columns / 32);
        launch!(self, PackQ8_1Rows, [dim(items).div_ceil(8), 1, 1], 256;
            input.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
            scratch.sums.pointer(), dim(columns), dim(rows_in))?;
        consume(scratch)
    }

    fn launch_mmq_with_scratch(
        &self,
        matrix: &Matrix,
        output: &mut Buffer,
        count: usize,
        scratch: &BalancedPacking,
    ) -> Result<()> {
        let grid = [dim(count).div_ceil(64), dim(matrix.rows).div_ceil(128), 1];
        match matrix.kind {
            WeightType::Q8_0 => {
                let large_blocks = count.div_ceil(64) * matrix.rows.div_ceil(128);
                if large_blocks < 46 {
                    let small_grid = [dim(matrix.rows).div_ceil(16), dim(count).div_ceil(16), 1];
                    launch!(self, MmqSmallQ8_0, small_grid, 128;
                        matrix.data.pointer(), matrix.scale_pointer(),
                        scratch.digits.pointer(), scratch.scales.pointer(),
                        output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
                } else {
                    launch!(self, MmqQ8_0, grid, 256;
                        matrix.data.pointer(), matrix.scale_pointer(),
                        scratch.digits.pointer(), scratch.scales.pointer(),
                        output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
                }
            }
            WeightType::Q4K if matrix.q4_panels => {
                launch!(self, MmqQ4K, grid, 256;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            WeightType::Q5K if matrix.columns.is_multiple_of(256) => {
                launch!(self, MmqQ5KRaw, grid, 256;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            WeightType::Q6K if matrix.q6_panels => {
                launch!(self, MmQ6Panel, grid, 256;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows), dim(count))
            }
            _ => unreachable!("non-mmq matrix passed to launch_mmq_with_scratch"),
        }
    }

    fn is_mmq_matrix(matrix: &Matrix) -> bool {
        (matrix.kind == WeightType::Q8_0 && matrix.columns.is_multiple_of(32))
            || (matrix.kind == WeightType::Q4K && matrix.q4_panels)
            || (matrix.kind == WeightType::Q5K && matrix.columns.is_multiple_of(256))
            || (matrix.kind == WeightType::Q6K && matrix.q6_panels)
    }

    fn bf16_kind(matrix: &Matrix) -> Option<u32> {
        if !matrix.columns.is_multiple_of(16) || matrix.q4_panels || matrix.q6_panels {
            return None;
        }
        match matrix.kind {
            WeightType::F32 | WeightType::F16 => None,
            WeightType::Bf16 => Some(1),
            WeightType::Q4K => Some(4),
            WeightType::Q5_0 => Some(5),
            WeightType::Q6K => Some(6),
            WeightType::Q5K => Some(7),
            WeightType::Iq4Nl => Some(20),
            WeightType::Iq4Xs => Some(23),
            WeightType::Iq3Xxs => Some(18),
            WeightType::Iq3S => Some(21),
            WeightType::Nvfp4 => Some(40),
            WeightType::Q8_0 => None,
        }
    }

    pub(in crate::cuda) fn balanced_project_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<bool> {
        if Self::is_mmq_matrix(matrix) {
            self.with_q8_1_packing(input, matrix.columns, count, |scratch| {
                self.launch_mmq_with_scratch(matrix, output, count, scratch)
            })?;
            return Ok(true);
        }
        if (matrix.kind == WeightType::F16 || (matrix.kind == WeightType::F32 && matrix.rows > 256))
            && matrix.columns.is_multiple_of(8)
        {
            let grid = [dim(count).div_ceil(32), dim(matrix.rows).div_ceil(32), 1];
            let is_f16: u32 = u32::from(matrix.kind == WeightType::F16);
            launch!(self, MmTf32_32x32, grid, 128;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count), is_f16)?;
            return Ok(true);
        }
        if let Some(kind) = Self::bf16_kind(matrix) {
            return self
                .launch_bf16_encoded(matrix, input, output, count, kind)
                .map(|()| true);
        }
        Ok(false)
    }

    fn launch_bf16_encoded(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
        kind: u32,
    ) -> Result<()> {
        if matrix.rows <= 32 && count >= 32 {
            let grid = [dim(count).div_ceil(8), dim(matrix.rows).div_ceil(32), 1];
            launch!(self, MmBf16Small, grid, 256;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count), kind)
        } else if kind == 1 {
            let large_blocks = count.div_ceil(64) * matrix.rows.div_ceil(128);
            if large_blocks < 46 {
                let grid = [dim(count).div_ceil(64), dim(matrix.rows).div_ceil(32), 1];
                launch!(self, MmBf16_32x64, grid, 128;
                    matrix.data.pointer(), input.pointer(), output.pointer(),
                    dim(matrix.columns), dim(matrix.rows), dim(count))
            } else {
                let grid = [dim(count).div_ceil(64), dim(matrix.rows).div_ceil(128), 1];
                launch!(self, MmBf16_128x64, grid, 256;
                    matrix.data.pointer(), input.pointer(), output.pointer(),
                    dim(matrix.columns), dim(matrix.rows), dim(count))
            }
        } else {
            let grid = [dim(count).div_ceil(64), dim(matrix.rows).div_ceil(64), 1];
            launch!(self, MmBf16Encoded, grid, 256;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows), dim(count), kind)
        }
    }

    pub(in crate::cuda) fn balanced_project_gated(
        &self,
        gate_w: &Matrix,
        up_w: &Matrix,
        input: &Buffer,
        gate: &mut Buffer,
        count: usize,
    ) -> Result<bool> {
        if gate_w.columns != up_w.columns || gate_w.rows != up_w.rows {
            return Ok(false);
        }
        let grid = [dim(gate_w.rows).div_ceil(16), dim(count).div_ceil(128), 1];
        if gate_w.kind == WeightType::Q8_0
            && up_w.kind == WeightType::Q8_0
            && gate_w.columns.is_multiple_of(32)
        {
            self.with_q8_1_packing(input, gate_w.columns, count, |scratch| {
                launch!(self, MmqQ8_0SwiGlu, grid, 256;
                    gate_w.data.pointer(), gate_w.scale_pointer(),
                    up_w.data.pointer(), up_w.scale_pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    gate.pointer(), dim(gate_w.columns), dim(gate_w.rows), dim(count))
            })?;
            return Ok(true);
        }
        if gate_w.q4_panels && up_w.q4_panels {
            self.with_q8_1_packing(input, gate_w.columns, count, |scratch| {
                launch!(self, MmqQ4KSwiGlu, grid, 256;
                    gate_w.data.pointer(), up_w.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    gate.pointer(), dim(gate_w.columns), dim(gate_w.rows), dim(count))
            })?;
            return Ok(true);
        }
        if gate_w.kind == WeightType::Bf16
            && up_w.kind == WeightType::Bf16
            && gate_w.columns.is_multiple_of(16)
        {
            let bf16_grid = [dim(count).div_ceil(64), dim(gate_w.rows).div_ceil(64), 1];
            launch!(self, MmBf16SwiGlu, bf16_grid, 256;
                gate_w.data.pointer(), up_w.data.pointer(), input.pointer(),
                gate.pointer(), dim(gate_w.columns), dim(gate_w.rows), dim(count))?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(in crate::cuda) fn balanced_project_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        let columns = matrices[0].columns;
        let any_mmq = matrices
            .iter()
            .any(|m| m.columns == columns && Self::is_mmq_matrix(m));
        if any_mmq {
            self.with_q8_1_packing(input, columns, count, |scratch| {
                for (matrix, output) in matrices.into_iter().zip(outputs) {
                    if matrix.columns == columns && Self::is_mmq_matrix(matrix) {
                        self.launch_mmq_with_scratch(matrix, output, count, scratch)?;
                    } else if let Some(kind) = Self::bf16_kind(matrix) {
                        self.launch_bf16_encoded(matrix, input, output, count, kind)?;
                    } else {
                        self.project_matrix(matrix, input, output, count)?;
                    }
                }
                Ok(())
            })
        } else {
            for (matrix, output) in matrices.into_iter().zip(outputs) {
                if !self.balanced_project_matrix(matrix, input, output, count)? {
                    self.project_matrix(matrix, input, output, count)?;
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        CpuKernel, CudaCompute,
        cpu::Matrix as CpuMatrix,
        cuda::Cuda,
        ops::{Ops, WeightType},
    };

    fn synth_values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 37 + seed * 23) % 101) as f32 - 50.0) / 51.0)
            .collect()
    }

    fn synth_q8_0(cols: usize, rows: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity((cols / 32) * rows * 34);
        for b in 0..(cols / 32) * rows {
            let scale = [0x3000_u16, 0x3400, 0x2c00][b % 3];
            out.extend_from_slice(&scale.to_le_bytes());
            for i in 0..32 {
                out.push((((b * 7 + i * 13) % 63) as i8 - 31) as u8);
            }
        }
        out
    }

    fn synth_q4_k(cols: usize, rows: usize) -> Vec<u8> {
        let sbs = (cols / 256) * rows;
        let mut out = Vec::with_capacity(sbs * 144);
        for sb in 0..sbs {
            out.extend_from_slice(&0x2c00_u16.to_le_bytes()); // d = 0.0625
            out.extend_from_slice(&0x2800_u16.to_le_bytes()); // dmin = 0.03125
            for k in 0..12 {
                out.push(((sb * 11 + k * 7) % 55 + 3) as u8);
            }
            for k in 0..128 {
                let lo = ((sb * 5 + k * 3) % 16) as u8;
                let hi = ((sb * 7 + k * 5 + 3) % 16) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    }

    fn synth_q5_k(cols: usize, rows: usize) -> Vec<u8> {
        let sbs = (cols / 256) * rows;
        let mut out = Vec::with_capacity(sbs * 176);
        for sb in 0..sbs {
            out.extend_from_slice(&0x2c00_u16.to_le_bytes()); // d = 0.0625
            out.extend_from_slice(&0x2800_u16.to_le_bytes()); // dmin = 0.03125
            for k in 0..12 {
                out.push(((sb * 11 + k * 7) % 55 + 3) as u8);
            }
            for k in 0..32 {
                out.push(((sb * 17 + k * 9) & 0xff) as u8);
            }
            for k in 0..128 {
                let lo = ((sb * 5 + k * 3) % 16) as u8;
                let hi = ((sb * 7 + k * 5 + 3) % 16) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    }

    fn synth_q6_k(cols: usize, rows: usize) -> Vec<u8> {
        let sbs = (cols / 256) * rows;
        let mut out = Vec::with_capacity(sbs * 210);
        for sb in 0..sbs {
            for k in 0..128 {
                out.push(((sb * 13 + k * 7) & 0xff) as u8);
            }
            for k in 0..64 {
                out.push(((sb * 9 + k * 11) & 0xff) as u8);
            }
            for k in 0..16 {
                out.push((((sb * 3 + k * 5) % 17) as i8 - 8) as u8);
            }
            out.extend_from_slice(&0x2c00_u16.to_le_bytes()); // d = 0.0625
        }
        out
    }

    #[test]
    #[ignore = "requires a compute capability 12.0 CUDA device"]
    fn balanced_mmq_and_bf16_match_scalar_cpu() {
        let d = Cuda::open(0, CudaCompute::Balanced).unwrap();
        let _guard = d.enter().unwrap();
        let (cols, rows, count) = (256usize, 80usize, 40usize);
        let input_host: Vec<f32> = synth_values(count * cols, 17)
            .into_iter()
            .map(|v| v * 0.1)
            .collect();
        let input = d.scratch(count * cols).unwrap();
        input.upload_f32(&input_host).unwrap();

        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        let mut f32_bytes = Vec::with_capacity(rows * cols * 4);
        let mut f16_bytes = Vec::with_capacity(rows * cols * 2);
        for v in synth_values(rows * cols, 29) {
            bf16_bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            f32_bytes.extend_from_slice(&v.to_le_bytes());
            f16_bytes.extend_from_slice(
                &crate::cpu::attention::sparse_indexer::f32_to_f16(v).to_le_bytes(),
            );
        }

        let cases: [(&str, WeightType, Vec<u8>, f32); 7] = [
            ("Q8_0", WeightType::Q8_0, synth_q8_0(cols, rows), 0.01),
            ("Q4K", WeightType::Q4K, synth_q4_k(cols, rows), 0.01),
            ("Q5K", WeightType::Q5K, synth_q5_k(cols, rows), 0.01),
            ("Q6K", WeightType::Q6K, synth_q6_k(cols, rows), 0.01),
            ("BF16", WeightType::Bf16, bf16_bytes, 0.01),
            ("F32_TF32", WeightType::F32, f32_bytes, 0.002),
            ("F16_TF32", WeightType::F16, f16_bytes, 0.002),
        ];

        for (label, kind, raw, rel_tol) in cases {
            let cpu = CpuMatrix::new(kind, cols, raw.clone(), CpuKernel::Scalar).unwrap();
            let mut expected = vec![0.0f32; count * rows];
            for t in 0..count {
                cpu.project(
                    &input_host[t * cols..(t + 1) * cols],
                    &mut expected[t * rows..(t + 1) * rows],
                );
            }

            let gpu_mat = d.matrix(kind, cols, rows, raw).unwrap();
            let mut out = d.scratch(count * rows).unwrap();
            d.project(&gpu_mat, &input, &mut out, count).unwrap();
            let mut got = vec![0.0f32; count * rows];
            out.download_f32(&mut got).unwrap();
            let max_diff = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = expected.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let rel = max_diff / scale;
            assert!(
                rel <= rel_tol,
                "{label} max_diff={max_diff} scale={scale} rel={rel} exceeded rel_tol={rel_tol}"
            );
        }
    }
}
