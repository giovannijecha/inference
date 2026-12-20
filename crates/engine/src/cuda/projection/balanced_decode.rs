//! Single-token (`count == 1`) CUDA balanced decode dispatch using 128-bit
//! coalesced `dp4a` GEMV kernels for Q4_K panels, Q8_0, Q6_K panels, and
//! vectorized BF16/F32 GEMV.

use crate::{
    Result,
    cuda::{
        BalancedPacking, Cuda, Matrix,
        device::{
            buffer::Buffer,
            dispatch::{dim, launch},
        },
    },
    ops::{Ops, WeightType},
};

impl Cuda {
    fn dp4a_threads(columns: usize, rows: usize) -> u32 {
        if columns >= 4096 && rows <= 4096 {
            512
        } else if rows >= 65_536 {
            128
        } else {
            256
        }
    }

    fn is_dp4a_decode_matrix(matrix: &Matrix) -> bool {
        (matrix.kind == WeightType::Q8_0 && matrix.columns.is_multiple_of(32))
            || (matrix.kind == WeightType::Q4K && matrix.q4_panels)
            || (matrix.kind == WeightType::Q5K && matrix.columns.is_multiple_of(256))
            || (matrix.kind == WeightType::Q6K
                && (matrix.q6_panels || matrix.columns.is_multiple_of(256)))
            || (matrix.kind == WeightType::Iq4Nl && matrix.columns.is_multiple_of(32))
            || (matrix.kind == WeightType::Nvfp4 && matrix.columns.is_multiple_of(64))
            || (matches!(
                matrix.kind,
                WeightType::Iq4Xs | WeightType::Iq3Xxs | WeightType::Iq3S
            ) && matrix.columns.is_multiple_of(256))
    }

    fn launch_dp4a_decode_with_scratch(
        &self,
        matrix: &Matrix,
        output: &mut Buffer,
        scratch: &BalancedPacking,
    ) -> Result<()> {
        let threads = Self::dp4a_threads(matrix.columns, matrix.rows);
        match matrix.kind {
            WeightType::Q8_0 => {
                let grid = [dim(matrix.rows).div_ceil(16), 1, 1];
                launch!(self, DecodeQ8_0Dp4a, grid, threads;
                    matrix.data.pointer(), matrix.scale_pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Q4K if matrix.q4_panels => {
                let grid = [dim(matrix.rows).div_ceil(16), 1, 1];
                launch!(self, DecodeQ4KDp4a, grid, threads;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Q5K => {
                let grid = [dim(matrix.rows).div_ceil(4), 1, 1];
                launch!(self, DecodeQ5KDp4a, grid, 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Q6K if matrix.q6_panels => {
                let grid = [dim(matrix.rows).div_ceil(16), 1, 1];
                launch!(self, DecodeQ6PanelDp4a, grid, threads;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Q6K => {
                let grid = [dim(matrix.rows).div_ceil(4), 1, 1];
                launch!(self, DecodeQ6KRawDp4a, grid, 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Iq4Nl => {
                let grid = [dim(matrix.rows).div_ceil(4), 1, 1];
                launch!(self, DecodeIq4NlDp4a, grid, 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Iq4Xs => {
                let grid = [dim(matrix.rows).div_ceil(4), 1, 1];
                launch!(self, DecodeIq4XsDp4a, grid, 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Iq3Xxs => {
                let grid = [dim(matrix.rows).div_ceil(4), 1, 1];
                launch!(self, DecodeIq3XxsDp4a, grid, 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Iq3S => {
                let grid = [dim(matrix.rows).div_ceil(4), 1, 1];
                launch!(self, DecodeIq3SDp4a, grid, 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            WeightType::Nvfp4 => {
                let grid = [dim(matrix.rows).div_ceil(4), 1, 1];
                launch!(self, DecodeNvfp4Dp4a, grid, 128;
                    matrix.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    output.pointer(), dim(matrix.columns), dim(matrix.rows))
            }
            _ => unreachable!("non-dp4a matrix passed to launch_dp4a_decode_with_scratch"),
        }
    }

    fn launch_vec_decode_direct(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
    ) -> Result<bool> {
        if matrix.kind == WeightType::Bf16 && matrix.columns.is_multiple_of(8) {
            launch!(self, DecodeBf16Vec, [dim(matrix.rows).div_ceil(4), 1, 1], 128;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows))?;
            return Ok(true);
        }
        if matrix.kind == WeightType::F32 && matrix.columns.is_multiple_of(4) && matrix.rows <= 256
        {
            let threads = if matrix.columns >= 2048 { 512 } else { 128 };
            launch!(self, DecodeF32Vec, [dim(matrix.rows), 1, 1], threads;
                matrix.data.pointer(), input.pointer(), output.pointer(),
                dim(matrix.columns), dim(matrix.rows))?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(in crate::cuda) fn balanced_decode_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
    ) -> Result<bool> {
        if Self::is_dp4a_decode_matrix(matrix) {
            self.with_q8_1_row_packing(input, matrix.columns, 1, |scratch| {
                self.launch_dp4a_decode_with_scratch(matrix, output, scratch)
            })?;
            return Ok(true);
        }
        self.launch_vec_decode_direct(matrix, input, output)
    }

    pub(in crate::cuda) fn balanced_decode_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
    ) -> Result<()> {
        let columns = matrices[0].columns;
        let any_dp4a = matrices
            .iter()
            .any(|m| m.columns == columns && Self::is_dp4a_decode_matrix(m));
        if any_dp4a {
            self.with_q8_1_row_packing(input, columns, 1, |scratch| {
                if N == 4
                    && matrices
                        .iter()
                        .all(|m| m.kind == WeightType::Q8_0 && m.columns == columns)
                {
                    let w = matrices.map(|m| m.data.pointer());
                    let s = matrices.map(|m| m.scale_pointer());
                    let r = matrices.map(|m| dim(m.rows));
                    let y = outputs.map(|output| output.pointer());
                    let blocks: u32 = r.iter().map(|&rows| rows.div_ceil(16)).sum();
                    return launch!(self, DecodeQ8_0Group4Dp4a, [blocks, 1, 1], 256;
                        w[0], s[0], w[1], s[1], w[2], s[2], w[3], s[3],
                        scratch.digits.pointer(), scratch.scales.pointer(),
                        y[0], y[1], y[2], y[3], dim(columns), r[0], r[1], r[2], r[3]);
                }
                for (matrix, output) in matrices.into_iter().zip(outputs) {
                    if matrix.columns == columns && Self::is_dp4a_decode_matrix(matrix) {
                        self.launch_dp4a_decode_with_scratch(matrix, output, scratch)?;
                    } else if !self.launch_vec_decode_direct(matrix, input, output)? {
                        self.project_matrix(matrix, input, output, 1)?;
                    }
                }
                Ok(())
            })
        } else {
            for (matrix, output) in matrices.into_iter().zip(outputs) {
                if !self.launch_vec_decode_direct(matrix, input, output)? {
                    self.project_matrix(matrix, input, output, 1)?;
                }
            }
            Ok(())
        }
    }

    pub(in crate::cuda) fn balanced_decode_gated(
        &self,
        gate_w: &Matrix,
        up_w: &Matrix,
        input: &Buffer,
        gate: &mut Buffer,
        up: &mut Buffer,
        len: usize,
    ) -> Result<bool> {
        if gate_w.columns != up_w.columns || gate_w.rows != up_w.rows {
            return Ok(false);
        }
        let grid = [dim(gate_w.rows).div_ceil(16), 1, 1];
        let threads = Self::dp4a_threads(gate_w.columns, gate_w.rows);
        if gate_w.kind == WeightType::Q8_0
            && up_w.kind == WeightType::Q8_0
            && gate_w.columns.is_multiple_of(32)
        {
            self.with_q8_1_row_packing(input, gate_w.columns, 1, |scratch| {
                launch!(self, DecodeQ8_0SwiGluDp4a, grid, threads;
                    gate_w.data.pointer(), gate_w.scale_pointer(),
                    up_w.data.pointer(), up_w.scale_pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(),
                    gate.pointer(), dim(gate_w.columns), dim(gate_w.rows))
            })?;
            return Ok(true);
        }
        if gate_w.q4_panels && up_w.q4_panels {
            self.with_q8_1_row_packing(input, gate_w.columns, 1, |scratch| {
                launch!(self, DecodeQ4KSwiGluDp4a, grid, threads;
                    gate_w.data.pointer(), up_w.data.pointer(),
                    scratch.digits.pointer(), scratch.scales.pointer(), scratch.sums.pointer(),
                    gate.pointer(), dim(gate_w.columns), dim(gate_w.rows))
            })?;
            return Ok(true);
        }
        if Self::is_dp4a_decode_matrix(gate_w)
            || Self::is_dp4a_decode_matrix(up_w)
            || gate_w.kind == WeightType::Bf16
            || up_w.kind == WeightType::Bf16
        {
            self.balanced_decode_group([gate_w, up_w], input, [gate, up])?;
            self.swiglu(gate, up, len)?;
            return Ok(true);
        }
        Ok(false)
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

    fn synth(len: usize, seed: u32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(1_013_904_223));
                ((x >> 16) as f32 / 32768.0 - 1.0) * 0.5
            })
            .collect()
    }

    fn synth_q8_0(cols: usize, rows: usize, seed: usize) -> Vec<u8> {
        let blocks = rows * (cols / 32);
        let mut out = Vec::with_capacity(blocks * 34);
        for b in 0..blocks {
            out.extend_from_slice(&0x3400_u16.to_le_bytes());
            for k in 0..32 {
                out.push((((b * 17 + k * 9 + seed) % 251) as i32 - 125) as i8 as u8);
            }
        }
        out
    }

    fn synth_q4_k(cols: usize, rows: usize, seed: usize) -> Vec<u8> {
        let sbs = rows * (cols / 256);
        let mut out = Vec::with_capacity(sbs * 144);
        for sb in 0..sbs {
            out.extend_from_slice(&0x3000_u16.to_le_bytes());
            out.extend_from_slice(&0x2c00_u16.to_le_bytes());
            for k in 0..12 {
                out.push(((sb * 7 + k * 13 + seed) & 0x3f) as u8);
            }
            for k in 0..128 {
                out.push(((sb * 19 + k * 5 + seed) & 0xff) as u8);
            }
        }
        out
    }

    fn synth_q5_k(cols: usize, rows: usize, seed: usize) -> Vec<u8> {
        let sbs = rows * (cols / 256);
        let mut out = Vec::with_capacity(sbs * 176);
        for sb in 0..sbs {
            out.extend_from_slice(&0x3000_u16.to_le_bytes());
            out.extend_from_slice(&0x2c00_u16.to_le_bytes());
            for k in 0..12 {
                out.push(((sb * 7 + k * 13 + seed) & 0x3f) as u8);
            }
            for k in 0..32 {
                out.push(((sb * 11 + k * 3 + seed) & 0xff) as u8);
            }
            for k in 0..128 {
                out.push(((sb * 19 + k * 5 + seed) & 0xff) as u8);
            }
        }
        out
    }

    fn synth_q6_k(cols: usize, rows: usize) -> Vec<u8> {
        let sbs = rows * (cols / 256);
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
            out.extend_from_slice(&0x2c00_u16.to_le_bytes());
        }
        out
    }

    #[test]
    #[ignore = "requires a compute capability 12.0 CUDA device"]
    fn balanced_decode_dp4a_and_bf16_match_scalar_cpu() {
        let d = Cuda::open(0, CudaCompute::Balanced).unwrap();
        let _guard = d.enter().unwrap();
        let (cols, rows) = (512usize, 64usize);
        let x_host = synth(cols, 11);
        let x = d.scratch(cols).unwrap();
        x.upload_f32(&x_host).unwrap();

        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        for v in synth(rows * cols, 23) {
            bf16_bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let mut f32_bytes = Vec::with_capacity(rows * cols * 4);
        for v in synth(rows * cols, 37) {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let cases = [
            ("Q8_0", WeightType::Q8_0, synth_q8_0(cols, rows, 1)),
            ("Q4K", WeightType::Q4K, synth_q4_k(cols, rows, 2)),
            ("Q5K", WeightType::Q5K, synth_q5_k(cols, rows, 3)),
            ("Q6K_panel", WeightType::Q6K, synth_q6_k(cols, rows)),
            ("BF16", WeightType::Bf16, bf16_bytes),
            ("F32", WeightType::F32, f32_bytes),
        ];
        for (label, kind, raw) in cases {
            let cpu = CpuMatrix::new(kind, cols, raw.clone(), CpuKernel::Scalar).unwrap();
            let mut expected = vec![0.0f32; rows];
            cpu.project(&x_host, &mut expected);
            let mat = d.matrix(kind, cols, rows, raw).unwrap();
            let mut out = d.scratch(rows).unwrap();
            d.project(&mat, &x, &mut out, 1).unwrap();
            let mut got = vec![0.0f32; rows];
            out.download_f32(&mut got).unwrap();
            let max_diff = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = expected.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(
                max_diff / scale <= 0.01,
                "{label}: max_diff={max_diff} scale={scale}"
            );
        }
        // Raw Q6_K (non-multiple-of-16 rows -> skips q6_panels and exercises DecodeQ6KRawDp4a).
        {
            let raw_rows = 37usize;
            let raw = synth_q6_k(cols, raw_rows);
            let cpu =
                CpuMatrix::new(WeightType::Q6K, cols, raw.clone(), CpuKernel::Scalar).unwrap();
            let mut expected = vec![0.0f32; raw_rows];
            cpu.project(&x_host, &mut expected);
            let mat = d.matrix(WeightType::Q6K, cols, raw_rows, raw).unwrap();
            assert!(!mat.q6_panels);
            let mut out = d.scratch(raw_rows).unwrap();
            d.project(&mat, &x, &mut out, 1).unwrap();
            let mut got = vec![0.0f32; raw_rows];
            out.download_f32(&mut got).unwrap();
            let max_diff = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = expected.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(
                max_diff / scale <= 0.01,
                "Q6K_raw: max_diff={max_diff} scale={scale}"
            );
        }

        // Also test fused SwiGLU decode for Q8_0 and Q4_K.
        for (label, kind, raw_g, raw_u) in [
            (
                "SwiGLU_Q8_0",
                WeightType::Q8_0,
                synth_q8_0(cols, rows, 3),
                synth_q8_0(cols, rows, 4),
            ),
            (
                "SwiGLU_Q4K",
                WeightType::Q4K,
                synth_q4_k(cols, rows, 5),
                synth_q4_k(cols, rows, 6),
            ),
        ] {
            let cg = CpuMatrix::new(kind, cols, raw_g.clone(), CpuKernel::Scalar).unwrap();
            let cu = CpuMatrix::new(kind, cols, raw_u.clone(), CpuKernel::Scalar).unwrap();
            let (mut eg, mut eu) = (vec![0.0f32; rows], vec![0.0f32; rows]);
            cg.project(&x_host, &mut eg);
            cu.project(&x_host, &mut eu);
            let expected: Vec<f32> = eg
                .iter()
                .zip(&eu)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let mg = d.matrix(kind, cols, rows, raw_g).unwrap();
            let mu = d.matrix(kind, cols, rows, raw_u).unwrap();
            let mut gate = d.scratch(rows).unwrap();
            let mut up = d.scratch(rows).unwrap();
            d.gated_projection([&mg, &mu], &x, &mut gate, &mut up, 1, rows)
                .unwrap();
            let mut got = vec![0.0f32; rows];
            gate.download_f32(&mut got).unwrap();
            let max_diff = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = expected.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(
                max_diff / scale <= 0.02,
                "{label}: max_diff={max_diff} scale={scale}"
            );
        }
    }
}
