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
        out.extend_from_slice(&0x2c00_u16.to_le_bytes());
        out.extend_from_slice(&0x2800_u16.to_le_bytes());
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
        out.extend_from_slice(&0x2c00_u16.to_le_bytes());
    }
    out
}

fn synth_q5_k(cols: usize, rows: usize) -> Vec<u8> {
    let sbs = (cols / 256) * rows;
    let mut out = Vec::with_capacity(sbs * 176);
    for sb in 0..sbs {
        out.extend_from_slice(&0x2c00_u16.to_le_bytes());
        out.extend_from_slice(&0x2800_u16.to_le_bytes());
        for k in 0..12 {
            out.push(((sb * 11 + k * 7) % 55 + 3) as u8);
        }
        for k in 0..32 {
            out.push(((sb * 3 + k * 17) & 0xff) as u8);
        }
        for k in 0..128 {
            let lo = ((sb * 5 + k * 3) % 16) as u8;
            let hi = ((sb * 7 + k * 5 + 3) % 16) as u8;
            out.push(lo | (hi << 4));
        }
    }
    out
}

fn synth_bf16(cols: usize, rows: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 2);
    for v in synth_values(rows * cols, seed) {
        out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    out
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn balanced_batch_decode_kernels_match_cpu_scalar_at_c4_and_c12() {
    let d = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _guard = d.enter().unwrap();
    let (cols, rows) = (256usize, 64usize);

    let bf16_bytes = synth_bf16(cols, rows, 29);
    let mut f32_bytes = Vec::with_capacity(rows * cols * 4);
    for v in synth_values(rows * cols, 31) {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let cases: [(&str, WeightType, Vec<u8>, f32); 6] = [
        ("Q4K", WeightType::Q4K, synth_q4_k(cols, rows), 0.015),
        ("Q8_0", WeightType::Q8_0, synth_q8_0(cols, rows), 0.015),
        ("Q6K", WeightType::Q6K, synth_q6_k(cols, rows), 0.015),
        ("Q5K", WeightType::Q5K, synth_q5_k(cols, rows), 0.015),
        ("BF16", WeightType::Bf16, bf16_bytes, 0.005),
        ("F32", WeightType::F32, f32_bytes, 1e-4),
    ];

    // Wide BF16 (>4096 rows) exercises MmWideBf16T8 / MmWideBf16_32T16 at C=4,8,12,16.
    // Mid BF16 (256 < rows <= 3072) exercises MmWideBf16_16rT8/T16 with tail rows.
    let wide_rows = 4160usize;
    let wide_bf16 = synth_bf16(cols, wide_rows, 41);
    let cpu_wide =
        CpuMatrix::new(WeightType::Bf16, cols, wide_bf16.clone(), CpuKernel::Scalar).unwrap();
    let gpu_wide = d
        .matrix(WeightType::Bf16, cols, wide_rows, wide_bf16)
        .unwrap();
    let mid_rows = 304usize;
    let mid_bf16 = synth_bf16(cols, mid_rows, 47);
    let cpu_mid =
        CpuMatrix::new(WeightType::Bf16, cols, mid_bf16.clone(), CpuKernel::Scalar).unwrap();
    let gpu_mid = d
        .matrix(WeightType::Bf16, cols, mid_rows, mid_bf16)
        .unwrap();

    // Fused BF16 SwiGLU exercises BatchDecodeBf16SwiGlu4 (C=4) and MmWideBf16SwiGluT8/T16 (C=8..16).
    let bf16_g = synth_bf16(cols, rows, 53);
    let bf16_u = synth_bf16(cols, rows, 59);
    let cpu_bf16_g =
        CpuMatrix::new(WeightType::Bf16, cols, bf16_g.clone(), CpuKernel::Scalar).unwrap();
    let cpu_bf16_u =
        CpuMatrix::new(WeightType::Bf16, cols, bf16_u.clone(), CpuKernel::Scalar).unwrap();
    let gpu_bf16_g = d.matrix(WeightType::Bf16, cols, rows, bf16_g).unwrap();
    let gpu_bf16_u = d.matrix(WeightType::Bf16, cols, rows, bf16_u).unwrap();

    for count in [4usize, 8, 12, 16] {
        let input_host: Vec<f32> = synth_values(count * cols, 17 + count)
            .into_iter()
            .map(|v| v * 0.1)
            .collect();
        let input = d.scratch(count * cols).unwrap();
        input.upload_f32(&input_host).unwrap();

        for (label, kind, raw, rel_tol) in &cases {
            let cpu = CpuMatrix::new(*kind, cols, raw.clone(), CpuKernel::Scalar).unwrap();
            let mut expected = vec![0.0f32; count * rows];
            for t in 0..count {
                cpu.project(
                    &input_host[t * cols..(t + 1) * cols],
                    &mut expected[t * rows..(t + 1) * rows],
                );
            }
            let gpu_mat = d.matrix(*kind, cols, rows, raw.clone()).unwrap();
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
                rel <= *rel_tol,
                "{label} C={count} max_diff={max_diff} scale={scale} rel={rel} > {rel_tol}"
            );
        }

        // Wide BF16 (>4096 rows)
        let mut exp_wide = vec![0.0f32; count * wide_rows];
        for t in 0..count {
            cpu_wide.project(
                &input_host[t * cols..(t + 1) * cols],
                &mut exp_wide[t * wide_rows..(t + 1) * wide_rows],
            );
        }
        let mut out_wide = d.scratch(count * wide_rows).unwrap();
        d.project(&gpu_wide, &input, &mut out_wide, count).unwrap();
        let mut got_wide = vec![0.0f32; count * wide_rows];
        out_wide.download_f32(&mut got_wide).unwrap();
        let diff_wide = got_wide
            .iter()
            .zip(&exp_wide)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale_wide = exp_wide.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            diff_wide / scale_wide <= 0.005,
            "BF16 wide C={count} rel={}",
            diff_wide / scale_wide
        );

        // Mid BF16 (256 < rows <= 3072): exercises in-CTA split-K MmWideBf16_16rT8/T16.
        let mut exp_mid = vec![0.0f32; count * mid_rows];
        for t in 0..count {
            cpu_mid.project(
                &input_host[t * cols..(t + 1) * cols],
                &mut exp_mid[t * mid_rows..(t + 1) * mid_rows],
            );
        }
        let mut out_mid = d.scratch(count * mid_rows).unwrap();
        d.project(&gpu_mid, &input, &mut out_mid, count).unwrap();
        let mut got_mid = vec![0.0f32; count * mid_rows];
        out_mid.download_f32(&mut got_mid).unwrap();
        let diff_mid = got_mid
            .iter()
            .zip(&exp_mid)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale_mid = exp_mid.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            diff_mid / scale_mid <= 0.005,
            "BF16 mid 16r C={count} rel={}",
            diff_mid / scale_mid
        );

        // Fused BF16 SwiGLU
        let mut exp_bsw = vec![0.0f32; count * rows];
        for t in 0..count {
            let mut gv = vec![0.0f32; rows];
            let mut uv = vec![0.0f32; rows];
            cpu_bf16_g.project(&input_host[t * cols..(t + 1) * cols], &mut gv);
            cpu_bf16_u.project(&input_host[t * cols..(t + 1) * cols], &mut uv);
            for r in 0..rows {
                exp_bsw[t * rows + r] = (gv[r] / (1.0 + (-gv[r]).exp())) * uv[r];
            }
        }
        let mut out_bg = d.scratch(count * rows).unwrap();
        let mut out_bu = d.scratch(count * rows).unwrap();
        d.gated_projection(
            [&gpu_bf16_g, &gpu_bf16_u],
            &input,
            &mut out_bg,
            &mut out_bu,
            count,
            count * rows,
        )
        .unwrap();
        let mut got_bsw = vec![0.0f32; count * rows];
        out_bg.download_f32(&mut got_bsw).unwrap();
        let diff_bsw = got_bsw
            .iter()
            .zip(&exp_bsw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale_bsw = exp_bsw.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            diff_bsw / scale_bsw <= 0.01,
            "BF16 SwiGLU C={count} rel={}",
            diff_bsw / scale_bsw
        );

        // Raw Q6_K (non-multiple-of-16 rows -> skips q6_panels, exercises BatchDecodeQ6KRawDp4a)
        let raw_rows = 37usize;
        let raw_q6 = synth_q6_k(cols, raw_rows);
        let cpu_q6 =
            CpuMatrix::new(WeightType::Q6K, cols, raw_q6.clone(), CpuKernel::Scalar).unwrap();
        let mut exp_q6 = vec![0.0f32; count * raw_rows];
        for t in 0..count {
            cpu_q6.project(
                &input_host[t * cols..(t + 1) * cols],
                &mut exp_q6[t * raw_rows..(t + 1) * raw_rows],
            );
        }
        let gpu_q6 = d.matrix(WeightType::Q6K, cols, raw_rows, raw_q6).unwrap();
        assert!(!gpu_q6.q6_panels);
        let mut out_q6 = d.scratch(count * raw_rows).unwrap();
        d.project(&gpu_q6, &input, &mut out_q6, count).unwrap();
        let mut got_q6 = vec![0.0f32; count * raw_rows];
        out_q6.download_f32(&mut got_q6).unwrap();
        let diff_q6 = got_q6
            .iter()
            .zip(&exp_q6)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale_q6 = exp_q6.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            diff_q6 / scale_q6 <= 0.015,
            "Q6K raw C={count} rel={}",
            diff_q6 / scale_q6
        );

        // Fused Q4_K SwiGLU across C=4,8,12,16 (MmqSmallQ4KSwiGlu)
        let g_raw = synth_q4_k(cols, rows);
        let u_raw = synth_q4_k(cols, rows);
        let cpu_g =
            CpuMatrix::new(WeightType::Q4K, cols, g_raw.clone(), CpuKernel::Scalar).unwrap();
        let cpu_u =
            CpuMatrix::new(WeightType::Q4K, cols, u_raw.clone(), CpuKernel::Scalar).unwrap();
        let mut exp_sw = vec![0.0f32; count * rows];
        for t in 0..count {
            let mut gv = vec![0.0f32; rows];
            let mut uv = vec![0.0f32; rows];
            cpu_g.project(&input_host[t * cols..(t + 1) * cols], &mut gv);
            cpu_u.project(&input_host[t * cols..(t + 1) * cols], &mut uv);
            for r in 0..rows {
                exp_sw[t * rows + r] = (gv[r] / (1.0 + (-gv[r]).exp())) * uv[r];
            }
        }
        let gpu_g = d.matrix(WeightType::Q4K, cols, rows, g_raw).unwrap();
        let gpu_u = d.matrix(WeightType::Q4K, cols, rows, u_raw).unwrap();
        let mut out_g = d.scratch(count * rows).unwrap();
        let mut out_u = d.scratch(count * rows).unwrap();
        d.gated_projection(
            [&gpu_g, &gpu_u],
            &input,
            &mut out_g,
            &mut out_u,
            count,
            count * rows,
        )
        .unwrap();
        let mut got_sw = vec![0.0f32; count * rows];
        out_g.download_f32(&mut got_sw).unwrap();
        let diff_sw = got_sw
            .iter()
            .zip(&exp_sw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale_sw = exp_sw.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            diff_sw / scale_sw <= 0.02,
            "Q4K SwiGLU C={count} rel={}",
            diff_sw / scale_sw
        );
    }

    // Small-batch (count = 2..=4) high-occupancy dp4a path for Q8_0, fused Q8_0 SwiGLU, and Q6_K panel
    // at cols = 512 (exercises 512-thread dynamic CTA sizing).
    let (cols512, rows64) = (512usize, 64usize);
    let q8_g_raw = synth_q8_0(cols512, rows64);
    let q8_u_raw = synth_q8_0(cols512, rows64);
    let q6_raw = synth_q6_k(cols512, rows64);
    let cpu_q8_g = CpuMatrix::new(
        WeightType::Q8_0,
        cols512,
        q8_g_raw.clone(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let cpu_q8_u = CpuMatrix::new(
        WeightType::Q8_0,
        cols512,
        q8_u_raw.clone(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let cpu_q6 =
        CpuMatrix::new(WeightType::Q6K, cols512, q6_raw.clone(), CpuKernel::Scalar).unwrap();
    let gpu_q8_g = d
        .matrix(WeightType::Q8_0, cols512, rows64, q8_g_raw)
        .unwrap();
    let gpu_q8_u = d
        .matrix(WeightType::Q8_0, cols512, rows64, q8_u_raw)
        .unwrap();
    let gpu_q6 = d.matrix(WeightType::Q6K, cols512, rows64, q6_raw).unwrap();

    for count in [2usize, 3, 4] {
        let inp: Vec<f32> = synth_values(count * cols512, 71 + count)
            .into_iter()
            .map(|v| v * 0.1)
            .collect();
        let d_in = d.scratch(count * cols512).unwrap();
        d_in.upload_f32(&inp).unwrap();

        let mut exp_q6 = vec![0.0f32; count * rows64];
        let mut exp_sw = vec![0.0f32; count * rows64];
        for t in 0..count {
            let x = &inp[t * cols512..(t + 1) * cols512];
            cpu_q6.project(x, &mut exp_q6[t * rows64..(t + 1) * rows64]);
            let mut gv = vec![0.0f32; rows64];
            let mut uv = vec![0.0f32; rows64];
            cpu_q8_g.project(x, &mut gv);
            cpu_q8_u.project(x, &mut uv);
            for r in 0..rows64 {
                exp_sw[t * rows64 + r] = (gv[r] / (1.0 + (-gv[r]).exp())) * uv[r];
            }
        }
        let mut out_q6 = d.scratch(count * rows64).unwrap();
        d.project(&gpu_q6, &d_in, &mut out_q6, count).unwrap();
        let mut got_q6 = vec![0.0f32; count * rows64];
        out_q6.download_f32(&mut got_q6).unwrap();
        let diff_q6 = got_q6
            .iter()
            .zip(&exp_q6)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale_q6 = exp_q6.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            diff_q6 / scale_q6 <= 0.015,
            "Q6K panel C={count} 512t rel={}",
            diff_q6 / scale_q6
        );

        let mut out_g = d.scratch(count * rows64).unwrap();
        let mut out_u = d.scratch(count * rows64).unwrap();
        d.gated_projection(
            [&gpu_q8_g, &gpu_q8_u],
            &d_in,
            &mut out_g,
            &mut out_u,
            count,
            count * rows64,
        )
        .unwrap();
        let mut got_sw = vec![0.0f32; count * rows64];
        out_g.download_f32(&mut got_sw).unwrap();
        let diff_sw = got_sw
            .iter()
            .zip(&exp_sw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale_sw = exp_sw.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            diff_sw / scale_sw <= 0.02,
            "Q8_0 SwiGLU C={count} 512t rel={}",
            diff_sw / scale_sw
        );
    }
}
