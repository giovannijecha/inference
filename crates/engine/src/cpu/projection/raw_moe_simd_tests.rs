use super::*;

fn sample_bytes(kind: WeightType, cols: usize, rows: usize) -> Vec<u8> {
    let (be, bb) = kind.block();
    let row_bytes = (cols / be) * bb;
    let mut out = vec![0_u8; rows * row_bytes];
    for r in 0..rows {
        for b in 0..(cols / be) {
            let off = r * row_bytes + b * bb;
            if kind == WeightType::Nvfp4 {
                for s in 0..4 {
                    out[off + s] = (0x24 + ((r * 7 + b * 5 + s * 3) % 0x18)) as u8;
                }
            } else {
                out[off..off + 2].copy_from_slice(&0x3800_u16.to_le_bytes()); // 0.5
                if matches!(kind, WeightType::Q4K) {
                    out[off + 2..off + 4].copy_from_slice(&0x3400_u16.to_le_bytes());
                }
            }
            for j in 4..bb {
                out[off + j] = ((r * 37 + b * 19 + j * 13 + 7) & 0xff) as u8;
            }
        }
    }
    out
}

#[test]
fn raw_moe_simd_multi_token_matches_scalar_across_formats() {
    let cols = 256;
    let rows = 8;
    let x0: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
    let x1: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.27).cos()) * 0.4).collect();
    let x2: Vec<f32> = (0..cols)
        .map(|i| ((i as f32 * 0.07 + 1.0).sin()) * 0.6)
        .collect();
    let mut q0 = vec![Q8RowBlock::default(); cols / 32];
    let mut q1 = vec![Q8RowBlock::default(); cols / 32];
    let mut q2 = vec![Q8RowBlock::default(); cols / 32];
    quantize_q8_slice(&x0, &mut q0);
    quantize_q8_slice(&x1, &mut q1);
    quantize_q8_slice(&x2, &mut q2);

    // Verify Q8_0 AVX-VNNI matches exact Q8_0 x Q8_1 integer reference to 1e-3.
    let w8 = sample_bytes(WeightType::Q8_0, cols, rows);
    let inputs: [&[f32]; 3] = [&x0, &x1, &x2];
    let q8s: [&[Q8RowBlock]; 3] = [&q0, &q1, &q2];
    let mut vnni_out = vec![0.0_f32; 3 * rows];
    project_raw_rows_multi(
        WeightType::Q8_0,
        &w8,
        cols,
        0,
        rows,
        &inputs,
        Some(&q8s),
        &mut vnni_out,
        rows,
        true,
    );
    let row_bytes8 = (cols / 32) * 34;
    for gi in 0..3 {
        for r in 0..rows {
            let mut ref_q8 = 0.0_f32;
            for b in 0..(cols / 32) {
                let blk = &w8[r * row_bytes8 + b * 34..r * row_bytes8 + (b + 1) * 34];
                let d = half(word(blk, 0));
                let xb = &q8s[gi][b];
                let mut idot = 0_i32;
                for k in 0..32 {
                    idot += i32::from(blk[2 + k] as i8) * i32::from(xb.qs[k]);
                }
                ref_q8 += (d * xb.scale) * (idot as f32);
            }
            let err = (ref_q8 - vnni_out[gi * rows + r]).abs();
            assert!(err <= 1e-3 * (1.0 + ref_q8.abs()), "Q8_0 VNNI drift {err}");
        }
    }

    // Reconstruct exact dequantized Q8_1 activations so AVX-VNNI must match scalar
    // F32 to 1e-3 (pure FP rounding, zero quantization noise) across all 5 formats.
    let dequant = |q8: &[Q8RowBlock]| -> Vec<f32> {
        let mut v = Vec::with_capacity(q8.len() * 32);
        for blk in q8 {
            for &q in &blk.qs {
                v.push(blk.scale * f32::from(q));
            }
        }
        v
    };
    let dx0 = dequant(&q0);
    let dx1 = dequant(&q1);
    let dx2 = dequant(&q2);
    let dq_inputs: [&[f32]; 3] = [&dx0, &dx1, &dx2];

    for kind in [
        WeightType::Q8_0,
        WeightType::Q4K,
        WeightType::Iq3Xxs,
        WeightType::Iq3S,
        WeightType::Iq4Xs,
        WeightType::Nvfp4,
    ] {
        let w = sample_bytes(kind, cols, rows);
        let mut strict = vec![0.0_f32; 3 * rows];
        let mut strict_dq = vec![0.0_f32; 3 * rows];
        let mut avx2 = vec![0.0_f32; 3 * rows];
        let mut vnni = vec![0.0_f32; 3 * rows];
        project_raw_rows_multi(
            kind,
            &w,
            cols,
            0,
            rows,
            &inputs,
            None,
            &mut strict,
            rows,
            false,
        );
        project_raw_rows_multi(
            kind,
            &w,
            cols,
            0,
            rows,
            &dq_inputs,
            None,
            &mut strict_dq,
            rows,
            false,
        );
        project_raw_rows_multi(
            kind, &w, cols, 0, rows, &inputs, None, &mut avx2, rows, true,
        );
        project_raw_rows_multi(
            kind,
            &w,
            cols,
            0,
            rows,
            &dq_inputs,
            Some(&q8s),
            &mut vnni,
            rows,
            true,
        );
        for i in 0..strict.len() {
            let err_avx2 = (strict[i] - avx2[i]).abs();
            let lim_avx2 = 1e-3 * (1.0 + strict[i].abs());
            assert!(
                err_avx2 <= lim_avx2,
                "{kind:?}[{i}] AVX2: strict={} avx2={} err={err_avx2} lim={lim_avx2}",
                strict[i],
                avx2[i]
            );
            let err_vnni = (strict_dq[i] - vnni[i]).abs();
            // Q4_K min term uses `sum_f32` from original `x` (tiny diff vs sum of `x_dequant`).
            let scale_tol = if matches!(kind, WeightType::Q4K) {
                2e-2
            } else {
                1e-3
            };
            let lim_vnni = scale_tol * (1.0 + strict_dq[i].abs());
            assert!(
                err_vnni <= lim_vnni,
                "{kind:?}[{i}] VNNI: strict_dq={} vnni={} err={err_vnni} lim={lim_vnni}",
                strict_dq[i],
                vnni[i]
            );
        }
        // Also verify glen == 1 specialized path matches glen == 3 slot 0.
        let mut vnni_g1 = vec![0.0_f32; rows];
        project_raw_rows_multi(
            kind,
            &w,
            cols,
            0,
            rows,
            &[dq_inputs[0]],
            Some(&[q8s[0]]),
            &mut vnni_g1,
            rows,
            true,
        );
        for r in 0..rows {
            let err = (vnni_g1[r] - vnni[r]).abs();
            assert!(
                err <= 1e-4 * (1.0 + vnni[r].abs()),
                "{kind:?}[r={r}] g1 vs g3 drift {err}"
            );
        }
    }

    // Verify fused Q8_0 gate+up+SwiGLU matches separate Q8_0 VNNI gate & up + SwiGLU.
    let wg = sample_bytes(WeightType::Q8_0, cols, rows);
    let wu = sample_bytes(WeightType::Q8_0, cols, rows);
    let mut g_sep = vec![0.0_f32; 3 * rows];
    let mut u_sep = vec![0.0_f32; 3 * rows];
    let mut fused = vec![0.0_f32; 3 * rows];
    project_raw_rows_multi(
        WeightType::Q8_0,
        &wg,
        cols,
        0,
        rows,
        &dq_inputs,
        Some(&q8s),
        &mut g_sep,
        rows,
        true,
    );
    project_raw_rows_multi(
        WeightType::Q8_0,
        &wu,
        cols,
        0,
        rows,
        &dq_inputs,
        Some(&q8s),
        &mut u_sep,
        rows,
        true,
    );
    if try_project_q8_0_gate_up_swiglu(&wg, &wu, cols, 0, rows, Some(&q8s), &mut fused, rows, true)
    {
        for i in 0..fused.len() {
            let expected = (g_sep[i] / (1.0 + (-g_sep[i]).exp())) * u_sep[i];
            let err = (expected - fused[i]).abs();
            assert!(
                err <= 1e-4 * (1.0 + expected.abs()),
                "fused Q8_0 gate+up+SwiGLU[{i}]: exp={expected} got={} err={err}",
                fused[i]
            );
        }
    }
}
