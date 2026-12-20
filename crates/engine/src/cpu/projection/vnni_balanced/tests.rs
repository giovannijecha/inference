use crate::{
    CpuConfig, CpuKernel,
    cpu::{Cpu, Matrix},
    ops::{Ops, WeightType},
};

#[test]
fn avx_vnni_balanced_matches_scalar_cpu_on_prefill_and_decode() {
    if !CpuKernel::AvxVnni.is_available() {
        return;
    }
    let cols = 256usize;
    let rows = 37usize;
    let blocks = rows * (cols / 32);
    let mut raw = Vec::with_capacity(blocks * 34);
    for b in 0..blocks {
        raw.extend_from_slice(&0x3200_u16.to_le_bytes());
        for k in 0..32 {
            raw.push((((b * 13 + k * 7) % 251) as i32 - 125) as i8 as u8);
        }
    }
    let scalar = Matrix::new(WeightType::Q8_0, cols, raw.clone(), CpuKernel::Scalar).unwrap();
    let vnni = Matrix::new(WeightType::Q8_0, cols, raw.clone(), CpuKernel::AvxVnni).unwrap();

    for count in [1usize, 5, 13, 19] {
        let x: Vec<f32> = (0..count * cols)
            .map(|i| (((i * 31 + 7) % 199) as f32 / 100.0 - 1.0) * 0.5)
            .collect();
        let mut expected = vec![0.0f32; count * rows];
        let mut got = vec![0.0f32; count * rows];
        for t in 0..count {
            scalar.project(
                &x[t * cols..(t + 1) * cols],
                &mut expected[t * rows..(t + 1) * rows],
            );
        }
        vnni.project_serial(&x, &mut got, count);
        let max_diff = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = expected.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            max_diff / scale <= 0.01,
            "count={count}: max_diff={max_diff} scale={scale}"
        );
    }

    if std::thread::available_parallelism().is_ok_and(|n| n.get() >= 2) {
        let d = Cpu::configured(CpuConfig {
            kernel: CpuKernel::AvxVnni,
            threads: 2,
            affinity: None,
        })
        .unwrap();
        let mat = d.matrix(WeightType::Q8_0, cols, rows, raw).unwrap();
        let x: Vec<f32> = (0..13 * cols)
            .map(|i| (((i * 23 + 3) % 197) as f32 / 100.0 - 1.0) * 0.5)
            .collect();
        let mut expected = vec![0.0f32; 13 * rows];
        let mut got = vec![0.0f32; 13 * rows];
        for t in 0..13 {
            scalar.project(
                &x[t * cols..(t + 1) * cols],
                &mut expected[t * rows..(t + 1) * rows],
            );
        }
        d.project(&mat, &x, &mut got, 13).unwrap();
        let max_diff = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = expected.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            max_diff / scale <= 0.01,
            "team count=13: max_diff={max_diff} scale={scale}"
        );
    }
}

#[test]
fn avx_vnni_balanced_elementwise_encoded_attention_and_routed_match_scalar() {
    if !CpuKernel::AvxVnni.is_available() {
        return;
    }
    use crate::{
        cpu::Projection,
        ops::{Attention, Batch, Heads, Sequence},
    };

    let s = Cpu::serial(CpuKernel::Scalar);
    let b = Cpu::serial(CpuKernel::AvxVnni);

    // 1. Elementwise (norm, residual_norm, swiglu) and short_conv.
    let width = 64usize;
    let count = 4usize;
    let vals = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 17) % 199) as f32 / 100.0 - 1.0) * 0.5)
            .collect()
    };
    let mut xs = vals(count * width, 1);
    let mut bs = vals(count * width, 2);
    let mut xb = xs.clone();
    let mut bb = bs.clone();
    let w0 = vals(width, 3);
    let w1 = vals(width, 4);
    let mut os = vec![0.0f32; count * width];
    let mut ob = vec![0.0f32; count * width];
    s.residual_norm(&mut xs, &mut bs, [&w0, &w1], 1e-5, count, &mut os)
        .unwrap();
    b.residual_norm(&mut xb, &mut bb, [&w0, &w1], 1e-5, count, &mut ob)
        .unwrap();
    for (u, v) in os.iter().zip(&ob) {
        assert!((u - v).abs() <= 1e-5);
    }
    s.swiglu(&mut xs, &bs, count * width).unwrap();
    b.swiglu(&mut xb, &bb, count * width).unwrap();
    for (u, v) in xs.iter().zip(&xb) {
        assert!((u - v).abs() <= 1e-5);
    }

    let filter = vals(width * 4, 5);
    let mut cs = s.conv_state(width, 4).unwrap();
    let mut cb = b.conv_state(width, 4).unwrap();
    let mut ps = vals(count * width * 3, 6);
    let mut pb = ps.clone();
    let seq = Sequence {
        batch: Batch { start: 0, count },
        ids: &(),
    };
    s.short_conv(&mut cs, seq, width, &filter, &mut ps, &mut os)
        .unwrap();
    b.short_conv(&mut cb, seq, width, &filter, &mut pb, &mut ob)
        .unwrap();
    for (u, v) in os.iter().zip(&ob) {
        assert!((u - v).abs() <= 1e-5);
    }

    // 2. GQA + sliding-window attention (prefill + decode + wrap).
    let h = Heads {
        query: 4,
        kv: 2,
        width: 16,
    };
    let context = 32usize;
    let qn = vals(h.width, 7);
    let kn = vals(h.width, 8);
    let freqs: Vec<_> = (0..h.width / 2).map(|i| 0.9_f32.powi(i as i32)).collect();
    let mut ks = s.kv_state(context, h).unwrap();
    let mut kb = b.kv_state(context, h).unwrap();
    let mut start = 0;
    for n in [10usize, 1, 7, 1] {
        let seq = Sequence {
            batch: Batch { start, count: n },
            ids: &(),
        };
        let mut qs = vals(n * h.query_width(), start + 1);
        let mut ks_in = vals(n * h.kv_width(), start + 2);
        let v = vals(n * h.kv_width(), start + 3);
        let gates = vals(n * h.query, start + 4);
        let mut qb = qs.clone();
        let mut kb_in = ks_in.clone();
        let mut rs = s.rotation_buffer(n * h.width / 2).unwrap();
        let mut rb = b.rotation_buffer(n * h.width / 2).unwrap();
        s.rotations(&freqs, seq, &mut rs).unwrap();
        b.rotations(&freqs, seq, &mut rb).unwrap();
        let mut out_s = vec![0.0; qs.len()];
        let mut out_b = vec![0.0; qs.len()];
        let mut sc_s = vec![0.0; context];
        let mut sc_b = vec![0.0; context];
        s.attention(
            &mut ks,
            Attention {
                sequence: seq,
                heads: h,
                window: Some(8),
                epsilon: 1e-5,
                q_norm: &qn,
                k_norm: &kn,
                rotations: &rs,
                q: &mut qs,
                k: &mut ks_in,
                v: &v,
                gates: &gates,
                output: &mut out_s,
                scores: &mut sc_s,
            },
        )
        .unwrap();
        b.attention(
            &mut kb,
            Attention {
                sequence: seq,
                heads: h,
                window: Some(8),
                epsilon: 1e-5,
                q_norm: &qn,
                k_norm: &kn,
                rotations: &rb,
                q: &mut qb,
                k: &mut kb_in,
                v: &v,
                gates: &gates,
                output: &mut out_b,
                scores: &mut sc_b,
            },
        )
        .unwrap();
        for (u, v) in out_s.iter().zip(&out_b) {
            assert!((u - v).abs() <= 1e-5);
        }
        start += n;
    }

    // 3. Encoded projections (F32, Q4K, Q5_0, Q5K, Q6K, Bf16) + routed MoE.
    for kind in [
        WeightType::F32,
        WeightType::Q4K,
        WeightType::Q5_0,
        WeightType::Q5K,
        WeightType::Q6K,
        WeightType::Bf16,
    ] {
        let (block_vals, block_bytes) = kind.block();
        let cols = block_vals.max(256);
        let rows = 8usize;
        let blocks = rows * (cols / block_vals);
        let mut raw = vec![0u8; blocks * block_bytes];
        for blk in 0..blocks {
            let off = blk * block_bytes;
            match kind {
                WeightType::F32 => {
                    raw[off..off + 4].copy_from_slice(&0.25_f32.to_le_bytes());
                }
                WeightType::Bf16 => {
                    raw[off..off + 2].copy_from_slice(&0x3e80_u16.to_le_bytes());
                }
                WeightType::Q6K => {
                    raw[off + 208..off + 210].copy_from_slice(&0x3c00_u16.to_le_bytes());
                    raw[off + 192] = 1;
                    raw[off] = 3;
                }
                _ => {
                    raw[off..off + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                    if kind == WeightType::Q4K || kind == WeightType::Q5K {
                        raw[off + 4] = 1;
                        raw[off + 16] = 2;
                    } else if kind == WeightType::Q5_0 {
                        raw[off + 6] = 2;
                    }
                }
            }
        }
        let ms = s.matrix(kind, cols, rows, raw.clone()).unwrap();
        let mb = b.matrix(kind, cols, rows, raw).unwrap();
        let x = vals(3 * cols, 9);
        let mut ys = vec![0.0; 3 * rows];
        let mut yb = vec![0.0; 3 * rows];
        for t in 0..3 {
            ms.project(
                &x[t * cols..(t + 1) * cols],
                &mut ys[t * rows..(t + 1) * rows],
            );
        }
        b.project(&mb, &x, &mut yb, 3).unwrap();
        for (u, v) in ys.iter().zip(&yb) {
            assert!((u - v).abs() <= 1e-4, "{kind:?} diff: {u} vs {v}");
        }
    }

    // 4. Routed expert projections (project_varied + project_independent) on AvxVnni vs Scalar.
    let w = 256usize;
    let inner = 16usize;
    let q8_row = |c: u8| {
        let mut r = vec![0u8; (w / 32) * 34];
        for blk in 0..(w / 32) {
            r[blk * 34..blk * 34 + 2].copy_from_slice(&0x3800_u16.to_le_bytes());
            r[blk * 34 + 2] = c;
        }
        r
    };
    let ms0 = s
        .matrix(WeightType::Q8_0, w, inner, q8_row(2).repeat(inner))
        .unwrap();
    let ms1 = s
        .matrix(WeightType::Q8_0, w, inner, q8_row(3).repeat(inner))
        .unwrap();
    let mb0 = b
        .matrix(WeightType::Q8_0, w, inner, q8_row(2).repeat(inner))
        .unwrap();
    let mb1 = b
        .matrix(WeightType::Q8_0, w, inner, q8_row(3).repeat(inner))
        .unwrap();
    let x0 = vals(2 * w, 12);
    let x1 = vals(w, 13);
    let (mut ys0, mut ys1) = (vec![0.0f32; 2 * inner], vec![0.0f32; inner]);
    let (mut yb0, mut yb1) = (vec![0.0f32; 2 * inner], vec![0.0f32; inner]);
    for t in 0..2 {
        ms0.project(
            &x0[t * w..(t + 1) * w],
            &mut ys0[t * inner..(t + 1) * inner],
        );
    }
    ms1.project(&x1, &mut ys1);
    b.project_varied(&mut [
        Projection {
            matrix: &mb0,
            input: &x0,
            output: &mut yb0,
            count: 2,
        },
        Projection {
            matrix: &mb1,
            input: &x1,
            output: &mut yb1,
            count: 1,
        },
    ])
    .unwrap();
    for (es, eb) in [(&ys0, &yb0), (&ys1, &yb1)] {
        let max_d = es
            .iter()
            .zip(eb)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let sc = es.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(max_d / sc <= 0.02, "routed AvxVnni diff {max_d}/{sc}");
    }
    let (mut ds0, mut ds1) = (vec![0.0f32; inner], vec![0.0f32; inner]);
    let (mut db0, mut db1) = (vec![0.0f32; inner], vec![0.0f32; inner]);
    s.project_independent([&ms0, &ms1], [&x0[..w], &x1], [&mut ds0, &mut ds1])
        .unwrap();
    b.project_independent([&mb0, &mb1], [&x0[..w], &x1], [&mut db0, &mut db1])
        .unwrap();
    for (es, eb) in [(&ds0, &db0), (&ds1, &db1)] {
        let max_d = es
            .iter()
            .zip(eb)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let sc = es.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(max_d / sc <= 0.02, "independent AvxVnni diff {max_d}/{sc}");
    }
}
