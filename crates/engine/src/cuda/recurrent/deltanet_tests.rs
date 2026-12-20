//! Parity checks for balanced DeltaNet CUDA kernels against strict F32.

use super::*;
use crate::{CudaCompute, ops::DeviceBackend, ops::Ops};

fn synth(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(1_013_904_223));
            ((x >> 16) as f32 / 32768.0 - 1.0) * scale
        })
        .collect()
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn deltanet_wy_matches_strict_f32() {
    let strict = Cuda::open(0, CudaCompute::F32).unwrap();
    let balanced = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let (count, nk, nv, kd, vd) = (40usize, 2usize, 4usize, 128usize, 128usize);
    let conv_dim = 2 * nk * kd + nv * vd;
    let val_dim = nv * vd;
    let qkv_h = synth(count * conv_dim, 1, 0.5);
    let z_h = synth(count * val_dim, 2, 0.5);
    let beta_h = synth(count * nv, 3, 1.0);
    let alpha_h = synth(count * nv, 4, 1.0);
    let conv_w_h = synth(conv_dim * 4, 5, 0.25);
    let ssm_a_h: Vec<f32> = (0..nv).map(|h| -0.05 - 0.02 * h as f32).collect();
    let dt_b_h = synth(nv, 6, 0.5);
    let norm_w_h = vec![1.0f32; vd];
    let qkv2_h = synth(conv_dim, 7, 0.5);
    let z2_h = synth(val_dim, 8, 0.5);
    let beta2_h = synth(nv, 9, 1.0);
    let alpha2_h = synth(nv, 10, 1.0);

    let run = |dev: &Cuda| -> (Vec<f32>, Vec<f32>) {
        let _g = dev.enter().unwrap();
        let mut st = dev.delta_state(conv_dim, 4, nv, kd, vd).unwrap();
        let up = |v: &[f32]| {
            let b = dev.scratch(v.len()).unwrap();
            b.upload_f32(v).unwrap();
            b
        };
        let (qkv, z, beta, alpha) = (up(&qkv_h), up(&z_h), up(&beta_h), up(&alpha_h));
        let (cw, sa, dt, nw) = (up(&conv_w_h), up(&ssm_a_h), up(&dt_b_h), up(&norm_w_h));
        let mut cs = dev.scratch(count * conv_dim).unwrap();
        let mut out = dev.scratch(count * val_dim).unwrap();
        dev.deltanet(
            &mut st,
            DeltaNet {
                count,
                conv_kernel: 4,
                num_k_heads: nk,
                num_v_heads: nv,
                key_head_dim: kd,
                value_head_dim: vd,
                cyclic_k_heads: false,
                sigmoid_gate: false,
                epsilon: 1e-6,
                qkv_in: &qkv,
                qkv_stride: conv_dim,
                z_in: &z,
                z_stride: val_dim,
                z_offset: 0,
                beta_in: &beta,
                beta_stride: nv,
                beta_offset: 0,
                alpha_in: &alpha,
                alpha_stride: nv,
                alpha_offset: 0,
                conv_weight: &cw,
                ssm_a: &sa,
                dt_bias: &dt,
                norm_weight: &nw,
                conv_scratch: &mut cs,
                output: &mut out,
            },
        )
        .unwrap();
        let mut y1 = vec![0.0f32; count * val_dim];
        out.download_f32(&mut y1).unwrap();
        // Follow-up 1-token step verifies final recurrent state S matches.
        let (qkv2, z2, beta2, alpha2) = (up(&qkv2_h), up(&z2_h), up(&beta2_h), up(&alpha2_h));
        let mut out2 = dev.scratch(val_dim).unwrap();
        dev.deltanet(
            &mut st,
            DeltaNet {
                count: 1,
                conv_kernel: 4,
                num_k_heads: nk,
                num_v_heads: nv,
                key_head_dim: kd,
                value_head_dim: vd,
                cyclic_k_heads: false,
                sigmoid_gate: false,
                epsilon: 1e-6,
                qkv_in: &qkv2,
                qkv_stride: conv_dim,
                z_in: &z2,
                z_stride: val_dim,
                z_offset: 0,
                beta_in: &beta2,
                beta_stride: nv,
                beta_offset: 0,
                alpha_in: &alpha2,
                alpha_stride: nv,
                alpha_offset: 0,
                conv_weight: &cw,
                ssm_a: &sa,
                dt_bias: &dt,
                norm_weight: &nw,
                conv_scratch: &mut cs,
                output: &mut out2,
            },
        )
        .unwrap();
        let mut y2 = vec![0.0f32; val_dim];
        out2.download_f32(&mut y2).unwrap();
        (y1, y2)
    };

    let (s1, s2) = run(&strict);
    let (b1, b2) = run(&balanced);
    for (label, a, b) in [("prefill_40", &s1, &b1), ("followup_state", &s2, &b2)] {
        let max_diff = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let scale = a.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            max_diff / scale <= 0.01,
            "{label}: max_diff={max_diff} scale={scale} rel={}",
            max_diff / scale
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn deltanet_multi_snap_matches_serial_decode_bit_exact() {
    let dev = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = dev.enter().unwrap();
    let (count, nk, nv, kd, vd) = (3usize, 2usize, 4usize, 128usize, 128usize);
    let conv_dim = 2 * nk * kd + nv * vd;
    let val_dim = nv * vd;
    let qkv_h = synth(count * conv_dim, 11, 0.5);
    let z_h = synth(count * val_dim, 12, 0.5);
    let beta_h = synth(count * nv, 13, 1.0);
    let alpha_h = synth(count * nv, 14, 1.0);
    let conv_w_h = synth(conv_dim * 4, 15, 0.25);
    let ssm_a_h: Vec<f32> = (0..nv).map(|h| -0.05 - 0.02 * h as f32).collect();
    let dt_b_h = synth(nv, 16, 0.5);
    let norm_w_h = vec![1.0f32; vd];
    let up = |v: &[f32]| {
        let b = dev.scratch(v.len()).unwrap();
        b.upload_f32(v).unwrap();
        b
    };
    let (cw, sa, dt, nw) = (up(&conv_w_h), up(&ssm_a_h), up(&dt_b_h), up(&norm_w_h));

    for f32_state in [true, false] {
        // 1. Serial 3x count=1 decode + snapshots.
        let mut st_ref = dev
            .allocate_delta_state(conv_dim, 4, nv, kd, vd, f32_state)
            .unwrap();
        let mut s0_ref = dev
            .allocate_delta_state(conv_dim, 4, nv, kd, vd, f32_state)
            .unwrap();
        let mut s1_ref = dev
            .allocate_delta_state(conv_dim, 4, nv, kd, vd, f32_state)
            .unwrap();
        let mut cs = dev.scratch(count * conv_dim).unwrap();
        let mut out_ref = Vec::with_capacity(count * val_dim);
        for t in 0..count {
            let qkv_t = up(&qkv_h[t * conv_dim..(t + 1) * conv_dim]);
            let z_t = up(&z_h[t * val_dim..(t + 1) * val_dim]);
            let b_t = up(&beta_h[t * nv..(t + 1) * nv]);
            let a_t = up(&alpha_h[t * nv..(t + 1) * nv]);
            let mut out_t = dev.scratch(val_dim).unwrap();
            dev.run_deltanet(
                &mut st_ref,
                DeltaNet {
                    count: 1,
                    conv_kernel: 4,
                    num_k_heads: nk,
                    num_v_heads: nv,
                    key_head_dim: kd,
                    value_head_dim: vd,
                    cyclic_k_heads: true,
                    sigmoid_gate: true,
                    epsilon: 1e-6,
                    qkv_in: &qkv_t,
                    qkv_stride: conv_dim,
                    z_in: &z_t,
                    z_stride: val_dim,
                    z_offset: 0,
                    beta_in: &b_t,
                    beta_stride: nv,
                    beta_offset: 0,
                    alpha_in: &a_t,
                    alpha_stride: nv,
                    alpha_offset: 0,
                    conv_weight: &cw,
                    ssm_a: &sa,
                    dt_bias: &dt,
                    norm_weight: &nw,
                    conv_scratch: &mut cs,
                    output: &mut out_t,
                },
            )
            .unwrap();
            let mut row = vec![0.0f32; val_dim];
            out_t.download_f32(&mut row).unwrap();
            out_ref.extend_from_slice(&row);
            if t == 0 {
                s0_ref.copy_from(&st_ref).unwrap();
            } else if t == 1 {
                s1_ref.copy_from(&st_ref).unwrap();
            }
        }

        // 2. Fused 1-pass `run_deltanet_multi_snap`.
        let mut st_fus = dev
            .allocate_delta_state(conv_dim, 4, nv, kd, vd, f32_state)
            .unwrap();
        let mut s0_fus = dev
            .allocate_delta_state(conv_dim, 4, nv, kd, vd, f32_state)
            .unwrap();
        let mut s1_fus = dev
            .allocate_delta_state(conv_dim, 4, nv, kd, vd, f32_state)
            .unwrap();
        let (qkv, z, beta, alpha) = (up(&qkv_h), up(&z_h), up(&beta_h), up(&alpha_h));
        let mut out_fus = dev.scratch(count * val_dim).unwrap();
        dev.run_deltanet_multi_snap(
            &mut st_fus,
            DeltaNet {
                count,
                conv_kernel: 4,
                num_k_heads: nk,
                num_v_heads: nv,
                key_head_dim: kd,
                value_head_dim: vd,
                cyclic_k_heads: true,
                sigmoid_gate: true,
                epsilon: 1e-6,
                qkv_in: &qkv,
                qkv_stride: conv_dim,
                z_in: &z,
                z_stride: val_dim,
                z_offset: 0,
                beta_in: &beta,
                beta_stride: nv,
                beta_offset: 0,
                alpha_in: &alpha,
                alpha_stride: nv,
                alpha_offset: 0,
                conv_weight: &cw,
                ssm_a: &sa,
                dt_bias: &dt,
                norm_weight: &nw,
                conv_scratch: &mut cs,
                output: &mut out_fus,
            },
            Some(&mut s0_fus),
            Some(&mut s1_fus),
        )
        .unwrap();
        let mut got = vec![0.0f32; count * val_dim];
        out_fus.download_f32(&mut got).unwrap();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "f32_state={f32_state}: fused multi-snap output drifted from serial decode"
        );
        for (name, a, b) in [
            ("snap0", &s0_fus, &s0_ref),
            ("snap1", &s1_fus, &s1_ref),
            ("final", &st_fus, &st_ref),
        ] {
            let mut ca = vec![0_u32; a.conv_buf().len()];
            let mut cb = vec![0_u32; b.conv_buf().len()];
            a.conv_buf().download_ids(&mut ca).unwrap();
            b.conv_buf().download_ids(&mut cb).unwrap();
            assert_eq!(ca, cb, "f32_state={f32_state} {name} conv mismatch");
            let mut ra = vec![0_u32; a.recurrent_buf().len()];
            let mut rb = vec![0_u32; b.recurrent_buf().len()];
            a.recurrent_buf().download_ids(&mut ra).unwrap();
            b.recurrent_buf().download_ids(&mut rb).unwrap();
            assert_eq!(ra, rb, "f32_state={f32_state} {name} recurrent mismatch");
        }
    }
}
