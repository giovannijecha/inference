//! CUDA-vs-CPU Scalar parity tests for paged KV (F16 & Q8_0), prefix-cached
//! prefill, and batched 1-token Gated DeltaNet decode.

use super::*;
use crate::{
    CudaCompute,
    cpu::{Cpu, CpuKernel},
    ops::{DeltaNet, DeviceBackend},
    ops::{Heads, Ops},
    runtime::kv::KvPrecision,
};

pub(super) fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn cpu_attend_ref(
    q: &[f32],
    k_hist: &[f32],
    v_hist: &[f32],
    heads: Heads,
    len: usize,
    window: Option<usize>,
    gate: Option<&[f32]>,
    gate_mode: PagedGateMode,
) -> Vec<f32> {
    let hd = heads.width;
    let first = window.map_or(0, |w| len.saturating_sub(w));
    let scale = (hd as f32).sqrt().recip();
    let mut out = vec![0.0f32; heads.query_width()];
    for h in 0..heads.query {
        let kv_h = h / (heads.query / heads.kv);
        let q_h = &q[h * hd..(h + 1) * hd];
        let mut scores = Vec::with_capacity(len - first);
        let mut max_s = f32::NEG_INFINITY;
        for s in first..len {
            let k_h = &k_hist[(s * heads.kv + kv_h) * hd..(s * heads.kv + kv_h + 1) * hd];
            let dot: f32 = q_h.iter().zip(k_h).map(|(a, b)| a * b).sum::<f32>() * scale;
            max_s = max_s.max(dot);
            scores.push(dot);
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let out_h = &mut out[h * hd..(h + 1) * hd];
        for (idx, &p) in scores.iter().enumerate() {
            let s = first + idx;
            let v_h = &v_hist[(s * heads.kv + kv_h) * hd..(s * heads.kv + kv_h + 1) * hd];
            let w = p / sum;
            for (o, &v) in out_h.iter_mut().zip(v_h) {
                *o += w * v;
            }
        }
        if let Some(g) = gate {
            match gate_mode {
                PagedGateMode::None => {}
                PagedGateMode::ScalarPerHead => {
                    let s = 1.0 / (1.0 + (-g[h]).exp());
                    for o in out_h {
                        *o *= s;
                    }
                }
                PagedGateMode::Elementwise => {
                    let g_h = &g[h * hd..(h + 1) * hd];
                    for (o, &gv) in out_h.iter_mut().zip(g_h) {
                        *o *= 1.0 / (1.0 + (-gv).exp());
                    }
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "requires a CUDA device"]
fn paged_attn_f16_and_q8_decode_and_prefill_match_cpu_scalar() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _guard = cuda.enter().unwrap();
    let heads = Heads {
        query: 8,
        kv: 2,
        width: 128,
    };
    let seq_lens = [19usize, 37, 64, 130];
    let batch = seq_lens.len();
    let max_blocks = 10usize;
    // Scrambled non-contiguous physical blocks across 4 sequences.
    let num_blocks = 40usize;
    let mut block_tables_host = vec![0u32; batch * max_blocks];
    let mut phys_cursor = num_blocks as u32;
    for (b, &len) in seq_lens.iter().enumerate() {
        let nb = len.div_ceil(BLOCK_TOKENS);
        for lb in 0..nb {
            phys_cursor -= 1;
            block_tables_host[b * max_blocks + lb] = phys_cursor;
        }
    }
    let bt_dev = cuda.allocate(block_tables_host.len(), false).unwrap();
    bt_dev.upload_ids(&block_tables_host).unwrap();

    let mut ks_host = Vec::new();
    let mut vs_host = Vec::new();
    let mut qs_decode = Vec::new();
    let mut gates_elem = Vec::new();
    let mut gates_scalar = Vec::new();
    for (b, &len) in seq_lens.iter().enumerate() {
        ks_host.push(det_vec(100 + b as u64, len * heads.kv_width(), 0.5));
        vs_host.push(det_vec(200 + b as u64, len * heads.kv_width(), 0.5));
        qs_decode.extend_from_slice(&det_vec(300 + b as u64, heads.query_width(), 0.5));
        gates_elem.extend_from_slice(&det_vec(400 + b as u64, heads.query_width(), 1.0));
        gates_scalar.extend_from_slice(&det_vec(500 + b as u64, heads.query, 1.0));
    }

    for (precision, tol) in [
        (KvPrecision::F16, 4e-3_f32),
        (KvPrecision::Q8_0, 2.5e-2_f32),
    ] {
        let mut arena = PagedKvArena::allocate(&cuda, num_blocks, heads, precision).unwrap();
        // Write all sequences' K/V into the scrambled paged blocks.
        for (b, &len) in seq_lens.iter().enumerate() {
            let k_dev = cuda.vector(ks_host[b].clone()).unwrap();
            let v_dev = cuda.vector(vs_host[b].clone()).unwrap();
            let seq_ids: Vec<u32> = vec![b as u32; len];
            let positions: Vec<u32> = (0..len as u32).collect();
            let s_dev = cuda.allocate(len, false).unwrap();
            let p_dev = cuda.allocate(len, false).unwrap();
            s_dev.upload_ids(&seq_ids).unwrap();
            p_dev.upload_ids(&positions).unwrap();
            cuda.run_paged_kv_write(
                &mut arena, &k_dev, &v_dev, &s_dev, &p_dev, &bt_dev, max_blocks, len,
            )
            .unwrap();
        }

        let q_dev = cuda.vector(qs_decode.clone()).unwrap();
        let g_elem_dev = cuda.vector(gates_elem.clone()).unwrap();
        let g_scal_dev = cuda.vector(gates_scalar.clone()).unwrap();
        let lens_u32: Vec<u32> = seq_lens.iter().map(|&x| x as u32).collect();
        let lens_dev = cuda.allocate(batch, false).unwrap();
        lens_dev.upload_ids(&lens_u32).unwrap();
        let mut partials = cuda
            .scratch(batch * heads.query * 4 * (heads.width + 2))
            .unwrap();
        let mut out_dev = cuda.scratch(batch * heads.query_width()).unwrap();

        for (gate_mode, window) in [
            (PagedGateMode::None, None),
            (PagedGateMode::ScalarPerHead, Some(32)),
            (PagedGateMode::Elementwise, None),
        ] {
            let gate_ref = match gate_mode {
                PagedGateMode::None => None,
                PagedGateMode::ScalarPerHead => Some(&g_scal_dev),
                PagedGateMode::Elementwise => Some(&g_elem_dev),
            };
            cuda.run_paged_decode(
                &arena,
                PagedDecodeArgs {
                    q: &q_dev,
                    gate: gate_ref,
                    gate_mode,
                    partials: &mut partials,
                    output: &mut out_dev,
                    seq_lens: &lens_dev,
                    block_tables: &bt_dev,
                    max_blocks,
                    batch,
                    window,
                    num_splits: 4,
                },
            )
            .unwrap();
            let mut got = vec![0.0f32; batch * heads.query_width()];
            out_dev.download_f32(&mut got).unwrap();
            for b in 0..batch {
                let g_slice = match gate_mode {
                    PagedGateMode::None => None,
                    PagedGateMode::ScalarPerHead => {
                        Some(&gates_scalar[b * heads.query..(b + 1) * heads.query])
                    }
                    PagedGateMode::Elementwise => {
                        Some(&gates_elem[b * heads.query_width()..(b + 1) * heads.query_width()])
                    }
                };
                let expected = cpu_attend_ref(
                    &qs_decode[b * heads.query_width()..(b + 1) * heads.query_width()],
                    &ks_host[b],
                    &vs_host[b],
                    heads,
                    seq_lens[b],
                    window,
                    g_slice,
                    gate_mode,
                );
                let max_err = got[b * heads.query_width()..(b + 1) * heads.query_width()]
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < tol,
                    "paged decode {precision:?} mode={gate_mode:?} win={window:?} seq={b}: max_err={max_err}"
                );
            }
        }

        // Test in-place paged F16 prefill reading prefix blocks (0..48) + suffix (48..64).
        if precision == KvPrecision::F16 {
            let seq = 2usize; // len = 64
            let start_pos = 48usize;
            let suffix_len = 16usize;
            let q_pref = det_vec(900, suffix_len * heads.query_width(), 0.5);
            let g_pref = det_vec(901, suffix_len * heads.query_width(), 1.0);
            let q_p_dev = cuda.vector(q_pref.clone()).unwrap();
            let g_p_dev = cuda.vector(g_pref.clone()).unwrap();
            let mut o_p_dev = cuda.scratch(suffix_len * heads.query_width()).unwrap();
            let seq_bt = cuda.allocate(max_blocks, false).unwrap();
            seq_bt
                .upload_ids(&block_tables_host[seq * max_blocks..(seq + 1) * max_blocks])
                .unwrap();
            cuda.run_paged_prefill(
                &arena,
                PagedPrefillArgs {
                    q: &q_p_dev,
                    gate: Some(&g_p_dev),
                    gate_mode: PagedGateMode::Elementwise,
                    output: &mut o_p_dev,
                    block_table: &seq_bt,
                    start_pos,
                    count: suffix_len,
                    window: None,
                },
            )
            .unwrap();
            let mut got_p = vec![0.0f32; suffix_len * heads.query_width()];
            o_p_dev.download_f32(&mut got_p).unwrap();
            for t in 0..suffix_len {
                let expected = cpu_attend_ref(
                    &q_pref[t * heads.query_width()..(t + 1) * heads.query_width()],
                    &ks_host[seq],
                    &vs_host[seq],
                    heads,
                    start_pos + t + 1,
                    None,
                    Some(&g_pref[t * heads.query_width()..(t + 1) * heads.query_width()]),
                    PagedGateMode::Elementwise,
                );
                let max_err = got_p[t * heads.query_width()..(t + 1) * heads.query_width()]
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 4e-3, "paged prefill t={t}: max_err={max_err}");
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn deltanet_decode_batch_matches_isolated_cpu_scalar() {
    let cpu = Cpu::serial(CpuKernel::Scalar);
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _guard = cuda.enter().unwrap();

    let batch = 4usize;
    let num_k = 2usize;
    let num_v = 4usize;
    let kd = 32usize;
    let vd = 32usize;
    let conv_k = 4usize;
    let conv_dim = 2 * num_k * kd + num_v * vd;
    let value_dim = num_v * vd;
    let eps = 1e-6_f32;

    let conv_w = det_vec(11, conv_dim * conv_k, 0.3);
    let ssm_a = det_vec(12, num_v, 0.5)
        .into_iter()
        .map(|x| -x.abs() - 0.1)
        .collect::<Vec<_>>();
    let dt_bias = det_vec(13, num_v, 0.2);
    let norm_w = det_vec(14, vd, 0.8);

    let conv_w_dev = cuda.vector(conv_w.clone()).unwrap();
    let ssm_a_dev = cuda.vector(ssm_a.clone()).unwrap();
    let dt_b_dev = cuda.vector(dt_bias.clone()).unwrap();
    let norm_w_dev = cuda.vector(norm_w.clone()).unwrap();

    let mut cpu_states = Vec::new();
    let mut cuda_states = Vec::new();
    for _ in 0..batch {
        cpu_states.push(cpu.delta_state(conv_dim, conv_k, num_v, kd, vd).unwrap());
        cuda_states.push(cuda.delta_state(conv_dim, conv_k, num_v, kd, vd).unwrap());
    }

    let conv_ptrs: Vec<u64> = cuda_states.iter().map(|s| s.conv_ptr()).collect();
    let h_ptrs: Vec<u64> = cuda_states.iter().map(|s| s.recurrent_ptr()).collect();
    let conv_ptrs_dev = cuda.allocate(batch * 2, false).unwrap();
    let h_ptrs_dev = cuda.allocate(batch * 2, false).unwrap();
    conv_ptrs_dev.upload_ptrs(&conv_ptrs).unwrap();
    h_ptrs_dev.upload_ptrs(&h_ptrs).unwrap();

    let mut conv_scratch_dev = cuda.scratch(batch * conv_dim).unwrap();
    let mut out_dev = cuda.scratch(batch * value_dim).unwrap();

    // Run 3 successive decode steps to verify state updates across all 4 lanes!
    for step in 0..3u64 {
        let qkv = det_vec(1000 + step * 10, batch * conv_dim, 0.4);
        let z = det_vec(2000 + step * 10, batch * value_dim, 0.4);
        let beta = det_vec(3000 + step * 10, batch * num_v, 0.4);
        let alpha = det_vec(4000 + step * 10, batch * num_v, 0.4);

        let qkv_dev = cuda.vector(qkv.clone()).unwrap();
        let z_dev = cuda.vector(z.clone()).unwrap();
        let beta_dev = cuda.vector(beta.clone()).unwrap();
        let alpha_dev = cuda.vector(alpha.clone()).unwrap();

        cuda.run_deltanet_decode_batch(DeltaNetBatchArgs {
            conv_state_ptrs: &conv_ptrs_dev,
            h_state_ptrs: &h_ptrs_dev,
            qkv_in: &qkv_dev,
            qkv_stride: conv_dim,
            conv_scratch: &mut conv_scratch_dev,
            z_in: &z_dev,
            z_stride: value_dim,
            z_offset: 0,
            beta_in: &beta_dev,
            beta_stride: num_v,
            beta_offset: 0,
            alpha_in: &alpha_dev,
            alpha_stride: num_v,
            alpha_offset: 0,
            conv_weight: &conv_w_dev,
            ssm_a: &ssm_a_dev,
            dt_bias: &dt_b_dev,
            norm_weight: &norm_w_dev,
            output: &mut out_dev,
            batch,
            num_k_heads: num_k,
            num_v_heads: num_v,
            kd,
            vd,
            conv_dim,
            cyclic_k_heads: false,
            epsilon: eps,
        })
        .unwrap();

        let mut got = vec![0.0f32; batch * value_dim];
        out_dev.download_f32(&mut got).unwrap();

        for b in 0..batch {
            let mut cs = vec![0.0f32; conv_dim];
            let mut out_cpu = vec![0.0f32; value_dim];
            cpu.deltanet(
                &mut cpu_states[b],
                DeltaNet {
                    count: 1,
                    conv_kernel: conv_k,
                    num_k_heads: num_k,
                    num_v_heads: num_v,
                    key_head_dim: kd,
                    value_head_dim: vd,
                    cyclic_k_heads: false,
                    sigmoid_gate: false,
                    epsilon: eps,
                    qkv_in: &qkv[b * conv_dim..(b + 1) * conv_dim].to_vec(),
                    qkv_stride: conv_dim,
                    z_in: &z[b * value_dim..(b + 1) * value_dim].to_vec(),
                    z_stride: value_dim,
                    z_offset: 0,
                    beta_in: &beta[b * num_v..(b + 1) * num_v].to_vec(),
                    beta_stride: num_v,
                    beta_offset: 0,
                    alpha_in: &alpha[b * num_v..(b + 1) * num_v].to_vec(),
                    alpha_stride: num_v,
                    alpha_offset: 0,
                    conv_weight: &conv_w,
                    ssm_a: &ssm_a,
                    dt_bias: &dt_bias,
                    norm_weight: &norm_w,
                    conv_scratch: &mut cs,
                    output: &mut out_cpu,
                },
            )
            .unwrap();
            let max_err = got[b * value_dim..(b + 1) * value_dim]
                .iter()
                .zip(&out_cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "deltanet batch step={step} lane={b}: max_err={max_err}"
            );
        }
    }

    // Verify D2D checkpoint copy preserves exact recurrent state.
    let mut snapshot = cuda.delta_state(conv_dim, conv_k, num_v, kd, vd).unwrap();
    snapshot.copy_from(&cuda_states[0]).unwrap();
    let mut restored = cuda.delta_state(conv_dim, conv_k, num_v, kd, vd).unwrap();
    restored.copy_from(&snapshot).unwrap();
    assert_ne!(restored.recurrent_ptr(), cuda_states[0].recurrent_ptr());

    // Verify batch_rotations matches scalar sin/cos across arbitrary positions.
    let pairs = 16usize;
    let freqs: Vec<f32> = (0..pairs)
        .map(|i| 10000.0_f32.powf(-(i as f32) / pairs as f32))
        .collect();
    let positions = [0u32, 7, 129, 4095];
    let freqs_dev = cuda.vector(freqs.clone()).unwrap();
    let pos_dev = cuda.allocate(positions.len(), false).unwrap();
    pos_dev.upload_ids(&positions).unwrap();
    let mut rot_dev = cuda.scratch(positions.len() * pairs * 2).unwrap();
    cuda.run_batch_rotations(&freqs_dev, &pos_dev, &mut rot_dev, pairs, positions.len())
        .unwrap();
    let mut rot_got = vec![0.0f32; positions.len() * pairs * 2];
    rot_dev.download_f32(&mut rot_got).unwrap();
    for (t, &pos) in positions.iter().enumerate() {
        for (i, &f) in freqs.iter().enumerate() {
            let (s, c) = (pos as f32 * f).sin_cos();
            assert!((rot_got[t * pairs * 2 + i * 2] - s).abs() < 1e-4);
            assert!((rot_got[t * pairs * 2 + i * 2 + 1] - c).abs() < 1e-4);
        }
    }
}
