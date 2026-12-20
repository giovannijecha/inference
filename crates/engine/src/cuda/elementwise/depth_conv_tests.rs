//! CUDA-vs-CPU scalar parity tests for Block AttnRes, low-rank loop mixing,
//! causal static/dynamic short convolutions, head L2-clip/RMSNorm/tau, gate, softcap.

use crate::{CudaCompute, cuda::Cuda, ops::Ops};

fn det(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn rms_unweighted(x: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean_sq + eps).sqrt().recip();
    x.iter().map(|v| v * inv).collect()
}

#[test]
#[ignore = "requires a CUDA device"]
fn depth_attn_res_and_loop_ctrl_match_cpu_scalar() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = cuda.enter().unwrap();

    let (w, count, stride, n_bank, nq, eps) = (128, 4, 6, 3, 3, 1e-6_f32);
    let bank = det(11, n_bank * stride * w, 0.8);
    let partial = det(22, count * w, 0.7);
    let queries = det(33, nq * w, 0.6);

    let d_bank = cuda.scratch(bank.len()).unwrap();
    let d_part = cuda.scratch(partial.len()).unwrap();
    let d_q = cuda.scratch(queries.len()).unwrap();
    let mut d_out = cuda.scratch(nq * count * w).unwrap();
    d_bank.upload_f32(&bank).unwrap();
    d_part.upload_f32(&partial).unwrap();
    d_q.upload_f32(&queries).unwrap();

    // Multi-bank + partial + 3 queries
    cuda.run_attn_res_mix(
        &d_bank,
        Some(&d_part),
        &d_q,
        &mut d_out,
        w,
        count,
        stride,
        n_bank,
        nq,
        eps,
    )
    .unwrap();
    let mut got = vec![0.0f32; nq * count * w];
    d_out.download_f32(&mut got).unwrap();

    let mut max_err = 0.0f32;
    for t in 0..count {
        let mut keys = Vec::new();
        for s in 0..n_bank {
            let off = (s * stride + t) * w;
            keys.push(rms_unweighted(&bank[off..off + w], eps));
        }
        keys.push(rms_unweighted(&partial[t * w..(t + 1) * w], eps));
        for q in 0..nq {
            let qv = &queries[q * w..(q + 1) * w];
            let inv_sw = (w as f32).sqrt().recip();
            let logits: Vec<f32> = keys
                .iter()
                .map(|k| qv.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * inv_sw)
                .collect();
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for c in 0..w {
                let exp_v: f32 = keys.iter().zip(&exps).map(|(k, e)| k[c] * (e / sum)).sum();
                max_err = max_err.max((got[(q * count + t) * w + c] - exp_v).abs());
            }
        }
    }
    assert!(max_err < 1e-5, "attn_res_mix max_err={max_err}");

    // Single-source bank (no partial): must equal unweighted RMSNorm
    let mut d_one = cuda.scratch(count * w).unwrap();
    cuda.run_attn_res_mix(&d_bank, None, &d_q, &mut d_one, w, count, stride, 1, 1, eps)
        .unwrap();
    let mut got_one = vec![0.0f32; count * w];
    d_one.download_f32(&mut got_one).unwrap();
    for t in 0..count {
        let ref_v = rms_unweighted(&bank[t * w..(t + 1) * w], eps);
        for c in 0..w {
            assert!((got_one[t * w + c] - ref_v[c]).abs() < 1e-5);
        }
    }

    // pack_unorm_pair + loop_ctrl_apply
    let h = det(44, count * w, 0.9);
    let m = det(55, count * w, 0.9);
    let fg = det(66, count * w, 0.5);
    let gn = det(77, count * w, 0.5);
    let mut d_h = cuda.scratch(h.len()).unwrap();
    let d_m = cuda.scratch(m.len()).unwrap();
    let d_fg = cuda.scratch(fg.len()).unwrap();
    let d_gn = cuda.scratch(gn.len()).unwrap();
    let mut d_pair = cuda.scratch(count * 2 * w).unwrap();
    d_h.upload_f32(&h).unwrap();
    d_m.upload_f32(&m).unwrap();
    d_fg.upload_f32(&fg).unwrap();
    d_gn.upload_f32(&gn).unwrap();
    cuda.run_pack_unorm_pair(&d_h, &d_m, &mut d_pair, w, count, eps)
        .unwrap();
    let mut got_pair = vec![0.0f32; count * 2 * w];
    d_pair.download_f32(&mut got_pair).unwrap();
    for t in 0..count {
        let rh = rms_unweighted(&h[t * w..(t + 1) * w], eps);
        let rm = rms_unweighted(&m[t * w..(t + 1) * w], eps);
        for c in 0..w {
            assert!((got_pair[t * 2 * w + c] - rh[c]).abs() < 1e-5);
            assert!((got_pair[t * 2 * w + w + c] - rm[c]).abs() < 1e-5);
        }
    }
    cuda.run_loop_ctrl_apply(&mut d_h, &d_m, &d_fg, &d_gn, count * w)
        .unwrap();
    let mut got_h = vec![0.0f32; count * w];
    d_h.download_f32(&mut got_h).unwrap();
    for i in 0..count * w {
        let exp = (1.0 - fg[i].tanh()) * h[i] + gn[i].tanh() * m[i];
        assert!((got_h[i] - exp).abs() < 1e-5);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn causal_short_conv_static_dynamic_and_batch_match_cpu_scalar() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = cuda.enter().unwrap();

    let (num_h, hd, lc) = (4, 32, 4);
    let ch = num_h * hd;
    let sw = det(101, ch * lc, 0.4);
    let d_sw = cuda.scratch(sw.len()).unwrap();
    d_sw.upload_f32(&sw).unwrap();

    // Test both static (dyn=false) and dynamic (dyn=true)
    for is_dyn in [false, true] {
        let count = 5;
        let inp = det(200 + u64::from(is_dyn), count * ch, 0.7);
        let dw = det(300 + u64::from(is_dyn), count * num_h * lc, 0.3);
        let d_inp = cuda.scratch(inp.len()).unwrap();
        let d_dw = cuda.scratch(dw.len()).unwrap();
        let mut d_state = cuda.scratch((lc - 1) * ch).unwrap();
        let mut d_out = cuda.scratch(count * ch).unwrap();
        d_inp.upload_f32(&inp).unwrap();
        d_dw.upload_f32(&dw).unwrap();
        d_state.clear().unwrap();

        cuda.run_sconv_causal_seq(
            &d_inp,
            &mut d_state,
            &d_sw,
            is_dyn.then_some(&d_dw),
            &mut d_out,
            ch,
            count,
            lc,
            hd,
        )
        .unwrap();
        let mut got = vec![0.0f32; count * ch];
        d_out.download_f32(&mut got).unwrap();

        let div = if is_dyn {
            (1.0 + 2.0 * lc as f32).sqrt()
        } else {
            (1.0 + lc as f32).sqrt()
        };
        let mut hist = vec![0.0f32; (lc - 1) * ch];
        for t in 0..count {
            for c in 0..ch {
                let h = c / hd;
                let mut acc = inp[t * ch + c];
                for k in 0..lc {
                    let lag = lc - 1 - k;
                    let xv = if lag == 0 {
                        inp[t * ch + c]
                    } else {
                        hist[(lc - 1 - lag) * ch + c]
                    };
                    let wk = sw[c * lc + k]
                        + if is_dyn {
                            dw[(t * num_h + h) * lc + lag]
                        } else {
                            0.0
                        };
                    acc += wk * xv;
                }
                assert!((got[t * ch + c] - acc / div).abs() < 1e-5);
            }
            for s in 0..lc - 2 {
                hist.copy_within((s + 1) * ch..(s + 2) * ch, s * ch);
            }
            hist[(lc - 2) * ch..].copy_from_slice(&inp[t * ch..(t + 1) * ch]);
        }

        // Batched 1-token step on seq_id = 0 continuing directly from committed state
        let next_in = det(400 + u64::from(is_dyn), ch, 0.7);
        let next_dw = det(500 + u64::from(is_dyn), num_h * lc, 0.3);
        let d_nin = cuda.scratch(ch).unwrap();
        let d_ndw = cuda.scratch(next_dw.len()).unwrap();
        let d_sids = cuda.allocate(1, false).unwrap();
        let mut d_nout = cuda.scratch(ch).unwrap();
        d_nin.upload_f32(&next_in).unwrap();
        d_ndw.upload_f32(&next_dw).unwrap();
        d_sids.upload_bytes(&0u32.to_ne_bytes()).unwrap();
        cuda.run_sconv_causal_batch(
            &d_nin,
            &mut d_state,
            &d_sw,
            is_dyn.then_some(&d_ndw),
            &d_sids,
            &mut d_nout,
            ch,
            1,
            lc,
            hd,
        )
        .unwrap();
        let mut got_n = vec![0.0f32; ch];
        d_nout.download_f32(&mut got_n).unwrap();
        for c in 0..ch {
            let h = c / hd;
            let mut acc = next_in[c];
            for k in 0..lc {
                let lag = lc - 1 - k;
                let xv = if lag == 0 {
                    next_in[c]
                } else {
                    hist[(lc - 1 - lag) * ch + c]
                };
                let wk = sw[c * lc + k] + if is_dyn { next_dw[h * lc + lag] } else { 0.0 };
                acc += wk * xv;
            }
            assert!((got_n[c] - acc / div).abs() < 1e-5);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn head_clip_tau_rms_gate_softcap_match_cpu_scalar() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = cuda.enter().unwrap();

    let (nh, hd, count, clip, eps, floor, alpha) = (6, 64, 3, 2.5_f32, 1e-6_f32, 64usize, 0.1_f32);
    let vec_in = det(701, count * nh * hd, 1.5);
    let sw = det(702, nh * hd, 1.2);
    let pos: [u32; 3] = [10, 63, 200];

    let mut d_vec = cuda.scratch(vec_in.len()).unwrap();
    let d_sw = cuda.scratch(sw.len()).unwrap();
    let d_pos = cuda.allocate(3, false).unwrap();
    d_vec.upload_f32(&vec_in).unwrap();
    d_sw.upload_f32(&sw).unwrap();
    let pb: Vec<u8> = pos.iter().flat_map(|p| p.to_ne_bytes()).collect();
    d_pos.upload_bytes(&pb).unwrap();

    cuda.run_head_l2_clip_scale_tau(
        &mut d_vec,
        Some(&d_sw),
        Some(&d_pos),
        nh,
        hd,
        count,
        clip,
        eps,
        floor,
        alpha,
    )
    .unwrap();
    let mut got = vec![0.0f32; vec_in.len()];
    d_vec.download_f32(&mut got).unwrap();
    for (t, &p) in pos.iter().enumerate().take(count) {
        let ratio = (p + 1) as f32 / floor as f32;
        let tau = if ratio > 1.0 {
            1.0 + alpha * ratio.ln()
        } else {
            1.0
        };
        for h in 0..nh {
            let off = (t * nh + h) * hd;
            let scaled: Vec<f32> = (0..hd).map(|d| vec_in[off + d] * sw[h * hd + d]).collect();
            let norm = scaled.iter().map(|v| v * v).sum::<f32>().sqrt();
            let fac = (clip / (norm + eps)).min(1.0) * tau;
            for d in 0..hd {
                assert!((got[off + d] - scaled[d] * fac).abs() < 1e-5);
            }
        }
    }

    // head_rms_norm_inplace
    d_vec.upload_f32(&vec_in).unwrap();
    cuda.run_head_rms_norm_inplace(&mut d_vec, nh, hd, count, eps)
        .unwrap();
    d_vec.download_f32(&mut got).unwrap();
    for t in 0..count {
        for h in 0..nh {
            let off = (t * nh + h) * hd;
            let ref_h = rms_unweighted(&vec_in[off..off + hd], eps);
            for d in 0..hd {
                assert!((got[off + d] - ref_h[d]).abs() < 1e-5);
            }
        }
    }

    // apply_sigmoid_gate & logit_softcap
    let gate = det(703, vec_in.len(), 2.0);
    let d_gate = cuda.scratch(gate.len()).unwrap();
    d_gate.upload_f32(&gate).unwrap();
    d_vec.upload_f32(&vec_in).unwrap();
    cuda.run_apply_sigmoid_gate(&mut d_vec, &d_gate, vec_in.len())
        .unwrap();
    d_vec.download_f32(&mut got).unwrap();
    for i in 0..vec_in.len() {
        let exp = vec_in[i] / (1.0 + (-gate[i]).exp());
        assert!((got[i] - exp).abs() < 1e-5);
    }

    let cap = 30.0_f32;
    let logits = det(704, 512, 40.0);
    let mut d_log = cuda.scratch(512).unwrap();
    d_log.upload_f32(&logits).unwrap();
    cuda.run_logit_softcap(&mut d_log, 512, cap).unwrap();
    let mut got_l = vec![0.0f32; 512];
    d_log.download_f32(&mut got_l).unwrap();
    for i in 0..512 {
        assert!((got_l[i] - cap * (logits[i] / cap).tanh()).abs() < 1e-4);
    }
}
