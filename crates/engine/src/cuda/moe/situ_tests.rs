//! CUDA-vs-CPU scalar parity tests for sigmoid+bias top-K SiTU routed MoE across
//! NVFP4 (with per-expert scales) and Q8_0, covering strict F32, balanced dp4a,
//! balanced dp4a_bucket (GPU LRU hit/miss overlap), and streaming TF32 Tensor Core.

use super::*;
use crate::{
    CudaCompute,
    cpu::{Cpu, CpuKernel},
    cuda::Cuda,
    ops::{Ops, WeightType},
};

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

fn synth_nvfp4_matrix(seed: u64, cols: usize, rows: usize) -> Vec<u8> {
    let blocks = cols / 64;
    let mut raw = vec![0u8; rows * blocks * 36];
    let mut s = seed;
    for r in 0..rows {
        for b in 0..blocks {
            let off = (r * blocks + b) * 36;
            for i in 0..4 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                // UE4M3 scales in [0.125 .. 1.0] (exponents 4..6 -> 0x20..0x37)
                raw[off + i] = 0x20 + ((s >> 56) as u8 % 24);
            }
            for i in 4..36 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw[off + i] = (s >> 56) as u8;
            }
        }
    }
    raw
}

fn synth_q8_matrix(seed: u64, cols: usize, rows: usize) -> Vec<u8> {
    let blocks = cols / 32;
    let mut raw = vec![0u8; rows * blocks * 34];
    let mut s = seed;
    for r in 0..rows {
        for b in 0..blocks {
            let off = (r * blocks + b) * 34;
            raw[off..off + 2].copy_from_slice(&0x2c00_u16.to_le_bytes()); // 0.0625
            for i in 2..34 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw[off + i] = (((s >> 56) as i8) / 8) as u8;
            }
        }
    }
    raw
}

#[allow(clippy::too_many_arguments)]
fn cpu_situ_moe_ref(
    kind: WeightType,
    gates_raw: &[Vec<u8>],
    ups_raw: &[Vec<u8>],
    downs_raw: &[Vec<u8>],
    gu_scales: Option<&[f32]>,
    dn_scales: Option<&[f32]>,
    router_logits: &[f32],
    router_bias: &[f32],
    input: &[f32],
    width: usize,
    inner: usize,
    count: usize,
    top_k: usize,
    weights_scale: f32,
    beta1: f32,
    beta2: f32,
) -> Vec<f32> {
    let cpu = Cpu::serial(CpuKernel::Scalar);
    let n_exp = gates_raw.len();
    let g_mats: Vec<_> = gates_raw
        .iter()
        .map(|r| cpu.matrix(kind, width, inner, r.clone()).unwrap())
        .collect();
    let u_mats: Vec<_> = ups_raw
        .iter()
        .map(|r| cpu.matrix(kind, width, inner, r.clone()).unwrap())
        .collect();
    let d_mats: Vec<_> = downs_raw
        .iter()
        .map(|r| cpu.matrix(kind, inner, width, r.clone()).unwrap())
        .collect();

    let mut out = vec![0.0f32; count * width];
    let mut gv = vec![0.0f32; inner];
    let mut uv = vec![0.0f32; inner];
    let mut dv = vec![0.0f32; width];
    for t in 0..count {
        let mut probs = vec![0.0f32; n_exp];
        let mut sel = vec![0.0f32; n_exp];
        for e in 0..n_exp {
            probs[e] = 1.0 / (1.0 + (-router_logits[t * n_exp + e]).exp());
            sel[e] = probs[e] + router_bias[e];
        }
        let mut chosen = Vec::with_capacity(top_k);
        let mut sum_w = 0.0f32;
        for _ in 0..top_k {
            let mut best = 0;
            for e in 1..n_exp {
                if sel[e] > sel[best] {
                    best = e;
                }
            }
            chosen.push((best, probs[best]));
            sum_w += probs[best];
            sel[best] = f32::NEG_INFINITY;
        }
        let x = input[t * width..(t + 1) * width].to_vec();
        for (e, p) in chosen {
            let rw = (p / (sum_w + 1e-20)) * weights_scale * dn_scales.map_or(1.0, |s| s[e]);
            let gs = gu_scales.map_or(1.0, |s| s[e]);
            cpu.project(&g_mats[e], &x, &mut gv, 1).unwrap();
            cpu.project(&u_mats[e], &x, &mut uv, 1).unwrap();
            for i in 0..inner {
                let g = gv[i] * gs;
                let u = uv[i] * gs;
                let hg = beta1 * (g / beta1).tanh() / (1.0 + (-g).exp());
                let hu = beta2 * (u / beta2).tanh();
                gv[i] = hg * hu;
            }
            cpu.project(&d_mats[e], &gv, &mut dv, 1).unwrap();
            for c in 0..width {
                out[t * width + c] += rw * dv[c];
            }
        }
    }
    out
}

fn verify_situ_moe(
    compute: CudaCompute,
    kind: WeightType,
    with_scales: bool,
    count: usize,
    gpu_slots: usize,
    tol: f32,
) {
    let cuda = Cuda::open(0, compute).unwrap();
    let _g = cuda.enter().unwrap();
    let (n_exp, top_k, width, inner) = (8, 3, 128, 64);
    let (ws, b1, b2) = (3.0_f32, 4.0_f32, 25.0_f32);
    let make = |seed, c, r| match kind {
        WeightType::Nvfp4 => synth_nvfp4_matrix(seed, c, r),
        WeightType::Q8_0 => synth_q8_matrix(seed, c, r),
        _ => unreachable!(),
    };
    let gates: Vec<_> = (0..n_exp)
        .map(|e| make(10 + e as u64, width, inner))
        .collect();
    let ups: Vec<_> = (0..n_exp)
        .map(|e| make(100 + e as u64, width, inner))
        .collect();
    let downs: Vec<_> = (0..n_exp)
        .map(|e| make(200 + e as u64, inner, width))
        .collect();
    let gu_sc: Vec<f32> = (0..n_exp).map(|e| 0.4 + 0.1 * e as f32).collect();
    let dn_sc: Vec<f32> = (0..n_exp).map(|e| 0.5 + 0.08 * e as f32).collect();

    let spec = LayerExpertSpec::new(n_exp, width, inner, kind, kind, kind).unwrap();
    let ram_slots = n_exp.saturating_sub(gpu_slots);
    let mut cache = DisjointExpertCache::build(
        &cuda,
        &[spec],
        &[gpu_slots],
        &[ram_slots],
        vec![None],
        |_l, e, g, u, d| {
            g.copy_from_slice(&gates[e]);
            u.copy_from_slice(&ups[e]);
            d.copy_from_slice(&downs[e]);
            Ok(())
        },
    )
    .unwrap();

    let logits = det(77, count * n_exp, 1.5);
    let bias = det(88, n_exp, 0.3);
    let inp = det(99, count * width, 0.8);
    let ref_out = cpu_situ_moe_ref(
        kind,
        &gates,
        &ups,
        &downs,
        with_scales.then_some(&gu_sc),
        with_scales.then_some(&dn_sc),
        &logits,
        &bias,
        &inp,
        width,
        inner,
        count,
        top_k,
        ws,
        b1,
        b2,
    );

    let d_logits = cuda.scratch(logits.len()).unwrap();
    let d_bias = cuda.scratch(bias.len()).unwrap();
    let d_gu = cuda.scratch(gu_sc.len()).unwrap();
    let d_dn = cuda.scratch(dn_sc.len()).unwrap();
    let d_in = cuda.scratch(inp.len()).unwrap();
    let mut d_out = cuda.scratch(count * width).unwrap();
    let mut d_g = cuda.scratch(count * top_k * inner).unwrap();
    let mut d_u = cuda.scratch(count * top_k * inner).unwrap();
    let mut d_p = cuda.scratch(count * top_k * width).unwrap();
    d_logits.upload_f32(&logits).unwrap();
    d_bias.upload_f32(&bias).unwrap();
    d_gu.upload_f32(&gu_sc).unwrap();
    d_dn.upload_f32(&dn_sc).unwrap();
    d_in.upload_f32(&inp).unwrap();

    cache
        .run_layer_moe_situ(
            &cuda,
            SituMoeArgs {
                layer_idx: 0,
                router_logits: &d_logits,
                router_bias: Some(&d_bias),
                gate_up_scales: with_scales.then_some(&gu_sc),
                gate_up_scales_dev: with_scales.then_some(&d_gu),
                down_scales_dev: with_scales.then_some(&d_dn),
                input: &d_in,
                output: &mut d_out,
                gates: &mut d_g,
                up: &mut d_u,
                projected: &mut d_p,
                count,
                top_k,
                weights_scale: ws,
                beta1: b1,
                beta2: b2,
                allow_resident_fast: true,
            },
        )
        .unwrap();

    let mut got = vec![0.0f32; count * width];
    d_out.download_f32(&mut got).unwrap();
    let max_e = got
        .iter()
        .zip(&ref_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_ref = ref_out.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    assert!(
        max_e / max_ref < tol,
        "situ_moe compute={compute:?} kind={kind:?} count={count} gpu_slots={gpu_slots} rel_err={} max_e={max_e}",
        max_e / max_ref
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn situ_moe_strict_and_balanced_nvfp4_and_q8_match_cpu_scalar() {
    // Strict F32 exact parity (decode + streaming prefill with LRU misses)
    verify_situ_moe(CudaCompute::F32, WeightType::Nvfp4, true, 1, 5, 1e-4);
    verify_situ_moe(CudaCompute::F32, WeightType::Nvfp4, true, 12, 4, 1e-4);
    verify_situ_moe(CudaCompute::F32, WeightType::Q8_0, false, 1, 5, 1e-4);

    // Balanced dp4a (m=1), dp4a_bucket (m=4 with hit/miss overlap), and TF32 TC streaming (m=16)
    verify_situ_moe(CudaCompute::Balanced, WeightType::Nvfp4, true, 1, 5, 2e-2);
    verify_situ_moe(CudaCompute::Balanced, WeightType::Nvfp4, true, 4, 5, 2e-2);
    verify_situ_moe(CudaCompute::Balanced, WeightType::Nvfp4, true, 16, 4, 2e-2);
    verify_situ_moe(CudaCompute::Balanced, WeightType::Q8_0, false, 16, 4, 2e-2);
}

#[test]
#[ignore = "requires a CUDA device"]
fn situ_moe_resident_single_matches_host_path_bit_exact() {
    for compute in [CudaCompute::F32, CudaCompute::Balanced] {
        for (kind, with_scales) in [
            (WeightType::Nvfp4, true),
            (WeightType::Nvfp4, false),
            (WeightType::Q8_0, false),
            (WeightType::Q8_0, true),
        ] {
            let cuda = Cuda::open(0, compute).unwrap();
            let _g = cuda.enter().unwrap();
            let (n_exp, top_k, width, inner) = (16, 4, 128, 64);
            let (ws, b1, b2) = (2.5_f32, 4.0_f32, 25.0_f32);
            let make = |seed, c, r| match kind {
                WeightType::Nvfp4 => synth_nvfp4_matrix(seed, c, r),
                WeightType::Q8_0 => synth_q8_matrix(seed, c, r),
                _ => unreachable!(),
            };
            let gates: Vec<_> = (0..n_exp)
                .map(|e| make(10 + e as u64, width, inner))
                .collect();
            let ups: Vec<_> = (0..n_exp)
                .map(|e| make(100 + e as u64, width, inner))
                .collect();
            let downs: Vec<_> = (0..n_exp)
                .map(|e| make(200 + e as u64, inner, width))
                .collect();
            let gu_sc: Vec<f32> = (0..n_exp).map(|e| 0.25 + 0.13 * e as f32).collect();
            let dn_sc: Vec<f32> = (0..n_exp).map(|e| 0.35 + 0.09 * e as f32).collect();
            let spec = LayerExpertSpec::new(n_exp, width, inner, kind, kind, kind).unwrap();

            // Full-resident cache (takes device-side fast path) vs 1-slot-short cache (host path).
            let mut full_cache = DisjointExpertCache::build(
                &cuda,
                &[spec],
                &[n_exp],
                &[0],
                vec![None],
                |_l, e, g, u, d| {
                    g.copy_from_slice(&gates[e]);
                    u.copy_from_slice(&ups[e]);
                    d.copy_from_slice(&downs[e]);
                    Ok(())
                },
            )
            .unwrap();
            let mut short_cache = DisjointExpertCache::build(
                &cuda,
                &[spec],
                &[n_exp - 1],
                &[1],
                vec![None],
                |_l, e, g, u, d| {
                    g.copy_from_slice(&gates[e]);
                    u.copy_from_slice(&ups[e]);
                    d.copy_from_slice(&downs[e]);
                    Ok(())
                },
            )
            .unwrap();
            assert!(full_cache.layers[0].is_fully_resident_identity());
            assert!(!short_cache.layers[0].is_fully_resident_identity());

            let d_gu = cuda.scratch(n_exp).unwrap();
            let d_dn = cuda.scratch(n_exp).unwrap();
            let d_bias = cuda.scratch(n_exp).unwrap();
            d_gu.upload_f32(&gu_sc).unwrap();
            d_dn.upload_f32(&dn_sc).unwrap();

            // Repeated steps with varying routes, boundary IDs (0 and n_exp-1), and bias.
            let cases: &[(u64, &[usize])] = &[
                (11, &[0, n_exp - 1, 5, 11]),
                (22, &[n_exp - 1, 0, 14, 1]),
                (33, &[7, 8, 9, 10]),
            ];
            for &(seed, force_top) in cases {
                let mut logits = det(seed, n_exp, 0.4);
                for (rank, &eid) in force_top.iter().enumerate() {
                    logits[eid] = 6.0 - rank as f32;
                }
                let bias = det(seed + 7, n_exp, 0.25);
                let inp = det(seed + 19, width, 0.8);
                let d_logits = cuda.scratch(n_exp).unwrap();
                let d_in = cuda.scratch(width).unwrap();
                let mut d_out_full = cuda.scratch(width).unwrap();
                let mut d_out_short = cuda.scratch(width).unwrap();
                let mut d_g = cuda.scratch(top_k * inner).unwrap();
                let mut d_u = cuda.scratch(top_k * inner).unwrap();
                let mut d_p = cuda.scratch(top_k * width).unwrap();
                d_logits.upload_f32(&logits).unwrap();
                d_bias.upload_f32(&bias).unwrap();
                d_in.upload_f32(&inp).unwrap();

                let hits_before = full_cache.stats().hits;
                full_cache
                    .run_layer_moe_situ(
                        &cuda,
                        SituMoeArgs {
                            layer_idx: 0,
                            router_logits: &d_logits,
                            router_bias: Some(&d_bias),
                            gate_up_scales: with_scales.then_some(&gu_sc),
                            gate_up_scales_dev: with_scales.then_some(&d_gu),
                            down_scales_dev: with_scales.then_some(&d_dn),
                            input: &d_in,
                            output: &mut d_out_full,
                            gates: &mut d_g,
                            up: &mut d_u,
                            projected: &mut d_p,
                            count: 1,
                            top_k,
                            weights_scale: ws,
                            beta1: b1,
                            beta2: b2,
                            allow_resident_fast: true,
                        },
                    )
                    .unwrap();
                assert_eq!(full_cache.stats().hits - hits_before, top_k as u64);
                assert_eq!(full_cache.stats().misses, 0);

                short_cache
                    .run_layer_moe_situ(
                        &cuda,
                        SituMoeArgs {
                            layer_idx: 0,
                            router_logits: &d_logits,
                            router_bias: Some(&d_bias),
                            gate_up_scales: with_scales.then_some(&gu_sc),
                            gate_up_scales_dev: with_scales.then_some(&d_gu),
                            down_scales_dev: with_scales.then_some(&d_dn),
                            input: &d_in,
                            output: &mut d_out_short,
                            gates: &mut d_g,
                            up: &mut d_u,
                            projected: &mut d_p,
                            count: 1,
                            top_k,
                            weights_scale: ws,
                            beta1: b1,
                            beta2: b2,
                            allow_resident_fast: true,
                        },
                    )
                    .unwrap();

                let mut got_full = vec![0.0f32; width];
                let mut got_short = vec![0.0f32; width];
                d_out_full.download_f32(&mut got_full).unwrap();
                d_out_short.download_f32(&mut got_short).unwrap();
                for i in 0..width {
                    assert_eq!(
                        got_full[i].to_bits(),
                        got_short[i].to_bits(),
                        "bit mismatch at i={i} compute={compute:?} kind={kind:?} scales={with_scales} seed={seed}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn plan_resident_routes_poisons_out_of_range_id_without_oob() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = cuda.enter().unwrap();
    let d_ids = cuda.allocate(4, false).unwrap();
    let mut d_wts = cuda.scratch(4).unwrap();
    let d_src_sc = cuda.scratch(8).unwrap();
    let d_meta = crate::cuda::device::buffer::Buffer::new(&cuda.context, 256, false).unwrap();
    let d_dst_sc = cuda.scratch(4).unwrap();
    let raw_ids: Vec<u8> = [0u32, 7, 8, 999]
        .iter()
        .flat_map(|x| x.to_ne_bytes())
        .collect();
    d_ids.upload_bytes_at(0, &raw_ids).unwrap();
    d_wts.upload_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    d_src_sc
        .upload_f32(&[10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])
        .unwrap();
    let base = d_meta.pointer();
    cuda.plan_resident_routes(
        &d_ids,
        &mut d_wts,
        0x10000,
        0x1000,
        0x400,
        0x800,
        4,
        8,
        Some(&d_src_sc),
        base,
        base + 32,
        base + 64,
        base + 96,
        d_dst_sc.pointer(),
    )
    .unwrap();
    let mut wts = vec![0.0f32; 4];
    let mut scs = vec![0.0f32; 4];
    d_wts.download_f32(&mut wts).unwrap();
    d_dst_sc.download_f32(&mut scs).unwrap();
    assert_eq!(wts[0], 1.0);
    assert_eq!(wts[1], 2.0);
    assert!(wts[2].is_nan());
    assert!(wts[3].is_nan());
    assert_eq!(scs[0], 10.0);
    assert_eq!(scs[1], 17.0);
    assert!(scs[2].is_nan());
    assert!(scs[3].is_nan());
}
