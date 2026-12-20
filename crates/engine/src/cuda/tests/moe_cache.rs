//! Self-contained CUDA vs CPU scalar parity tests for `DisjointExpertCache`
//! (VRAM LRU + disjoint Host RAM swap) and generic routed MoE kernels across
//! `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, and `Q8_0` in both `strict` and `balanced`.

use super::{download, values};
use crate::{
    CpuKernel, CudaCompute,
    cpu::{self, Matrix as CpuMatrix},
    cuda::{
        Cuda,
        moe::{
            cache::{DisjointExpertCache, LayerExpertSpec},
            routed_generic::GenericRoutedArgs,
            stream::OffloadMoeArgs,
        },
    },
    ops::{Ops, WeightType},
};

pub(super) fn synth_quant_matrix(
    kind: WeightType,
    cols: usize,
    rows: usize,
    seed: usize,
) -> Vec<u8> {
    let bytes = kind.matrix_bytes(cols, rows).unwrap();
    let (blk_elems, blk_bytes) = kind.block();
    let n_blocks = (cols / blk_elems) * rows;
    let mut out = vec![0_u8; bytes];
    for b in 0..n_blocks {
        let dst = &mut out[b * blk_bytes..(b + 1) * blk_bytes];
        if kind == WeightType::Nvfp4 {
            for (s, slot) in dst.iter_mut().enumerate().take(4) {
                *slot = (0x20 + ((b * 7 + s * 5 + seed * 3) % 0x18)) as u8;
            }
            for (i, byte) in dst[4..].iter_mut().enumerate() {
                *byte = ((b * 19 + i * 29 + seed * 11) % 251) as u8;
            }
            continue;
        }
        // Realistic finite F16 scale(s) (~0.008..0.031)
        let d_bits: u16 = [0x2000, 0x2400, 0x2800][(b + seed) % 3];
        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
        if kind == WeightType::Q4K {
            let dmin_bits: u16 = [0x1c00, 0x2000][(b + seed) % 2];
            dst[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
            for (i, byte) in dst[4..].iter_mut().enumerate() {
                *byte = (((b * 17 + i * 31 + seed * 13) % 251) & 0x3f) as u8;
            }
        } else {
            for (i, byte) in dst[2..].iter_mut().enumerate() {
                *byte = ((b * 19 + i * 29 + seed * 11) % 251) as u8;
            }
        }
    }
    kind.validate(&out).unwrap();
    out
}

fn upload_u64s(cuda: &Cuda, vals: &[u64]) -> crate::cuda::device::buffer::Buffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    let buf = cuda.allocate(bytes.len() / 4, false).unwrap();
    buf.upload_bytes(&bytes).unwrap();
    buf
}

fn run_cache_parity(
    compute: CudaCompute,
    gate_kind: WeightType,
    down_kind: WeightType,
    tol_rel: f32,
) {
    let cuda = Cuda::open(0, compute).expect("verified CUDA device");
    let _guard = cuda.enter().unwrap();

    let num_experts = 24_usize;
    let gpu_slots = 10_usize; // < num_experts -> forces continuous LRU evictions + RAM swaps!
    let ram_slots = num_experts - gpu_slots;
    let top_k = 4_usize;
    let width = 256_usize;
    let inner = 256_usize;

    let mut gate_raw = Vec::with_capacity(num_experts);
    let mut up_raw = Vec::with_capacity(num_experts);
    let mut down_raw = Vec::with_capacity(num_experts);
    let mut gate_cpu = Vec::with_capacity(num_experts);
    let mut up_cpu = Vec::with_capacity(num_experts);
    let mut down_cpu = Vec::with_capacity(num_experts);

    for e in 0..num_experts {
        let g = synth_quant_matrix(gate_kind, width, inner, e * 3 + 1);
        let u = synth_quant_matrix(gate_kind, width, inner, e * 3 + 2);
        let d = synth_quant_matrix(down_kind, inner, width, e * 3 + 3);
        gate_cpu.push(CpuMatrix::new(gate_kind, width, g.clone(), CpuKernel::Scalar).unwrap());
        up_cpu.push(CpuMatrix::new(gate_kind, width, u.clone(), CpuKernel::Scalar).unwrap());
        down_cpu.push(CpuMatrix::new(down_kind, inner, d.clone(), CpuKernel::Scalar).unwrap());
        gate_raw.push(g);
        up_raw.push(u);
        down_raw.push(d);
    }

    let spec =
        LayerExpertSpec::new(num_experts, width, inner, gate_kind, gate_kind, down_kind).unwrap();
    let mut cache = DisjointExpertCache::build(
        &cuda,
        &[spec],
        &[gpu_slots],
        &[ram_slots],
        vec![None],
        |_layer, e, g_dst, u_dst, d_dst| {
            g_dst.copy_from_slice(&gate_raw[e]);
            u_dst.copy_from_slice(&up_raw[e]);
            d_dst.copy_from_slice(&down_raw[e]);
            Ok(())
        },
    )
    .unwrap();

    // Run 6 steps cycling across all 24 experts (including reloading previously evicted experts!)
    let step_counts = [1_usize, 1, 2, 1, 2, 1];
    for (step, &count) in step_counts.iter().enumerate() {
        let routes = count * top_k;
        let mut route_ids = Vec::with_capacity(routes);
        let mut route_weights = Vec::with_capacity(routes);
        for t in 0..count {
            for k in 0..top_k {
                let id = ((step * 5 + t * 3 + k * 2) % num_experts) as u32;
                route_ids.push(id);
                route_weights.push(0.25_f32);
            }
        }
        let ptrs = cache.prepare_layer_routes(0, &route_ids).unwrap();
        let g_ptrs = upload_u64s(&cuda, &ptrs.gate_ptrs);
        let u_ptrs = upload_u64s(&cuda, &ptrs.up_ptrs);
        let d_ptrs = upload_u64s(&cuda, &ptrs.down_ptrs);
        let w_buf = cuda.vector(route_weights.clone()).unwrap();

        let input_host = values(count * width, 100 + step * 17);
        let input_dev = cuda.vector(input_host.clone()).unwrap();
        let mut gates_dev = cuda.scratch(routes * inner).unwrap();
        let mut up_dev = cuda.scratch(routes * inner).unwrap();
        let mut proj_dev = cuda.scratch(routes * width).unwrap();
        let mut out_dev = cuda.scratch(count * width).unwrap();

        cuda.routed_expert_ffn_generic(GenericRoutedArgs {
            gate_kind,
            up_kind: gate_kind,
            down_kind,
            gate_ptrs: &g_ptrs,
            up_ptrs: &u_ptrs,
            down_ptrs: &d_ptrs,
            route_weights: &w_buf,
            input: &input_dev,
            gates: &mut gates_dev,
            up: &mut up_dev,
            projected: &mut proj_dev,
            output: &mut out_dev,
            width,
            inner,
            count,
            top_k,
        })
        .unwrap();

        let actual = download(&out_dev, count * width);
        let mut expected = vec![0.0_f32; count * width];
        for t in 0..count {
            let x = &input_host[t * width..(t + 1) * width];
            let mut sum = vec![0.0_f32; width];
            for k in 0..top_k {
                let e = route_ids[t * top_k + k] as usize;
                let w = route_weights[t * top_k + k];
                let mut g = vec![0.0_f32; inner];
                let mut u = vec![0.0_f32; inner];
                let mut p = vec![0.0_f32; width];
                gate_cpu[e].project(x, &mut g);
                up_cpu[e].project(x, &mut u);
                cpu::swiglu(&mut g, &u);
                down_cpu[e].project(&g, &mut p);
                for (dst, &val) in sum.iter_mut().zip(&p) {
                    *dst += val * w;
                }
            }
            expected[t * width..(t + 1) * width].copy_from_slice(&sum);
        }

        let norm_exp = expected.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let norm_err = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        let rel = norm_err / norm_exp;
        assert!(
            rel <= tol_rel,
            "compute={compute:?} step {step} ({gate_kind:?}/{down_kind:?}) rel_err {rel:.6} > {tol_rel}"
        );
        if compute == CudaCompute::F32 {
            let max_abs = expected
                .iter()
                .fold(0.0_f32, |m, &v| m.max(v.abs()))
                .max(1.0);
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                let bound = 1e-3 + 5e-4 * max_abs;
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= bound,
                    "strict step {step} ({gate_kind:?}/{down_kind:?}) elem {i}: {a} vs {b} (bound {bound})"
                );
            }
        }
    }

    let stats = cache.stats();
    assert!(stats.evictions > 0, "expected LRU evictions: {stats:?}");
    assert!(stats.d2h_bytes > 0 && stats.h2d_bytes > 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn generic_moe_topk_routes_matches_cpu_scalar_for_256_experts() {
    let cuda = Cuda::open(0, CudaCompute::F32).expect("verified CUDA device");
    let _guard = cuda.enter().unwrap();

    let count = 3_usize;
    let num_experts = 256_usize;
    let top_k = 8_usize;
    let mut logits = values(count * num_experts, 41);
    // Token 1: constant logits -> deterministic tie-break must pick experts 0..8
    logits[num_experts..2 * num_experts].fill(0.5);

    let logits_dev = cuda.vector(logits.clone()).unwrap();
    let mut ids_dev = cuda.allocate(count * top_k, false).unwrap();
    let mut w_dev = cuda.scratch(count * top_k).unwrap();
    cuda.moe_topk_routes(
        &logits_dev,
        &mut ids_dev,
        &mut w_dev,
        count,
        num_experts,
        top_k,
        true,
    )
    .unwrap();

    let mut raw_ids = vec![0.0_f32; count * top_k];
    ids_dev.download_f32(&mut raw_ids).unwrap();
    let actual_ids: Vec<u32> = raw_ids.into_iter().map(f32::to_bits).collect();
    let actual_w = download(&w_dev, count * top_k);

    for t in 0..count {
        let mut probs = logits[t * num_experts..(t + 1) * num_experts].to_vec();
        cpu::softmax(&mut probs);
        let mut ranked: Vec<(f32, u32)> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i as u32))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let top = &ranked[..top_k];
        let sum_w: f32 = top.iter().map(|(p, _)| *p).sum();
        for k in 0..top_k {
            assert_eq!(actual_ids[t * top_k + k], top[k].1, "token {t} slot {k}");
            let exp_w = top[k].0 / sum_w;
            assert!(
                (actual_w[t * top_k + k] - exp_w).abs() <= 1e-5,
                "token {t} slot {k}: {} vs {exp_w}",
                actual_w[t * top_k + k]
            );
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn disjoint_expert_cache_and_generic_routed_moe_match_cpu_scalar() {
    for (gate_kind, down_kind) in [
        (WeightType::Iq3Xxs, WeightType::Iq3S),
        (WeightType::Iq4Xs, WeightType::Iq3S),
        (WeightType::Q4K, WeightType::Q4K),
        (WeightType::Q8_0, WeightType::Q8_0),
        (WeightType::Nvfp4, WeightType::Nvfp4),
    ] {
        run_cache_parity(CudaCompute::F32, gate_kind, down_kind, 1e-4);
        run_cache_parity(CudaCompute::Balanced, gate_kind, down_kind, 0.08);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn routed_expert_tc_matches_cpu_scalar_all_raw_formats() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).expect("verified CUDA device");
    let _guard = cuda.enter().unwrap();

    // Exercises partial groups (m < 64) and multi-chunk groups (m > 64) across
    // both GPU-resident (hot) and pinned-RAM streamed (cold) experts for all 6 raw formats.
    let num_experts = 8_usize;
    let gpu_slots = 4_usize;
    let ram_slots = num_experts; // clean pinned-RAM mirror
    let top_k = 4_usize;
    let count = 40_usize; // 160 routes / 8 experts => avg 20 routes/expert -> TC path!
    let width = 256_usize;
    let inner = 256_usize;

    for (gate_kind, down_kind) in [
        (WeightType::Iq3Xxs, WeightType::Iq4Xs),
        (WeightType::Iq3S, WeightType::Iq4Nl),
        (WeightType::Q4K, WeightType::Q8_0),
        (WeightType::Q8_0, WeightType::Q4K),
        (WeightType::Nvfp4, WeightType::Nvfp4),
    ] {
        let mut gate_raw = Vec::with_capacity(num_experts);
        let mut up_raw = Vec::with_capacity(num_experts);
        let mut down_raw = Vec::with_capacity(num_experts);
        let mut gate_cpu = Vec::with_capacity(num_experts);
        let mut up_cpu = Vec::with_capacity(num_experts);
        let mut down_cpu = Vec::with_capacity(num_experts);

        for e in 0..num_experts {
            let g = synth_quant_matrix(gate_kind, width, inner, e * 5 + 1);
            let u = synth_quant_matrix(gate_kind, width, inner, e * 5 + 2);
            let d = synth_quant_matrix(down_kind, inner, width, e * 5 + 3);
            gate_cpu.push(CpuMatrix::new(gate_kind, width, g.clone(), CpuKernel::Scalar).unwrap());
            up_cpu.push(CpuMatrix::new(gate_kind, width, u.clone(), CpuKernel::Scalar).unwrap());
            down_cpu.push(CpuMatrix::new(down_kind, inner, d.clone(), CpuKernel::Scalar).unwrap());
            gate_raw.push(g);
            up_raw.push(u);
            down_raw.push(d);
        }

        let spec = LayerExpertSpec::new(num_experts, width, inner, gate_kind, gate_kind, down_kind)
            .unwrap();
        let mut cache = DisjointExpertCache::build(
            &cuda,
            &[spec],
            &[gpu_slots],
            &[ram_slots],
            vec![None],
            |_layer, e, g_dst, u_dst, d_dst| {
                g_dst.copy_from_slice(&gate_raw[e]);
                u_dst.copy_from_slice(&up_raw[e]);
                d_dst.copy_from_slice(&down_raw[e]);
                Ok(())
            },
        )
        .unwrap();

        // Skewed router logits: expert 0 gets all 40 tokens, others get varied counts
        let mut router_logits = values(count * num_experts, 73);
        for t in 0..count {
            router_logits[t * num_experts] = 5.0; // forces expert 0 to appear 40 times
            router_logits[t * num_experts + (t % 7) + 1] = 4.0;
        }
        let input_host = values(count * width, 199);

        let router_dev = cuda.vector(router_logits.clone()).unwrap();
        let input_dev = cuda.vector(input_host.clone()).unwrap();
        let routes = count * top_k;
        let mut gates_dev = cuda.scratch(routes * inner).unwrap();
        let mut up_dev = cuda.scratch(routes * inner).unwrap();
        let mut proj_dev = cuda.scratch(routes * width).unwrap();
        let mut out_dev = cuda.scratch(count * width).unwrap();

        cache
            .run_layer_moe(
                &cuda,
                OffloadMoeArgs {
                    layer_idx: 0,
                    router_logits: &router_dev,
                    input: &input_dev,
                    output: &mut out_dev,
                    gates: &mut gates_dev,
                    up: &mut up_dev,
                    projected: &mut proj_dev,
                    count,
                    top_k,
                    renorm: true,
                },
            )
            .unwrap();

        let actual = download(&out_dev, count * width);
        let mut expected = vec![0.0_f32; count * width];
        for t in 0..count {
            let mut probs = router_logits[t * num_experts..(t + 1) * num_experts].to_vec();
            cpu::softmax(&mut probs);
            let mut ranked: Vec<(f32, usize)> =
                probs.iter().enumerate().map(|(i, &p)| (p, i)).collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let top = &ranked[..top_k];
            let sum_w: f32 = top.iter().map(|(p, _)| *p).sum();
            let x = &input_host[t * width..(t + 1) * width];
            let mut sum = vec![0.0_f32; width];
            for &(p_val, e) in top {
                let w = p_val / sum_w;
                let mut g = vec![0.0_f32; inner];
                let mut u = vec![0.0_f32; inner];
                let mut proj = vec![0.0_f32; width];
                gate_cpu[e].project(x, &mut g);
                up_cpu[e].project(x, &mut u);
                cpu::swiglu(&mut g, &u);
                down_cpu[e].project(&g, &mut proj);
                for (dst, &val) in sum.iter_mut().zip(&proj) {
                    *dst += val * w;
                }
            }
            expected[t * width..(t + 1) * width].copy_from_slice(&sum);
        }

        let norm_exp = expected.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let norm_err = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        let rel = norm_err / norm_exp;
        assert!(
            rel <= 0.002,
            "TC MoE ({gate_kind:?}/{down_kind:?}) rel_err {rel:.6} > 0.002"
        );
    }
}
