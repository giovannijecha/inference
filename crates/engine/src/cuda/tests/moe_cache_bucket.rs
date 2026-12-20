//! Bit-exactness parity test for generic expert-bucketed batched `dp4a` MoE
//! (`routed_expert_ffn_dp4a_bucket`, `m in 1..=4`) vs single-route `count = 1`.

use super::{download, moe_cache::synth_quant_matrix};
use crate::{
    CudaCompute,
    cuda::{
        Cuda,
        moe::{
            cache::{DisjointExpertCache, LayerExpertSpec},
            stream::OffloadMoeArgs,
        },
    },
    ops::{Ops, WeightType},
};

#[test]
#[ignore = "requires a CUDA device"]
fn routed_expert_dp4a_bucket_is_bit_exact_with_single_token_all_formats() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).expect("verified CUDA device");
    let _guard = cuda.enter().unwrap();

    // Exercises count=3 speculative verify with shared HIT (0..11) and MISS (12..15) experts
    // (buckets of 1..=3) and asserts 0-ULP bit-identity against running serially (count=1).
    let (num_experts, gpu_slots, top_k, count, width, inner) =
        (16_usize, 12_usize, 4_usize, 3_usize, 256_usize, 256_usize);
    for (gate_kind, down_kind) in [
        (WeightType::Iq3Xxs, WeightType::Iq3S),
        (WeightType::Iq4Xs, WeightType::Iq4Nl),
        (WeightType::Q4K, WeightType::Q8_0),
        (WeightType::Q8_0, WeightType::Q4K),
        (WeightType::Nvfp4, WeightType::Nvfp4),
    ] {
        let mut gate_raw = Vec::with_capacity(num_experts);
        let mut up_raw = Vec::with_capacity(num_experts);
        let mut down_raw = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            gate_raw.push(synth_quant_matrix(gate_kind, width, inner, e * 7 + 1));
            up_raw.push(synth_quant_matrix(gate_kind, width, inner, e * 7 + 2));
            down_raw.push(synth_quant_matrix(down_kind, inner, width, e * 7 + 3));
        }
        let spec = LayerExpertSpec::new(num_experts, width, inner, gate_kind, gate_kind, down_kind)
            .unwrap();
        let make_cache = || {
            DisjointExpertCache::build(
                &cuda,
                &[spec],
                &[gpu_slots],
                &[num_experts],
                vec![None],
                |_, e, g, u, d| {
                    g.copy_from_slice(&gate_raw[e]);
                    u.copy_from_slice(&up_raw[e]);
                    d.copy_from_slice(&down_raw[e]);
                    Ok(())
                },
            )
            .unwrap()
        };
        let mut cache_batch = make_cache();
        let mut cache_serial = make_cache();

        let input_host: Vec<f32> = (0..count * width)
            .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.03)
            .collect();
        // Force overlapping routes across tokens (both GPU-hit 0..11 and RAM-miss 12..15).
        let mut logits_host = vec![-5.0_f32; count * num_experts];
        for (t, chosen) in [[0, 1, 12, 13], [0, 2, 12, 14], [0, 1, 12, 15]]
            .iter()
            .enumerate()
        {
            for (rank, &e) in chosen.iter().enumerate() {
                logits_host[t * num_experts + e] = 4.0 - rank as f32 * 0.3;
            }
        }
        let mut gates_b = cuda.scratch(count * top_k * inner).unwrap();
        let mut up_b = cuda.scratch(count * top_k * inner).unwrap();
        let mut proj_b = cuda.scratch(count * top_k * width).unwrap();
        let mut out_batch = cuda.scratch(count * width).unwrap();
        cache_batch
            .run_layer_moe(
                &cuda,
                OffloadMoeArgs {
                    layer_idx: 0,
                    router_logits: &cuda.vector(logits_host.clone()).unwrap(),
                    input: &cuda.vector(input_host.clone()).unwrap(),
                    output: &mut out_batch,
                    gates: &mut gates_b,
                    up: &mut up_b,
                    projected: &mut proj_b,
                    count,
                    top_k,
                    renorm: true,
                },
            )
            .unwrap();
        let actual = download(&out_batch, count * width);

        for t in 0..count {
            let mut out_1 = cuda.scratch(width).unwrap();
            cache_serial
                .run_layer_moe(
                    &cuda,
                    OffloadMoeArgs {
                        layer_idx: 0,
                        router_logits: &cuda
                            .vector(logits_host[t * num_experts..(t + 1) * num_experts].to_vec())
                            .unwrap(),
                        input: &cuda
                            .vector(input_host[t * width..(t + 1) * width].to_vec())
                            .unwrap(),
                        output: &mut out_1,
                        gates: &mut gates_b,
                        up: &mut up_b,
                        projected: &mut proj_b,
                        count: 1,
                        top_k,
                        renorm: true,
                    },
                )
                .unwrap();
            let expected = download(&out_1, width);
            for (c, (&a, &b)) in actual[t * width..(t + 1) * width]
                .iter()
                .zip(&expected)
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "bucket dp4a ({gate_kind:?}/{down_kind:?}) tok {t} col {c}: {a} vs {b}"
                );
            }
        }
    }
}
