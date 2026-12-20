//! Focused R-3 regression tests for Inkling Core & Outer CUDA Graph balanced
//! row-packing eligibility bounds, strict-mode preservation, and eager fallback.

use super::super::{
    config::Config,
    test_fixtures::build_synthetic_inkling_gguf,
    weights::{ExpertStore, Network},
};
use crate::{
    CudaCompute, KvPrecision, LoadOptions, arch::looped::LoopSpec, cuda::Cuda, format::gguf::Gguf,
    ops::Heads, runtime::execution::CudaOut, test_support::FileFixture,
};

fn synthetic_config() -> Config {
    Config {
        physical_layers: 24,
        loop_spec: LoopSpec::new(24, 6, 18, 4).unwrap(),
        context_limit: 4608,
        width: 2048,
        expert_ffn: 1536,
        heads: Heads {
            query: 16,
            kv: 4,
            width: 128,
        },
        vocab: 200_058,
        vocab_padded: 200_192,
        epsilon: 1e-6,
        expert_count: 128,
        top_k: 8,
        expert_weights_scale: 1.0,
        situ_beta: 1.0,
        situ_linear_beta: 1.0,
        attn_res_block_size: 6,
        softcap: 30.0,
        window: 512,
        swa_pattern: vec![true; 24],
        l_cache: 4,
        d_rel: 32,
        rel_extent: 4096,
        qk_clip: 10.0,
        rel_clip: 10.0,
        log_scale_floor: 512,
        log_scale_alpha: 0.1,
        loop_gate_rank: 256,
    }
}

#[test]
fn r3_checked_packing_bounds_cover_exact_over_overflow_and_verified_shape() {
    // 1. Recorded Inkling 2 Mini NVFP4 packing dimensions (width=2304, query=24,
    //    head_dim=128, expert_ffn=1152, top_k=8, loop 6..18 x3, gate_rank<=1024):
    //    outer = max(2304, 24*128) = 3,072; core = max(3072, 2*2304=4608, 1024, 8*1152=9216) = 9,216.
    let mut recorded_inkling_dims = synthetic_config();
    recorded_inkling_dims.loop_spec = LoopSpec::new(24, 6, 18, 3).unwrap();
    recorded_inkling_dims.width = 2304;
    recorded_inkling_dims.expert_ffn = 1152;
    recorded_inkling_dims.heads = Heads {
        query: 24,
        kv: 8,
        width: 128,
    };
    recorded_inkling_dims.top_k = 8;
    recorded_inkling_dims.loop_gate_rank = 1024;
    assert_eq!(
        recorded_inkling_dims.outer_decode_packing_elems(),
        Some(3_072)
    );
    assert_eq!(
        recorded_inkling_dims.core_decode_packing_elems(),
        Some(9_216)
    );

    // 2. Exact capacity (524_288) on core MoE down projection (16 * 32_768 = 524_288).
    let mut exact_core = synthetic_config();
    exact_core.top_k = 16;
    exact_core.expert_ffn = 32_768;
    assert_eq!(exact_core.outer_decode_packing_elems(), Some(2048));
    assert_eq!(exact_core.core_decode_packing_elems(), Some(524_288));

    // 3. One over capacity on core MoE down projection (16 * 32_832 = 525_312; 1 * 524_289).
    let mut over_core = synthetic_config();
    over_core.top_k = 16;
    over_core.expert_ffn = 32_832;
    assert_eq!(over_core.outer_decode_packing_elems(), Some(2048));
    assert_eq!(over_core.core_decode_packing_elems(), Some(525_312));

    let mut one_over_width = synthetic_config();
    one_over_width.width = 524_289;
    assert_eq!(one_over_width.outer_decode_packing_elems(), Some(524_289));
    assert_eq!(one_over_width.core_decode_packing_elems(), Some(1_048_578));

    // 4. Exact and over capacity on outer attention output projection (query * head_dim).
    let mut exact_outer = synthetic_config();
    exact_outer.heads = Heads {
        query: 4096,
        kv: 1,
        width: 128,
    };
    assert_eq!(exact_outer.outer_decode_packing_elems(), Some(524_288));
    assert_eq!(exact_outer.core_decode_packing_elems(), Some(524_288));

    let mut over_outer = synthetic_config();
    over_outer.heads = Heads {
        query: 4097,
        kv: 1,
        width: 128,
    };
    assert_eq!(over_outer.outer_decode_packing_elems(), Some(524_416));
    assert_eq!(over_outer.core_decode_packing_elems(), Some(524_416));

    // 5. Loop controller width (2 * width and loop_gate_rank) only applies when loop_count > 1.
    let mut single_pass = synthetic_config();
    single_pass.loop_spec = LoopSpec::new(24, 6, 18, 1).unwrap();
    single_pass.width = 4096;
    single_pass.expert_ffn = 256;
    single_pass.loop_gate_rank = 600_000;
    assert_eq!(single_pass.core_decode_packing_elems(), Some(4096));

    let mut multi_pass = single_pass.clone();
    multi_pass.loop_spec = LoopSpec::new(24, 6, 18, 2).unwrap();
    assert_eq!(multi_pass.core_decode_packing_elems(), Some(600_000));

    // 6. Checked overflow returns None rather than wrapping silently.
    let mut ovf_q = synthetic_config();
    ovf_q.heads = Heads {
        query: usize::MAX,
        kv: 1,
        width: 128,
    };
    assert_eq!(ovf_q.outer_decode_packing_elems(), None);
    assert_eq!(ovf_q.core_decode_packing_elems(), None);

    let mut ovf_moe = synthetic_config();
    ovf_moe.top_k = 16;
    ovf_moe.expert_ffn = usize::MAX;
    assert_eq!(ovf_moe.outer_decode_packing_elems(), Some(2048));
    assert_eq!(ovf_moe.core_decode_packing_elems(), None);

    let mut ovf_ctrl = synthetic_config();
    ovf_ctrl.width = usize::MAX;
    assert_eq!(ovf_ctrl.core_decode_packing_elems(), None);
}

#[test]
#[ignore = "requires a CUDA device"]
fn r3_cuda_graph_eligibility_guards_balanced_packing_preserves_strict_and_eager_fallback() {
    let fixture = FileFixture::write(&build_synthetic_inkling_gguf(false, false));

    // 1. Strict mode (decode_packing == None): MUST stay eligible for both core & outer graphs
    //    even for shapes above Balanced's 524_288 decode_packing capacity, and capture/replay cleanly.
    let gguf_s = Gguf::open(fixture.path()).unwrap();
    let vocab = gguf_s.tensor_shape("token_embd.weight").unwrap()[1];
    let cuda_s = Cuda::open(0, CudaCompute::F32).unwrap();
    assert!(!cuda_s.is_balanced());
    assert!(!cuda_s.decode_packing_fits(1));
    let mut net_s = Network::load_cuda(
        gguf_s,
        vocab,
        cuda_s,
        LoadOptions {
            kv_precision: Some(KvPrecision::F32),
            ..Default::default()
        },
    )
    .unwrap();
    let mut work_s = net_s.workspace(64).unwrap();
    let mut logits = vec![0.0_f32; vocab];
    net_s
        .evaluate_cuda(&[1, 2, 3], &mut work_s, CudaOut::Logits(&mut logits))
        .unwrap();
    net_s
        .evaluate_cuda(&[4], &mut work_s, CudaOut::Logits(&mut logits))
        .unwrap();
    net_s
        .evaluate_cuda(&[5], &mut work_s, CudaOut::Logits(&mut logits))
        .unwrap();
    assert!(work_s.core_graph_stats.captures > 0);
    assert!(work_s.core_graph_stats.replays > 0);
    assert_eq!(work_s.core_graph_stats.fallbacks, 0);
    assert!(work_s.outer_graphs.total_stats().captures > 0);
    assert!(work_s.outer_graphs.total_stats().replays > 0);

    // Mutate strict config above Balanced capacity: strict remains eligible.
    net_s.config.top_k = 16;
    net_s.config.expert_ffn = 32_832;
    net_s.config.heads.query = 4097;
    net_s.config.heads.width = 128;
    {
        let ExpertStore::Cuda(m) = &net_s.experts else {
            panic!("expected CUDA experts");
        };
        let cache = m.lock().unwrap();
        let scratch_guard = net_s.scratch_pool.lock().unwrap();
        let scratch = scratch_guard.as_ref().unwrap();
        assert!(net_s.is_core_graph_eligible(&cache, &work_s, scratch));
        assert!(net_s.is_outer_graph_eligible(&work_s, scratch));
    }
    drop((work_s, net_s));

    // 2. Balanced mode: verify exact capacity (524_288), one-over (524_289), overflow, and
    //    real end-to-end eager fallback with bit-exact logits against graphed decode.
    let gguf_b = Gguf::open(fixture.path()).unwrap();
    let cuda_b = Cuda::open(0, CudaCompute::Balanced).unwrap();
    assert!(cuda_b.is_balanced());
    assert!(cuda_b.decode_packing_fits(524_288));
    assert!(!cuda_b.decode_packing_fits(524_289));
    let mut net_b = Network::load_cuda(
        gguf_b,
        vocab,
        cuda_b,
        LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        },
    )
    .unwrap();
    let mut work_graphed = net_b.workspace(64).unwrap();
    let mut ref_step1 = vec![0.0_f32; vocab];
    let mut ref_step2 = vec![0.0_f32; vocab];
    net_b
        .evaluate_cuda(&[1, 2, 3], &mut work_graphed, CudaOut::State)
        .unwrap();
    net_b
        .evaluate_cuda(&[4], &mut work_graphed, CudaOut::Logits(&mut ref_step1))
        .unwrap();
    net_b
        .evaluate_cuda(&[5], &mut work_graphed, CudaOut::Logits(&mut ref_step2))
        .unwrap();
    assert!(work_graphed.core_graph_stats.captures > 0);
    assert!(work_graphed.core_graph_stats.replays > 0);
    assert_eq!(work_graphed.core_graph_stats.fallbacks, 0);

    // Check exact / over / overflow eligibility boundaries directly via decode_packing_fits.
    let orig_cfg = net_b.config.clone();
    {
        let ExpertStore::Cuda(m) = &net_b.experts else {
            panic!("expected CUDA experts");
        };
        let cache = m.lock().unwrap();
        let scratch_guard = net_b.scratch_pool.lock().unwrap();
        let scratch = scratch_guard.as_ref().unwrap();
        assert!(net_b.is_core_graph_eligible(&cache, &work_graphed, scratch));
        assert!(net_b.is_outer_graph_eligible(&work_graphed, scratch));

        net_b.config.top_k = 16;
        net_b.config.expert_ffn = 32_768; // exact 524_288
        assert!(net_b.is_core_graph_eligible(&cache, &work_graphed, scratch));

        net_b.config.expert_ffn = 32_832; // 525_312 > 524_288
        assert!(!net_b.is_core_graph_eligible(&cache, &work_graphed, scratch));
        assert!(net_b.is_outer_graph_eligible(&work_graphed, scratch));

        net_b.config.expert_ffn = usize::MAX; // overflow -> None
        assert!(!net_b.is_core_graph_eligible(&cache, &work_graphed, scratch));

        net_b.config = orig_cfg.clone();
        net_b.config.heads = Heads {
            query: 4096,
            kv: 1,
            width: 128,
        }; // exact 524_288
        assert!(net_b.is_outer_graph_eligible(&work_graphed, scratch));

        net_b.config.heads.query = 4097; // 524_416 > 524_288
        assert!(!net_b.is_outer_graph_eligible(&work_graphed, scratch));
        assert!(!net_b.is_core_graph_eligible(&cache, &work_graphed, scratch));
    }
    drop(work_graphed);

    // End-to-end eager fallback when core bound exceeds 524_288 (via loop_gate_rank, unused at
    // runtime after workspace allocation): captures stay 0 and logits stay bit-exact vs graphed.
    net_b.config = orig_cfg;
    let mut work_eager = net_b.workspace(64).unwrap();
    net_b.config.loop_gate_rank = 524_289;
    let mut eager_step1 = vec![0.0_f32; vocab];
    let mut eager_step2 = vec![0.0_f32; vocab];
    net_b
        .evaluate_cuda(&[1, 2, 3], &mut work_eager, CudaOut::State)
        .unwrap();
    net_b
        .evaluate_cuda(&[4], &mut work_eager, CudaOut::Logits(&mut eager_step1))
        .unwrap();
    net_b
        .evaluate_cuda(&[5], &mut work_eager, CudaOut::Logits(&mut eager_step2))
        .unwrap();
    assert_eq!(work_eager.core_graph_stats.captures, 0);
    assert_eq!(work_eager.core_graph_stats.replays, 0);
    assert!(work_eager.core_graph_stats.fallbacks >= 2);
    assert_eq!(
        eager_step1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_step1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        eager_step2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_step2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}
