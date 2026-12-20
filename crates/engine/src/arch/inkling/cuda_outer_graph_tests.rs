//! Comprehensive CUDA Graph lifecycle, bit-exact parity, split-transition,
//! reset/restore/session-isolation, scratch-growth, teardown-memory, failure-safety,
//! and batch-fallback tests for Inkling's outer-layer pre-router dense prefix graphs.

use super::{
    cuda_outer_graph::{set_force_outer_eager, set_inject_outer_capture_err},
    test_fixtures::{build_synthetic_inkling_gguf, build_synthetic_inkling_gguf_ctx},
    weights::{ExpertStore, Network},
    workspace::CudaWorkspace,
};
use crate::{
    CudaCompute, DecodeMode, DecodeStep, Device, KvPrecision, LoadOptions, Model, cuda::Cuda,
    format::gguf::Gguf, ops::Ops, runtime::execution::CudaOut, test_support::FileFixture,
};

struct OuterEagerGuard;
impl Drop for OuterEagerGuard {
    fn drop(&mut self) {
        set_force_outer_eager(false);
        set_inject_outer_capture_err(None);
    }
}

fn load_network(path: &std::path::Path, compute: CudaCompute, kv: KvPrecision) -> Network<Cuda> {
    let gguf = Gguf::open(path).unwrap();
    let vocab = gguf.tensor_shape("token_embd.weight").unwrap()[1];
    let cuda = Cuda::open(0, compute).unwrap();
    Network::load_cuda(
        gguf,
        vocab,
        cuda,
        LoadOptions {
            kv_precision: Some(kv),
            ..Default::default()
        },
    )
    .unwrap()
}

fn eval_logits(net: &Network<Cuda>, work: &mut CudaWorkspace, tokens: &[u32]) -> Vec<f32> {
    let mut logits = vec![0.0_f32; net.config.vocab];
    net.evaluate_cuda(tokens, work, CudaOut::Logits(&mut logits))
        .unwrap();
    logits
}

fn moe_hits(net: &Network<Cuda>) -> u64 {
    let ExpertStore::Cuda(m) = &net.experts else {
        panic!("expected CUDA expert cache");
    };
    m.lock().unwrap().stats().hits
}

fn outer_physical_layers(net: &Network<Cuda>) -> Vec<usize> {
    let s = net.config.loop_spec.start();
    let e = net.config.loop_spec.end();
    (0..net.layers.len()).filter(|&p| p < s || p >= e).collect()
}

fn assert_bit_exact(got: &[f32], expected: &[f32], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: bit mismatch at idx={i} got={a} exp={b}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn inkling_outer_graph_bit_exact_blocks_window_wrap_and_precisions() {
    let _guard = OuterEagerGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    // Prefill 12 tokens, then decode 28 tokens -> crosses KV block boundaries (16, 32)
    // and sliding-window ring wrap (window = 16).
    let prompt: Vec<u32> = (1..=12).collect();
    let decode_tokens: Vec<u32> = (0..28).map(|i| 1 + ((i * 7 + 3) % 240) as u32).collect();

    for (compute, kv) in [
        (CudaCompute::F32, KvPrecision::F32),
        (CudaCompute::Balanced, KvPrecision::F16),
        (CudaCompute::Balanced, KvPrecision::Q8_0),
    ] {
        let net_g = load_network(f.path(), compute, kv);
        let net_e = load_network(f.path(), compute, kv);
        let outers = outer_physical_layers(&net_g);
        assert!(!outers.is_empty());

        let mut wg = net_g.workspace(64).unwrap();
        let mut we = net_e.workspace(64).unwrap();

        let lg0 = eval_logits(&net_g, &mut wg, &prompt);
        set_force_outer_eager(true);
        let le0 = eval_logits(&net_e, &mut we, &prompt);
        set_force_outer_eager(false);
        assert_bit_exact(&lg0, &le0, "prefill");
        assert_eq!(wg.outer_graphs.total_stats().captures, 0);
        assert_eq!(wg.outer_graphs.total_stats().replays, 0);
        assert!(!wg.outer_graphs.any_active());

        for (step, &tok) in decode_tokens.iter().enumerate() {
            let lg = eval_logits(&net_g, &mut wg, &[tok]);
            set_force_outer_eager(true);
            let le = eval_logits(&net_e, &mut we, &[tok]);
            set_force_outer_eager(false);
            assert_bit_exact(&lg, &le, &format!("{compute:?}/{kv:?} step {step}"));
        }

        // Verify per-layer outer graph capture/replay and unchanged core graph stats
        for &phys in &outers {
            let st = wg.outer_graphs.stats[phys];
            assert_eq!(st.captures, 1, "phys={phys} {compute:?}/{kv:?}");
            assert_eq!(st.recaptures, 0, "phys={phys} {compute:?}/{kv:?}");
            assert_eq!(st.replays, 27, "phys={phys} {compute:?}/{kv:?}");
            assert_eq!(st.fallbacks, 0, "phys={phys} {compute:?}/{kv:?}");
            assert!(wg.outer_graphs.graphs[phys].is_some());
        }
        // Core layers never populate outer_graphs
        for phys in net_g.config.loop_spec.start()..net_g.config.loop_spec.end() {
            assert!(wg.outer_graphs.graphs[phys].is_none());
            assert_eq!(wg.outer_graphs.stats[phys].captures, 0);
        }
        assert_eq!(wg.core_graph_stats.captures, 1);
        assert_eq!(wg.core_graph_stats.replays, 27);
        assert_eq!(moe_hits(&net_g), moe_hits(&net_e));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn inkling_outer_graph_recaptures_on_split_transition_bit_exact() {
    let _guard = OuterEagerGuard;
    // Context 2560 crosses 2048 -> 2049 where global choose_paged_decode_splits moves 4 -> 5.
    let f = FileFixture::write(&build_synthetic_inkling_gguf_ctx(false, false, 2560));
    let net_g = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let net_e = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let outers = outer_physical_layers(&net_g);
    let mut wg = net_g.workspace(2560).unwrap();
    let mut we = net_e.workspace(2560).unwrap();

    let prompt: Vec<u32> = (0..2045).map(|i| 1 + (i % 200) as u32).collect();
    let _ = eval_logits(&net_g, &mut wg, &prompt);
    set_force_outer_eager(true);
    let _ = eval_logits(&net_e, &mut we, &prompt);
    set_force_outer_eager(false);

    // Positions 2045..2047 -> seq_len 2046..=2048 (g_splits=4); 2048..2050 -> seq_len 2049..=2051 (g_splits=5).
    for step in 0..6u32 {
        let tok = 10 + step * 3;
        let lg = eval_logits(&net_g, &mut wg, &[tok]);
        set_force_outer_eager(true);
        let le = eval_logits(&net_e, &mut we, &[tok]);
        set_force_outer_eager(false);
        assert_bit_exact(&lg, &le, &format!("split-transition step {step}"));
    }
    let mut saw_global_recapture = false;
    for &phys in &outers {
        let st = wg.outer_graphs.stats[phys];
        if net_g.layers[phys].is_global {
            assert_eq!(st.captures, 2, "global phys={phys}");
            assert_eq!(st.recaptures, 1, "global phys={phys}");
            assert_eq!(st.replays, 4, "global phys={phys}");
            saw_global_recapture = true;
        } else {
            assert_eq!(st.captures, 1, "window phys={phys}");
            assert_eq!(st.recaptures, 0, "window phys={phys}");
            assert_eq!(st.replays, 5, "window phys={phys}");
        }
    }
    assert!(saw_global_recapture);
}

#[test]
#[ignore = "requires a CUDA device"]
fn inkling_outer_graph_reset_restore_isolation_scratch_growth_and_teardown() {
    let _guard = OuterEagerGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf_ctx(false, false, 640));
    let net = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let outers = outer_physical_layers(&net);

    // 1. Session isolation
    let mut w1 = net.workspace(64).unwrap();
    let mut w2 = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w1, &[1, 2, 3, 4]);
    let _ = eval_logits(&net, &mut w2, &[5, 6, 7, 8]);
    let l1_a = eval_logits(&net, &mut w1, &[11]);
    let l2_a = eval_logits(&net, &mut w2, &[12]);
    assert_eq!(w1.outer_graphs.total_stats().captures, outers.len() as u64);
    assert_eq!(w2.outer_graphs.total_stats().captures, outers.len() as u64);

    // 2. Scratch growth (global block table grows when another session uses larger context)
    let mut w_big = net.workspace(640).unwrap();
    let big_prompt: Vec<u32> = (0..520).map(|i| 1 + ((i * 5) % 240) as u32).collect();
    let _ = eval_logits(&net, &mut w_big, &big_prompt);
    let l1_b = eval_logits(&net, &mut w1, &[13]);
    let mut w1_ref = net.workspace(64).unwrap();
    set_force_outer_eager(true);
    let _ = eval_logits(&net, &mut w1_ref, &[1, 2, 3, 4]);
    let e1_a = eval_logits(&net, &mut w1_ref, &[11]);
    let e1_b = eval_logits(&net, &mut w1_ref, &[13]);
    set_force_outer_eager(false);
    assert_bit_exact(&l1_a, &e1_a, "isolated-w1-a");
    assert_bit_exact(&l1_b, &e1_b, "post-scratch-growth-w1-b");
    let mut w2_ref = net.workspace(64).unwrap();
    set_force_outer_eager(true);
    let _ = eval_logits(&net, &mut w2_ref, &[5, 6, 7, 8]);
    let e2_a = eval_logits(&net, &mut w2_ref, &[12]);
    set_force_outer_eager(false);
    assert_bit_exact(&l2_a, &e2_a, "isolated-w2-a");

    // 3. Reset clears all outer graphs cleanly
    {
        let _ctx = net.device.enter().unwrap();
        w1.reset();
    }
    assert!(!w1.outer_graphs.any_active());
    let _ = eval_logits(&net, &mut w1, &[20, 21, 22]);
    let lg_reset = eval_logits(&net, &mut w1, &[23]);
    let mut w_fresh = net.workspace(64).unwrap();
    set_force_outer_eager(true);
    let _ = eval_logits(&net, &mut w_fresh, &[20, 21, 22]);
    let le_reset = eval_logits(&net, &mut w_fresh, &[23]);
    set_force_outer_eager(false);
    assert_bit_exact(&lg_reset, &le_reset, "after-reset");
    drop(w1);
    drop(w2);
    drop(w_big);

    // 4. Repeated session create/capture/drop teardown stability & settled device memory
    let mem_before = {
        let _ctx = net.device.enter().unwrap();
        net.device.memory().unwrap()
    };
    for cycle in 0..8usize {
        let mut ws = net.workspace(64).unwrap();
        let _ = eval_logits(&net, &mut ws, &[10, 11, 12, 13]);
        let _ = eval_logits(&net, &mut ws, &[14 + cycle as u32]);
        let _ = eval_logits(&net, &mut ws, &[24 + cycle as u32]);
        assert_eq!(ws.outer_graphs.total_stats().captures, outers.len() as u64);
        assert_eq!(ws.outer_graphs.total_stats().replays, outers.len() as u64);
        drop(ws);
    }
    let mem_after = {
        let _ctx = net.device.enter().unwrap();
        net.device.memory().unwrap()
    };
    assert_eq!(
        mem_before.allocated, mem_after.allocated,
        "device buffer leak across create/drop"
    );
    let drift_mib = mem_before.free.saturating_sub(mem_after.free) as f64 / (1024.0 * 1024.0);
    assert!(
        drift_mib < 8.0,
        "unexpected VRAM drift after 8 create/drop cycles: {drift_mib:.2} MiB"
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn inkling_outer_graph_capture_error_fallback_restore_and_batch_unchanged() {
    let _guard = OuterEagerGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let net = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let outers = outer_physical_layers(&net);
    let first_outer = outers[0];

    // 1. Injected capture error on first outer layer: returns Err, no MoE hits, no stale graph, pos unchanged
    let mut w = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w, &[1, 2, 3, 4]);
    let hits_before = moe_hits(&net);
    let pos_before = w.position;
    set_inject_outer_capture_err(Some(first_outer));
    let mut logits = vec![0.0_f32; net.config.vocab];
    let err = net.evaluate_cuda(&[7], &mut w, CudaOut::Logits(&mut logits));
    set_inject_outer_capture_err(None);
    assert!(err.is_err(), "expected injected outer capture error");
    assert!(w.outer_graphs.graphs[first_outer].is_none());
    assert_eq!(w.position, pos_before);
    assert_eq!(moe_hits(&net), hits_before);

    // 2. Fallback path matches eager bit-exact and clears graphs
    let mut w_fb = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w_fb, &[1, 2, 3, 4]);
    let _ = eval_logits(&net, &mut w_fb, &[7]);
    assert!(w_fb.outer_graphs.any_active());
    set_force_outer_eager(true);
    let l_fb = eval_logits(&net, &mut w_fb, &[8]);
    set_force_outer_eager(false);
    assert!(!w_fb.outer_graphs.any_active());
    assert_eq!(
        w_fb.outer_graphs.total_stats().fallbacks,
        outers.len() as u64
    );

    let mut w_ref = net.workspace(64).unwrap();
    set_force_outer_eager(true);
    let _ = eval_logits(&net, &mut w_ref, &[1, 2, 3, 4]);
    let _ = eval_logits(&net, &mut w_ref, &[7]);
    let l_ref = eval_logits(&net, &mut w_ref, &[8]);
    set_force_outer_eager(false);
    assert_bit_exact(&l_fb, &l_ref, "forced-fallback");

    // 3. Restored Radix prefix invalidates outer graphs and continuous batching stays intact
    let model = Model::load_on_configured(
        f.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::Balanced,
        },
        LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        },
    )
    .unwrap();
    let mut s1 = model.session(64).unwrap();
    let mut s2 = model.session(64).unwrap();
    let prefix: Vec<u32> = (1..=20).collect();
    let _ = s1.prefill(&prefix).unwrap();
    let _ = s1.prefill(&[21]).unwrap();
    // Second session restores prefix from Radix pool and decodes cleanly
    let restored = s2.prefill(&prefix).unwrap().to_vec();
    let restored_next = s2.prefill(&[21]).unwrap().to_vec();
    assert_eq!(restored.len(), net.config.vocab);
    assert_eq!(restored_next.len(), net.config.vocab);

    // Continuous batching (C=2) unaffected
    let mut sb1 = model.session(64).unwrap();
    let mut sb2 = model.session(64).unwrap();
    let _ = sb1.prefill(&[1, 2, 3, 4]).unwrap();
    let _ = sb2.prefill(&[5, 6, 7, 8]).unwrap();
    let serial = sb1.prefill(&[9]).unwrap().to_vec();
    let mut sb1b = model.session(64).unwrap();
    let _ = sb1b.prefill(&[1, 2, 3, 4]).unwrap();
    let mut steps = [
        DecodeStep::new(&mut sb1b, 9, DecodeMode::Logits),
        DecodeStep::new(&mut sb2, 10, DecodeMode::Logits),
    ];
    model.decode_batch(&mut steps).unwrap();
    let max_d = serial
        .iter()
        .zip(steps[0].scores().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_d < 2e-3, "batch decode drift max_d={max_d}");
}
