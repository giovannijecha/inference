//! Comprehensive CUDA Graph lifecycle, bit-exact parity, split-transition,
//! reset/session-isolation, scratch-growth, ineligibility, and failure-safety tests
//! for Inkling's resident core decode graph.

use super::{
    cuda_graph::{set_force_eager, set_inject_capture_err},
    test_fixtures::{build_synthetic_inkling_gguf, build_synthetic_inkling_gguf_ctx},
    weights::{ExpertStore, Network},
    workspace::CudaWorkspace,
};
use crate::{
    CudaCompute, DecodeMode, DecodeStep, Device, KvPrecision, LoadOptions, Model, cuda::Cuda,
    format::gguf::Gguf, ops::Ops, runtime::execution::CudaOut, test_support::FileFixture,
};

struct EagerGuard;
impl Drop for EagerGuard {
    fn drop(&mut self) {
        set_force_eager(false);
        set_inject_capture_err(false);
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

fn eval_greedy(net: &Network<Cuda>, work: &mut CudaWorkspace, tokens: &[u32]) -> u32 {
    let mut logits = vec![0.0_f32; net.config.vocab];
    net.evaluate_cuda(tokens, work, CudaOut::Greedy(&mut logits))
        .unwrap()
        .expect("greedy token")
}

fn moe_hits(net: &Network<Cuda>) -> u64 {
    let ExpertStore::Cuda(m) = &net.experts else {
        panic!("expected CUDA expert cache");
    };
    m.lock().unwrap().stats().hits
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
fn inkling_core_graph_bit_exact_across_blocks_window_wrap_and_precisions() {
    let _guard = EagerGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    // Prefill 12 tokens, then decode 28 tokens -> crosses KV block boundaries (16, 32)
    // and sliding-window ring wrap (window = 16).
    let prompt: Vec<u32> = (1..=12).collect();
    let decode_tokens: Vec<u32> = (0..28).map(|i| 1 + ((i * 7 + 3) % 240) as u32).collect();

    for (compute, kv) in [
        (CudaCompute::F32, KvPrecision::F32),
        (CudaCompute::Balanced, KvPrecision::F16),
        (CudaCompute::Balanced, KvPrecision::Q8_0),
        (CudaCompute::Balanced, KvPrecision::Q4_0),
    ] {
        let net_graph = load_network(f.path(), compute, kv);
        let net_eager = load_network(f.path(), compute, kv);
        let mut wg = net_graph.workspace(64).unwrap();
        let mut we = net_eager.workspace(64).unwrap();

        let lg0 = eval_logits(&net_graph, &mut wg, &prompt);
        set_force_eager(true);
        let le0 = eval_logits(&net_eager, &mut we, &prompt);
        set_force_eager(false);
        assert_bit_exact(&lg0, &le0, &format!("{compute:?}/{kv:?} prefill"));
        assert_eq!(wg.core_graph_stats.captures, 0);
        assert_eq!(wg.core_graph_stats.replays, 0);

        let mut distinct_tops = std::collections::BTreeSet::new();
        for (step, &tok) in decode_tokens.iter().enumerate() {
            let lg = eval_logits(&net_graph, &mut wg, &[tok]);
            set_force_eager(true);
            let le = eval_logits(&net_eager, &mut we, &[tok]);
            set_force_eager(false);
            assert_bit_exact(&lg, &le, &format!("{compute:?}/{kv:?} step={step}"));
            let top = lg
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap();
            distinct_tops.insert(top);
        }
        assert_eq!(wg.core_graph_stats.captures, 1, "{compute:?}/{kv:?}");
        assert_eq!(wg.core_graph_stats.recaptures, 0, "{compute:?}/{kv:?}");
        assert_eq!(wg.core_graph_stats.replays, 27, "{compute:?}/{kv:?}");
        assert_eq!(wg.core_graph_stats.fallbacks, 0, "{compute:?}/{kv:?}");
        assert!(
            distinct_tops.len() > 1,
            "outputs must vary across decode steps"
        );
        assert_eq!(
            moe_hits(&net_graph),
            moe_hits(&net_eager),
            "replay must preserve exact MoE hit accounting"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn inkling_core_graph_recaptures_on_split_transition_bit_exact() {
    let _guard = EagerGuard;
    // Context 2560 crosses 2048 -> 2049 where global choose_paged_decode_splits moves 4 -> 5.
    let f = FileFixture::write(&build_synthetic_inkling_gguf_ctx(false, false, 2560));
    let net_graph = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let net_eager = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let mut wg = net_graph.workspace(2560).unwrap();
    let mut we = net_eager.workspace(2560).unwrap();

    let prompt: Vec<u32> = (0..2045).map(|i| 1 + (i % 200) as u32).collect();
    let _ = eval_logits(&net_graph, &mut wg, &prompt);
    set_force_eager(true);
    let _ = eval_logits(&net_eager, &mut we, &prompt);
    set_force_eager(false);

    // Positions 2045, 2046, 2047 -> seq_len 2046..=2048 (g_splits = 4).
    // Positions 2048, 2049, 2050 -> seq_len 2049..=2051 (g_splits = 5 -> recapture!).
    for step in 0..6u32 {
        let tok = 10 + step * 3;
        let lg = eval_logits(&net_graph, &mut wg, &[tok]);
        set_force_eager(true);
        let le = eval_logits(&net_eager, &mut we, &[tok]);
        set_force_eager(false);
        assert_bit_exact(&lg, &le, &format!("split-transition step={step}"));
    }
    assert_eq!(wg.core_graph_stats.captures, 2);
    assert_eq!(wg.core_graph_stats.recaptures, 1);
    assert_eq!(wg.core_graph_stats.replays, 4);
    assert_eq!(wg.core_graph_stats.fallbacks, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn inkling_core_graph_reset_session_isolation_and_moe_scratch_growth() {
    let _guard = EagerGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let net = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);

    // Two concurrent sessions sharing one Network must keep isolated graphs and conv states.
    let mut w1 = net.workspace(64).unwrap();
    let mut w2 = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w1, &[1, 2, 3, 4]);
    let _ = eval_logits(&net, &mut w2, &[9, 8, 7, 6, 5]);

    // Step w1 -> captures with small MoE scratch (top_k = 2, cap_routes = 64).
    let g1_a = eval_greedy(&net, &mut w1, &[11]);
    assert_eq!(w1.core_graph_stats.captures, 1);
    let _ = eval_greedy(&net, &mut w2, &[12]);
    assert_eq!(w2.core_graph_stats.captures, 1);

    // Force MoE RouteScratch reallocation via a larger prefill on a third session (48 * 2 = 96 > 64).
    let mut w3 = net.workspace(64).unwrap();
    let big_prompt: Vec<u32> = (1..=48).collect();
    let _ = eval_logits(&net, &mut w3, &big_prompt);

    // Subsequent decode on w1 must detect changed moe_cap_routes/pointers, recapture cleanly,
    // and match a fresh eager session bit-for-bit.
    let lg1 = eval_logits(&net, &mut w1, &[13]);
    assert_eq!(w1.core_graph_stats.recaptures, 1);
    assert_eq!(w1.core_graph_stats.captures, 2);

    let mut w1_ref = net.workspace(64).unwrap();
    set_force_eager(true);
    let _ = eval_logits(&net, &mut w1_ref, &[1, 2, 3, 4]);
    let e1_a = eval_greedy(&net, &mut w1_ref, &[11]);
    let le1 = eval_logits(&net, &mut w1_ref, &[13]);
    set_force_eager(false);
    assert_eq!(g1_a, e1_a);
    assert_bit_exact(&lg1, &le1, "post-moe-realloc");

    // Reset (with current CUDA context, matching prefix_disk) must destroy the cached graph
    // and yield exact results on a new prompt.
    {
        let _ctx = net.device.enter().unwrap();
        w1.reset();
    }
    assert!(w1.core_graph.is_none());
    let _ = eval_logits(&net, &mut w1, &[20, 21, 22]);
    let lg_after_reset = eval_logits(&net, &mut w1, &[23]);
    let mut w_fresh = net.workspace(64).unwrap();
    set_force_eager(true);
    let _ = eval_logits(&net, &mut w_fresh, &[20, 21, 22]);
    let le_after_reset = eval_logits(&net, &mut w_fresh, &[23]);
    set_force_eager(false);
    assert_bit_exact(&lg_after_reset, &le_after_reset, "after-reset");

    // Dropping a workspace destroys its graph cleanly and a newly created session matches eager.
    drop(w1);
    let mut w_new = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w_new, &[20, 21, 22]);
    let lg_new = eval_logits(&net, &mut w_new, &[23]);
    assert_eq!(w_new.core_graph_stats.captures, 1);
    assert_bit_exact(&lg_new, &le_after_reset, "new-session-after-drop");
}

#[test]
#[ignore = "requires a CUDA device"]
fn inkling_core_graph_ineligible_fallback_capture_error_and_batch_unchanged() {
    let _guard = EagerGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let net = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let mut w = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w, &[1, 2, 3, 4]);

    // 1. Capture failure must restore core MoE hit stats, leave core_graph None, and return Err
    // without executing the core eagerly (only prelude's 2 layers * top_k=2 = 4 hits occur).
    let hits_before = moe_hits(&net);
    let pos_before = w.position;
    set_inject_capture_err(true);
    let mut logits = vec![0.0_f32; net.config.vocab];
    let err = net.evaluate_cuda(&[7], &mut w, CudaOut::Logits(&mut logits));
    set_inject_capture_err(false);
    assert!(err.is_err(), "expected injected capture error");
    assert!(w.core_graph.is_none());
    assert_eq!(w.position, pos_before);
    let prelude_hits = (net.config.loop_spec.start() * net.config.top_k) as u64;
    assert_eq!(moe_hits(&net) - hits_before, prelude_hits);

    // 2. Partial residency ineligibility on a clean workspace: invalidate resident_identity
    // on core layer 2 -> eager fallback matches eager reference bit-for-bit.
    let mut w_inelig = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w_inelig, &[1, 2, 3, 4]);
    {
        let ExpertStore::Cuda(m) = &net.experts else {
            panic!("expected CUDA expert cache");
        };
        m.lock().unwrap().invalidate_resident_identity_for_test(2);
    }
    let l_fallback = eval_logits(&net, &mut w_inelig, &[7]);
    assert_eq!(w_inelig.core_graph_stats.captures, 0);
    assert_eq!(w_inelig.core_graph_stats.fallbacks, 1);
    assert!(w_inelig.core_graph.is_none());

    let net_ref = load_network(f.path(), CudaCompute::Balanced, KvPrecision::F16);
    let mut w_ref = net_ref.workspace(64).unwrap();
    set_force_eager(true);
    let _ = eval_logits(&net_ref, &mut w_ref, &[1, 2, 3, 4]);
    let l_ref = eval_logits(&net_ref, &mut w_ref, &[7]);
    set_force_eager(false);
    assert_bit_exact(&l_fallback, &l_ref, "ineligible-fallback");

    // 3. Batch decode (C=2) stays on existing continuous batching path cleanly.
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
    let _ = s1.prefill(&[1, 2, 3, 4]).unwrap();
    let _ = s2.prefill(&[5, 6, 7, 8]).unwrap();
    let serial = s1.prefill(&[9]).unwrap().to_vec();
    let mut s1b = model.session(64).unwrap();
    let _ = s1b.prefill(&[1, 2, 3, 4]).unwrap();
    let mut steps = [
        DecodeStep::new(&mut s1b, 9, DecodeMode::Logits),
        DecodeStep::new(&mut s2, 10, DecodeMode::Logits),
    ];
    model.decode_batch(&mut steps).unwrap();
    let max_d = serial
        .iter()
        .zip(steps[0].scores().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_d < 2e-3, "batch decode drift max_d={max_d}");
}

#[test]
#[ignore = "requires CUDA device"]
fn inkling_grouped_kv_live_reserve_rollback_radix_graph_and_reset() {
    let fixture = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let net = load_network(fixture.path(), CudaCompute::Balanced, KvPrecision::F16);
    {
        let _g = net.device.enter().unwrap();
        net.device.synchronize().unwrap();
    }
    let m_net = net.device.memory().unwrap();

    // First simulated shortfall initializes reusable scratch_pool once and rejects+drops
    // both global and window KV slabs before publication. A second simulated shortfall
    // must leave both tracked allocated bytes and live driver free VRAM strictly unchanged.
    crate::cuda::kv::set_extra_reserve_for_test(m_net.free);
    let err1 = net.workspace(64);
    assert!(
        err1.is_err(),
        "simulated shortfall #1 must reject Inkling pool"
    );
    assert!(net.shared_pool.lock().unwrap().is_none());
    {
        let _g = net.device.enter().unwrap();
        net.device.synchronize().unwrap();
    }
    let m_after_fail1 = net.device.memory().unwrap();
    let err2 = net.workspace(64);
    crate::cuda::kv::set_extra_reserve_for_test(0);
    assert!(
        err2.is_err(),
        "simulated shortfall #2 must reject Inkling pool"
    );
    assert!(net.shared_pool.lock().unwrap().is_none());
    {
        let _g = net.device.enter().unwrap();
        net.device.synchronize().unwrap();
    }
    let m_after_fail2 = net.device.memory().unwrap();
    assert_eq!(m_after_fail2.allocated, m_after_fail1.allocated);
    assert_eq!(m_after_fail2.free, m_after_fail1.free);

    // Clean allocation succeeds; active session is protected from resize and replays graphs/Radix.
    let mut healthy = net.workspace(64).unwrap();
    assert!(net.shared_pool.lock().unwrap().is_some());
    assert!(net.workspace(1024).is_err());

    let prefix: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();
    let mut logits = vec![0.0f32; net.config.vocab];
    net.evaluate_cuda(&prefix[..16], &mut healthy, CudaOut::State)
        .unwrap();
    net.publish_radix_prefix(&mut healthy).unwrap();
    net.evaluate_cuda(&prefix[16..], &mut healthy, CudaOut::Logits(&mut logits))
        .unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));

    let mut step1 = vec![0.0f32; net.config.vocab];
    let mut step2 = vec![0.0f32; net.config.vocab];
    net.evaluate_cuda(&[5], &mut healthy, CudaOut::Logits(&mut step1))
        .unwrap();
    net.evaluate_cuda(&[6], &mut healthy, CudaOut::Logits(&mut step2))
        .unwrap();
    assert!(healthy.core_graph_stats.captures >= 1);
    assert!(healthy.core_graph_stats.replays >= 1);

    let mut peer = net.workspace(64).unwrap();
    let restored = net.try_match_radix_prefix(&mut peer, &prefix).unwrap();
    assert_eq!(restored, 16);
    let mut peer_logits = vec![0.0f32; net.config.vocab];
    net.evaluate_cuda(
        &prefix[restored..],
        &mut peer,
        CudaOut::Logits(&mut peer_logits),
    )
    .unwrap();
    assert_eq!(logits, peer_logits);

    {
        let _g = net.device.enter().unwrap();
        healthy.reset();
    }
    net.evaluate_cuda(&prefix[..16], &mut healthy, CudaOut::State)
        .unwrap();
    net.evaluate_cuda(
        &prefix[16..],
        &mut healthy,
        CudaOut::Logits(&mut peer_logits),
    )
    .unwrap();
    assert_eq!(logits, peer_logits);
}
