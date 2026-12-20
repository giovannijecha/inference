//! Regression tests for Inkling CUDA Graph allocation-lifetime safety (F-1),
//! bounded graph resource budgets (F-2), explicit failure & workspace poisoning (F-3),
//! and resident route planner defensive checks (F-4).

use super::{
    cuda_graph::{CoreGraphKey, set_force_eager, set_inject_capture_err},
    cuda_outer_graph::{OuterPrefixGraphKey, set_force_outer_eager, set_inject_outer_capture_err},
    test_fixtures::build_synthetic_inkling_gguf,
    weights::Network,
    workspace::CudaWorkspace,
};
use crate::{
    CudaCompute, DecodeMode, DecodeStep, Device, KvPrecision, LoadOptions, Model, SamplingOptions,
    cuda::{Cuda, moe::situ_kernels::set_inject_invalid_route_layer},
    format::gguf::Gguf,
    ops::Ops,
    runtime::execution::CudaOut,
    test_support::FileFixture,
};

struct TestResetGuard;
impl Drop for TestResetGuard {
    fn drop(&mut self) {
        set_force_eager(false);
        set_inject_capture_err(false);
        set_force_outer_eager(false);
        set_inject_outer_capture_err(None);
        set_inject_invalid_route_layer(None);
    }
}

fn load_net(path: &std::path::Path) -> Network<Cuda> {
    let gguf = Gguf::open(path).expect("open synthetic inkling");
    let vocab = gguf.tensor_shape("token_embd.weight").unwrap()[1];
    let dev = Cuda::open(0, CudaCompute::Balanced).expect("open CUDA:0");
    Network::load_cuda(
        gguf,
        vocab,
        dev,
        LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        },
    )
    .expect("load synthetic inkling")
}

fn eval_logits(net: &Network<Cuda>, work: &mut CudaWorkspace, tokens: &[u32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; net.config.vocab];
    net.evaluate_cuda(tokens, work, CudaOut::Logits(&mut out))
        .expect("evaluate_cuda");
    out
}

fn assert_bit_exact(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{ctx}[{i}]: {x} != {y}");
    }
}

/// F-1 deterministic contract test (no GPU allocator luck required):
/// Equal shapes and equal sampled pointers across distinct allocation lifetimes
/// must NEVER produce equal graph keys.
#[test]
fn f1_graph_keys_reject_equal_pointers_with_distinct_allocation_ids() {
    let c1 = CoreGraphKey {
        scratch_alloc_id: 10,
        moe_route_alloc_id: 20,
        moe_scale_alloc_id: 30,
        g_splits: 1,
        w_splits: 1,
        entry_n_bank: 1,
        entry_has_partial: false,
        entry_n_prev: 0,
        tile: 64,
        max_g_blocks: 128,
        win_blocks: 6,
        bank_main_ptr: 0x1000,
        partials_ptr: 0x9000,
        g_bt_ptr: 0x2000,
        w_bt_ptr: 0x3000,
        pool_addr: 0x4000,
        conv_base_ptr: 0x5000,
        moe_cap_routes: 64,
    };
    let c2 = CoreGraphKey {
        scratch_alloc_id: 11,
        ..c1
    };
    let c3 = CoreGraphKey {
        moe_route_alloc_id: 21,
        ..c1
    };
    let c4 = CoreGraphKey {
        moe_scale_alloc_id: 31,
        ..c1
    };
    assert_ne!(
        c1, c2,
        "distinct CudaScratch lifetime must invalidate core key"
    );
    assert_ne!(
        c1, c3,
        "distinct RouteScratch lifetime must invalidate core key"
    );
    assert_ne!(
        c1, c4,
        "distinct ScaleScratch lifetime must invalidate core key"
    );

    let o1 = OuterPrefixGraphKey {
        scratch_alloc_id: 10,
        phys: 0,
        splits: 1,
        entry_n_bank: 1,
        entry_has_partial: false,
        entry_n_prev: 0,
        tile: 64,
        max_blocks: 6,
        bank_main_ptr: 0x1000,
        bt_ptr: 0x3000,
        partials_ptr: 0x9000,
        pool_addr: 0x4000,
        conv_k_ptr: 0x5000,
        conv_attn_post_ptr: 0x5100,
    };
    let o2 = OuterPrefixGraphKey {
        scratch_alloc_id: 11,
        ..o1
    };
    assert_ne!(
        o1, o2,
        "distinct CudaScratch lifetime must invalidate outer key"
    );
}

/// F-1 CUDA hardware test: two sessions, a failed lease dropping `CudaScratch`,
/// replacement with identical shape, and MoE scratch growth must all force
/// recapture on the surviving healthy session with bit-exact outputs and clean replay.
#[test]
#[ignore = "requires a CUDA device"]
fn f1_failed_lease_reallocation_and_moe_growth_invalidate_and_recapture() {
    let _g = TestResetGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let net = load_net(f.path());
    let outers: Vec<usize> = net
        .config
        .loop_spec
        .steps()
        .filter(|st| st.loop_pass.is_none())
        .map(|st| st.physical_layer)
        .collect();

    let mut w1 = net.workspace(64).unwrap();
    let mut w2 = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w1, &[1, 2, 3, 4]);
    let _ = eval_logits(&net, &mut w2, &[5, 6, 7, 8]);

    // Step w1 -> captures core + all outer graphs against CudaScratch #1.
    let l1_a = eval_logits(&net, &mut w1, &[10]);
    let id1 = w1.core_graph.as_ref().unwrap().key.scratch_alloc_id;
    assert_eq!(w1.core_graph_stats.captures, 1);
    assert_eq!(w1.outer_graphs.total_stats().captures, outers.len() as u64);

    // Step w1 again -> unchanged lifetime must replay without recapture.
    let l1_b = eval_logits(&net, &mut w1, &[11]);
    assert_eq!(w1.core_graph_stats.replays, 1);
    assert_eq!(w1.core_graph_stats.recaptures, 0);
    assert_eq!(w1.outer_graphs.total_stats().replays, outers.len() as u64);

    // Force an error on w2 inside with_scratch -> cuda::workspace::with drops CudaScratch #1!
    set_inject_capture_err(true);
    let mut tmp = vec![0.0_f32; net.config.vocab];
    let err = net.evaluate_cuda(&[12], &mut w2, CudaOut::Logits(&mut tmp));
    set_inject_capture_err(false);
    assert!(err.is_err());
    assert!(w2.poisoned);

    // Next healthy prefill on a third session allocates replacement CudaScratch #2 (identical shape!).
    let mut w3 = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w3, &[20, 21, 22, 23]);

    // Resuming healthy w1 MUST detect changed scratch_alloc_id, recapture core + all outer graphs,
    // produce bit-exact output, and replay cleanly on the following step.
    let l1_c = eval_logits(&net, &mut w1, &[13]);
    let id2 = w1.core_graph.as_ref().unwrap().key.scratch_alloc_id;
    assert_ne!(
        id1, id2,
        "replacement CudaScratch must carry a new monotonic alloc_id"
    );
    assert_eq!(w1.core_graph_stats.recaptures, 1);
    assert_eq!(
        w1.outer_graphs.total_stats().recaptures,
        outers.len() as u64
    );
    let l1_d = eval_logits(&net, &mut w1, &[14]);
    assert_eq!(w1.core_graph_stats.replays, 2);
    assert_eq!(w1.core_graph_stats.recaptures, 1);

    // Compare entire w1 trajectory against fresh eager reference.
    let mut w_ref = net.workspace(64).unwrap();
    set_force_eager(true);
    set_force_outer_eager(true);
    let _ = eval_logits(&net, &mut w_ref, &[1, 2, 3, 4]);
    assert_bit_exact(&l1_a, &eval_logits(&net, &mut w_ref, &[10]), "f1-a");
    assert_bit_exact(&l1_b, &eval_logits(&net, &mut w_ref, &[11]), "f1-b");
    assert_bit_exact(&l1_c, &eval_logits(&net, &mut w_ref, &[13]), "f1-c");
    assert_bit_exact(&l1_d, &eval_logits(&net, &mut w_ref, &[14]), "f1-d");
    set_force_eager(false);
    set_force_outer_eager(false);

    // Also verify MoE RouteScratch growth forces a distinct moe_route_alloc_id and recapture.
    let moe_id1 = w1.core_graph.as_ref().unwrap().key.moe_route_alloc_id;
    let big: Vec<u32> = (1..=48).collect();
    let _ = eval_logits(&net, &mut w3, &big);
    let _ = eval_logits(&net, &mut w1, &[15]);
    let moe_id2 = w1.core_graph.as_ref().unwrap().key.moe_route_alloc_id;
    assert_ne!(
        moe_id1, moe_id2,
        "grown RouteScratch must bump moe_route_alloc_id"
    );
    assert_eq!(w1.core_graph_stats.recaptures, 2);
}

/// F-2 CUDA hardware test: bounded graph session cap (C=1/2/4), slot reclamation
/// on drop/reset, near-budget explicit eager fallback without mutation, repeated
/// single->batch->single transitions without recapture churn, and safe VRAM settlement.
#[test]
#[ignore = "requires a CUDA device"]
fn f2_graph_budget_bounds_sessions_handles_near_budget_and_avoids_batch_churn() {
    let _g = TestResetGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let net = load_net(f.path());
    let base_alloc = net.device.memory().unwrap().allocated;

    // 1. Four retained sessions (C=4) under default cap (2): only 2 capture; 3 & 4 fall back cleanly.
    let mut ws: Vec<_> = (0..4).map(|_| net.workspace(64).unwrap()).collect();
    let mut outs = Vec::new();
    for (i, w) in ws.iter_mut().enumerate() {
        let _ = eval_logits(&net, w, &[1 + i as u32, 2, 3, 4]);
        outs.push(eval_logits(&net, w, &[10 + i as u32]));
    }
    assert_eq!(net.graph_budget.lock().unwrap().active_sessions(), 2);
    assert!(ws[0].core_graph.is_some() && ws[1].core_graph.is_some());
    assert!(ws[2].core_graph.is_none() && ws[3].core_graph.is_none());
    assert!(!ws[2].outer_graphs.any_active() && !ws[3].outer_graphs.any_active());
    assert_eq!(ws[2].core_graph_stats.captures, 0);
    assert!(ws[2].core_graph_stats.fallbacks >= 1);

    // Dropping session 0 releases its slot immediately so session 2 can acquire and capture.
    ws.remove(0);
    assert_eq!(net.graph_budget.lock().unwrap().active_sessions(), 1);
    let _ = eval_logits(&net, &mut ws[1], &[20]);
    assert!(ws[1].core_graph.is_some());
    assert_eq!(net.graph_budget.lock().unwrap().active_sessions(), 2);

    // 2. Near-budget headroom rejection falls back to eager cleanly without failing or mutating.
    drop(ws);
    assert_eq!(net.graph_budget.lock().unwrap().active_sessions(), 0);
    net.set_graph_budget_for_test(2, usize::MAX / 4);
    let mut w_tight = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w_tight, &[1, 2, 3, 4]);
    let l_tight = eval_logits(&net, &mut w_tight, &[10]);
    assert!(w_tight.core_graph.is_none());
    assert!(!w_tight.outer_graphs.any_active());
    assert_eq!(w_tight.core_graph_stats.captures, 0);
    assert_eq!(w_tight.core_graph_stats.fallbacks, 1);
    assert_bit_exact(&l_tight, &outs[0], "f2-near-budget-eager");
    drop(w_tight);

    // 3. Repeated single -> batch (C=2) -> single -> batch -> single has zero recapture churn.
    net.set_graph_budget_for_test(2, 0);
    let mut s1 = net.workspace(64).unwrap();
    let mut s2 = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut s1, &[1, 2, 3, 4]);
    let _ = eval_logits(&net, &mut s2, &[5, 6, 7, 8]);
    let _ = eval_logits(&net, &mut s1, &[9]);
    let caps_after_single = s1.core_graph_stats.captures;
    assert_eq!(caps_after_single, 1);

    let mut b1 = vec![0.0_f32; net.config.vocab];
    let mut b2 = vec![0.0_f32; net.config.vocab];
    for step in 0..2u32 {
        net.decode_batch_cuda(
            &mut [&mut s1, &mut s2],
            &[11 + step, 15 + step],
            &[DecodeMode::Logits, DecodeMode::Logits],
            &mut [&mut b1[..], &mut b2[..]],
        )
        .unwrap();
        let _ = eval_logits(&net, &mut s1, &[21 + step]);
    }
    assert_eq!(s1.core_graph_stats.captures, caps_after_single);
    assert_eq!(s1.core_graph_stats.recaptures, 0);
    assert!(s1.core_graph_stats.replays >= 2);
    drop(s1);
    drop(s2);
    assert_eq!(net.graph_budget.lock().unwrap().active_sessions(), 0);
    let mem_end = net.device.memory().unwrap();
    assert!(
        mem_end.free >= (1024 << 20),
        "free VRAM must remain >= 1024 MiB driver reserve"
    );
    // Only persistent BatchAux (allocated once per Network) may remain above base_alloc.
    assert!(mem_end.allocated >= base_alloc);
}

/// F-3 + F-4 CUDA hardware test: controlled invalid route fails explicitly on
/// `Session::retain` (`Output::State`), `Greedy`, `Sampled`, and `Logits`; poisons
/// only the affected workspace (blocking reuse, Radix publish, disk snapshot, batch);
/// leaves independent healthy sessions unaffected; and recovers cleanly on `reset()`.
#[test]
#[ignore = "requires a CUDA device"]
fn f3_invalid_route_fails_explicitly_and_poisons_only_affected_session() {
    let _g = TestResetGuard;
    let f = FileFixture::write(&build_synthetic_inkling_gguf(false, false));
    let net = load_net(f.path());
    let target_layer = net.config.loop_spec.start();

    // 1. Direct CudaOut::State (retain) fails explicitly, preserves position, poisons workspace,
    //    and blocks subsequent evaluation, Radix publish, disk snapshot, and batch decode.
    let mut w_state = net.workspace(64).unwrap();
    let mut w_ok = net.workspace(64).unwrap();
    let _ = eval_logits(&net, &mut w_state, &[1, 2, 3, 4]);
    let _ = eval_logits(&net, &mut w_ok, &[1, 2, 3, 4]);
    set_inject_invalid_route_layer(Some(target_layer));
    let state_err = net.evaluate_cuda(&[7], &mut w_state, CudaOut::State);
    set_inject_invalid_route_layer(None);
    assert!(
        state_err.is_err(),
        "CudaOut::State must reject invalid route"
    );
    assert!(w_state.poisoned);
    assert_eq!(w_state.position, 4);
    assert!(w_state.core_graph.is_none());
    let mut scratch_out = vec![0.0_f32; net.config.vocab];
    assert!(
        net.evaluate_cuda(&[8], &mut w_state, CudaOut::Logits(&mut scratch_out))
            .is_err()
    );
    assert!(net.publish_radix_prefix(&mut w_state).is_err());
    assert!(net.snapshot_disk_checkpoint(&w_state).is_err());
    let mut b2 = vec![0.0_f32; net.config.vocab];
    assert!(
        net.decode_batch_cuda(
            &mut [&mut w_state, &mut w_ok],
            &[8, 7],
            &[DecodeMode::Logits, DecodeMode::Logits],
            &mut [&mut scratch_out[..], &mut b2[..]],
        )
        .is_err()
    );
    // Healthy peer w_ok was not poisoned and still executes cleanly!
    assert!(!w_ok.poisoned);
    let ok_logits = eval_logits(&net, &mut w_ok, &[7]);
    assert!(ok_logits.iter().all(|v| v.is_finite()));

    // Reset restores w_state to clean, bit-exact execution with normal graph capture + replay.
    {
        let _ctx = net.device.enter().unwrap();
        w_state.reset();
    }
    assert!(!w_state.poisoned);
    let _ = eval_logits(&net, &mut w_state, &[1, 2, 3, 4]);
    let recovered = eval_logits(&net, &mut w_state, &[7]);
    assert_bit_exact(&recovered, &ok_logits, "f3-post-reset");
    let _ = eval_logits(&net, &mut w_state, &[8]);
    assert_eq!(w_state.core_graph_stats.captures, 1);
    assert_eq!(w_state.core_graph_stats.replays, 1);

    // 2. Through public Model/Session API: retain, greedy, sampled, and step (logits) all fail
    //    explicitly and poison the session without harming an independent healthy session.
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
    let mut s_healthy = model.session(64).unwrap();
    let _ = s_healthy.prefill(&[1, 2, 3, 4]).unwrap();

    // 2a. Session::retain(&[7])
    let mut s_ret = model.session(64).unwrap();
    let _ = s_ret.prefill(&[1, 2, 3, 4]).unwrap();
    set_inject_invalid_route_layer(Some(target_layer));
    assert!(
        s_ret.retain(&[7]).is_err(),
        "Session::retain must fail explicitly"
    );
    set_inject_invalid_route_layer(None);
    assert!(s_ret.check_state().is_err());
    assert!(s_ret.step(8).is_err());

    // 2b. Greedy, Sampled, and Logits (core eager so test-seam upload orders after router)
    set_force_eager(true);
    for mode in ["greedy", "sampled", "logits"] {
        let mut s = model.session(64).unwrap();
        let _ = s.prefill(&[1, 2, 3, 4]).unwrap();
        set_inject_invalid_route_layer(Some(target_layer));
        let res = match mode {
            "greedy" => {
                let mut smp = crate::runtime::sampling::Sampler::new(
                    SamplingOptions::default(),
                    net.config.vocab,
                )
                .unwrap();
                s.select(&[7], &mut smp).map(|_| ())
            }
            "sampled" => {
                let mut smp = crate::runtime::sampling::Sampler::new(
                    SamplingOptions {
                        temperature: 0.8,
                        top_k: 4,
                        top_p: 0.9,
                        seed: 42,
                    },
                    net.config.vocab,
                )
                .unwrap();
                s.select(&[7], &mut smp).map(|_| ())
            }
            _ => s.step(7).map(|_| ()),
        };
        set_inject_invalid_route_layer(None);
        assert!(res.is_err(), "mode {mode} must fail on invalid route");
        assert!(s.check_state().is_err(), "mode {mode} must poison session");
    }
    set_force_eager(false);

    // Independent healthy session still runs cleanly and even participates in batch decode.
    let h_tok = s_healthy.step(7).unwrap().to_vec();
    assert_bit_exact(&h_tok, &ok_logits, "f3-healthy-peer");
    let mut s_h2 = model.session(64).unwrap();
    let _ = s_h2.prefill(&[1, 2, 3, 4]).unwrap();
    let mut steps = [
        DecodeStep::new(&mut s_healthy, 8, DecodeMode::Greedy),
        DecodeStep::new(&mut s_h2, 7, DecodeMode::Greedy),
    ];
    model.decode_batch(&mut steps).unwrap();
}

/// F-4 defensive check: `plan_resident_routes` rejects null pointers and invalid offsets.
#[test]
#[ignore = "requires a CUDA device"]
fn f4_plan_resident_routes_rejects_null_pointers_and_bad_offsets() {
    let dev = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = dev.enter().unwrap();
    let r_ids = dev.allocate(8, true).unwrap();
    let mut r_wts = dev.scratch(8).unwrap();
    // pool_base == 0 rejected
    assert!(
        dev.plan_resident_routes(
            &r_ids, &mut r_wts, 0, 128, 32, 64, 2, 4, None, 1, 2, 3, 4, 0
        )
        .is_err()
    );
    // up_off >= slot_bytes rejected
    assert!(
        dev.plan_resident_routes(
            &r_ids, &mut r_wts, 1024, 128, 128, 64, 2, 4, None, 1, 2, 3, 4, 0
        )
        .is_err()
    );
    // gate_ptrs_addr == 0 rejected
    assert!(
        dev.plan_resident_routes(
            &r_ids, &mut r_wts, 1024, 128, 32, 64, 2, 4, None, 0, 2, 3, 4, 0
        )
        .is_err()
    );
}
