//! Deterministic R-2 regression tests for `nanbeige` concurrent scratch failure
//! and admission races.

use super::{
    cuda_scratch::test_hooks,
    tests::{build_network, synthetic_config},
    weights::Network,
    workspace::{CudaScratch, INITIAL_SCRATCH_CAP},
};
use crate::{
    CudaCompute, KvPrecision, LoadOptions,
    cuda::{Cuda, device::buffer::fail_alloc_after_for_test},
    ops::Ops,
    runtime::{execution::CudaOut, kv::BLOCK_TOKENS},
};
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(5);

struct Gate {
    flag: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            flag: Mutex::new(false),
            cv: Condvar::new(),
        })
    }
    fn open(&self) {
        *self.flag.lock().unwrap() = true;
        self.cv.notify_all();
    }
    fn wait(&self, label: &str) {
        let deadline = Instant::now() + TIMEOUT;
        let mut g = self.flag.lock().unwrap();
        while !*g {
            let rem = deadline.saturating_duration_since(Instant::now());
            assert!(!rem.is_zero(), "timed out waiting on gate: {label}");
            let (ng, _) = self.cv.wait_timeout(g, rem).unwrap();
            g = ng;
        }
    }
}

struct HookReset;
impl Drop for HookReset {
    fn drop(&mut self) {
        test_hooks::set_from_promise_before_reserve(None);
        test_hooks::set_lease_drop_before_restore(None);
        fail_alloc_after_for_test(None);
    }
}

fn kv_bytes(cfg: &super::Config, ctx: usize) -> usize {
    let blk = cfg.logical_layers()
        * BLOCK_TOKENS
        * KvPrecision::F16.bytes_per_token(cfg.heads.kv_width());
    ctx.div_ceil(BLOCK_TOKENS) * blk
}

fn table_bytes(ctx: usize) -> usize {
    ctx.div_ceil(BLOCK_TOKENS) * 4
}

fn capped_net(cfg: &super::Config, extra_bytes: usize) -> (Arc<Network<Cuda>>, usize) {
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap = base + extra_bytes;
    let net = Arc::new(
        probe
            .configure_load_options(LoadOptions {
                kv_precision: Some(KvPrecision::F16),
                max_batch: Some(2),
                resident_vram_bytes: Some(cap),
                ..Default::default()
            })
            .unwrap(),
    );
    (net, cap)
}

type HookFn = Arc<dyn Fn() + Send + Sync>;

fn arm_once(setter: fn(Option<HookFn>), label: &'static str) -> (Arc<Gate>, Arc<Gate>) {
    let hit = Gate::new();
    let resume = Gate::new();
    let armed = Arc::new(AtomicBool::new(true));
    let (h, r) = (Arc::clone(&hit), Arc::clone(&resume));
    setter(Some(Arc::new(move || {
        if armed.swap(false, Ordering::SeqCst) {
            h.open();
            r.wait(label);
        }
    })));
    (hit, resume)
}

#[test]
#[ignore = "requires a CUDA device"]
fn r2_a_from_promise_failure_must_not_coexist_with_idle_or_block_valid_work() {
    let _reset = HookReset;
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let kv_128 = kv_bytes(&cfg, 128);
    let tbl_128 = table_bytes(128);
    let s64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let s128 = CudaScratch::required_bytes(&cfg, 128);
    assert!(s128 > s64 && s128 < 2 * s64);

    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % cfg.vocab as u32).collect();
    let prompt100: Vec<u32> = (0..100).map(|i| (i * 3 + 1) % cfg.vocab as u32).collect();
    let extra = 2 * kv_128 + 2 * tbl_128 + 2 * s64;

    // Equal-cap control (no race): both a 3rd workspace and 100-token prefill succeed.
    {
        let (net, cap) = capped_net(&cfg, extra);
        let mut w1 = net.workspace(128).unwrap();
        let mut w2 = net.workspace(128).unwrap();
        net.evaluate_cuda(&prompt18, 0, &mut w2, CudaOut::State)
            .unwrap();
        drop(
            net.workspace(128)
                .expect("equal-cap control: 3rd workspace fits"),
        );
        net.evaluate_cuda(&prompt100, 0, &mut w1, CudaOut::State)
            .expect("equal-cap control: 100-token prefill fits");
        assert!(net.device.peak_charged_bytes() <= cap);
    }

    // Race (a): Thread A enters FromPromise(s64) for prompt100 via public evaluate_cuda;
    // Thread B finishes Fresh(s64) and stores idle; Thread A fails reserve(s128 - s64).
    let (net, cap) = capped_net(&cfg, extra);
    let observer = net.device.context_observer();
    let mut w1 = net.workspace(128).unwrap();
    let mut w2 = net.workspace(128).unwrap();
    let (paused, resume) = arm_once(test_hooks::set_from_promise_before_reserve, "resume_a");

    let res_a = std::thread::scope(|s| {
        let n_a = Arc::clone(&net);
        let pr100 = &prompt100;
        let w1_ref = &mut w1;
        let ha = s.spawn(move || n_a.evaluate_cuda(pr100, 0, w1_ref, CudaOut::State));
        paused.wait("a_paused");
        net.evaluate_cuda(&prompt18, 0, &mut w2, CudaOut::State)
            .expect("peer B succeeds via Fresh(s64)");
        resume.open();
        ha.join().unwrap()
    });
    test_hooks::set_from_promise_before_reserve(None);
    assert!(res_a.is_err());

    let (has_idle, has_promise, active, live) = {
        let g = net.shared_scratch.lock().unwrap();
        (g.idle.is_some(), g.promise.is_some(), g.active, g.live)
    };
    assert_eq!((active, live, has_idle, has_promise), (0, 0, true, false));
    assert_eq!(net.device.reserved_bytes(), 0);
    assert!(net.device.peak_charged_bytes() <= cap);
    assert!(net.device.memory().unwrap().peak_allocated <= cap);

    // Valid work and clean retry succeed under the binding cap.
    drop(
        net.workspace(128)
            .expect("valid 3rd workspace must not be blocked"),
    );
    net.evaluate_cuda(&prompt100, 0, &mut w1, CudaOut::State)
        .expect("clean retry of prompt100 must succeed");
    let mut out = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&[7], prompt18.len(), &mut w2, CudaOut::Greedy(&mut out))
        .expect("healthy peer w2 must decode");
    assert!(out.iter().all(|x| x.is_finite()));

    drop((w1, w2, net));
    assert!(!observer.is_alive(), "Context leaked after R-2(a) teardown");
}

#[test]
#[ignore = "requires a CUDA device"]
fn r2_b_failure_after_acquire_must_not_starve_healthy_peer() {
    let _reset = HookReset;
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let kv_64 = kv_bytes(&cfg, 64);
    let tbl_64 = table_bytes(64);
    let s64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % cfg.vocab as u32).collect();

    let ref_net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        })
        .unwrap();
    let mut w_ref = ref_net.workspace(64).unwrap();
    ref_net
        .evaluate_cuda(&prompt18, 0, &mut w_ref, CudaOut::State)
        .unwrap();
    let mut ref_out = vec![0.0f32; cfg.vocab];
    let ref_t1 = ref_net
        .evaluate_cuda(
            &[5],
            prompt18.len(),
            &mut w_ref,
            CudaOut::Greedy(&mut ref_out),
        )
        .unwrap();
    let ref_t2 = ref_net
        .evaluate_cuda(
            &[6],
            prompt18.len() + 1,
            &mut w_ref,
            CudaOut::Greedy(&mut ref_out),
        )
        .unwrap();

    let (net, cap) = capped_net(&cfg, 2 * kv_64 + 2 * tbl_64 + s64);
    let observer = net.device.context_observer();
    let mut w1 = net.workspace(64).unwrap();
    let mut w2 = net.workspace(64).unwrap();
    net.evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::State)
        .unwrap();
    let mut out = vec![0.0f32; cfg.vocab];
    assert_eq!(
        net.evaluate_cuda(&[5], prompt18.len(), &mut w1, CudaOut::Greedy(&mut out))
            .unwrap(),
        ref_t1
    );
    let old_scratch_id = w1.decode_graph.as_ref().unwrap().0.scratch_alloc_id;
    assert_eq!(w1.decode_graph_stats.captures, 1);
    assert!(
        net.workspace(64).is_err(),
        "control: 3rd workspace exceeds binding cap"
    );

    let (hit, resume) = arm_once(test_hooks::set_lease_drop_before_restore, "resume_drop");
    let (res_a, stolen_w3) = std::thread::scope(|s| {
        let n_a = Arc::clone(&net);
        let bad_tok = [cfg.vocab as u32 + 7, 1];
        let w2_ref = &mut w2;
        let ha = s.spawn(move || n_a.evaluate_cuda(&bad_tok, 0, w2_ref, CudaOut::State));
        hit.wait("at_boundary");
        let w3_res = net.workspace(64);
        resume.open();
        (ha.join().unwrap(), w3_res)
    });
    test_hooks::set_lease_drop_before_restore(None);
    assert!(res_a.is_err());
    assert!(
        stolen_w3.is_err(),
        "concurrent workspace() must not steal promised scratch"
    );

    let (has_idle, has_promise, active, live) = {
        let g = net.shared_scratch.lock().unwrap();
        (g.idle.is_some(), g.promise.is_some(), g.active, g.live)
    };
    assert_eq!((active, live, has_idle, has_promise), (0, 0, false, true));
    assert_eq!(net.device.reserved_bytes(), s64);

    // Healthy peer w1 resumes, recaptures on fresh scratch_alloc_id (no stale replay), matches ref.
    let t2 = net
        .evaluate_cuda(&[6], prompt18.len() + 1, &mut w1, CudaOut::Greedy(&mut out))
        .expect("healthy peer w1 must resume cleanly");
    assert_eq!(t2, ref_t2);
    assert_ne!(
        w1.decode_graph.as_ref().unwrap().0.scratch_alloc_id,
        old_scratch_id
    );
    assert_eq!(w1.decode_graph_stats.captures, 2);
    assert!(net.device.peak_charged_bytes() <= cap);
    assert!(net.device.memory().unwrap().peak_allocated <= cap);

    drop((w1, w2, stolen_w3, net));
    assert!(!observer.is_alive(), "Context leaked after R-2(b) teardown");
}

#[test]
#[ignore = "requires a CUDA device"]
fn r2_b_unwind_after_acquire_must_preserve_promise_and_healthy_peer() {
    let _reset = HookReset;
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let s64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % cfg.vocab as u32).collect();

    let (net, cap) = capped_net(&cfg, 2 * kv_bytes(&cfg, 64) + 2 * table_bytes(64) + s64);
    let mut w1 = net.workspace(64).unwrap();
    let _w2 = net.workspace(64).unwrap();
    net.evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::State)
        .unwrap();

    let (hit, resume) = arm_once(test_hooks::set_lease_drop_before_restore, "resume_unwind");
    let (panicked, stolen_w3) = std::thread::scope(|s| {
        let n_a = Arc::clone(&net);
        let ha = s.spawn(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = n_a.device.enter().unwrap();
                let _ = n_a.with_scratch(18, |_scratch| -> crate::Result<()> {
                    panic!("simulated unwind inside scratch closure");
                });
            }))
            .is_err()
        });
        hit.wait("at_unwind_boundary");
        let w3_res = net.workspace(64);
        resume.open();
        (ha.join().unwrap(), w3_res)
    });
    test_hooks::set_lease_drop_before_restore(None);
    assert!(panicked && stolen_w3.is_err());

    let mut out = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&[5], prompt18.len(), &mut w1, CudaOut::Greedy(&mut out))
        .expect("healthy peer w1 must resume after unwind");
    assert!(out.iter().all(|x| x.is_finite()));
    assert!(net.device.peak_charged_bytes() <= cap);
}

#[test]
#[ignore = "requires a CUDA device"]
fn r2_b_partial_alloc_failure_in_from_promise_and_grow_must_preserve_promise() {
    let _reset = HookReset;
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let s64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let s128 = CudaScratch::required_bytes(&cfg, 128);
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % cfg.vocab as u32).collect();
    let prompt100: Vec<u32> = (0..100).map(|i| (i * 3 + 1) % cfg.vocab as u32).collect();

    // Case 1: partial driver alloc failure inside Acquire::FromPromise (4th buffer fails).
    {
        let (net, cap) = capped_net(&cfg, 2 * kv_bytes(&cfg, 64) + 2 * table_bytes(64) + s64);
        let mut w1 = net.workspace(64).unwrap();
        let mut w2 = net.workspace(64).unwrap();
        let (hit, resume) = arm_once(test_hooks::set_lease_drop_before_restore, "resume_fp");
        let (res_a, stolen_w3) = std::thread::scope(|s| {
            let n_a = Arc::clone(&net);
            let pr = &prompt18;
            let w2_ref = &mut w2;
            let ha = s.spawn(move || {
                fail_alloc_after_for_test(Some(3));
                let r = n_a.evaluate_cuda(pr, 0, w2_ref, CudaOut::State);
                fail_alloc_after_for_test(None);
                r
            });
            hit.wait("at_partial_fp");
            let w3_res = net.workspace(64);
            resume.open();
            (ha.join().unwrap(), w3_res)
        });
        test_hooks::set_lease_drop_before_restore(None);
        assert!(res_a.is_err() && stolen_w3.is_err());
        net.evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::State)
            .expect("healthy peer w1 succeeds after partial FromPromise failure");
        assert!(net.device.peak_charged_bytes() <= cap);
    }

    // Case 2: partial driver alloc failure inside Acquire::Grow (64 -> 128, 5th buffer fails).
    {
        let tbl_128 = table_bytes(128);
        let (net, cap) = capped_net(&cfg, 2 * kv_bytes(&cfg, 128) + 2 * tbl_128 + s128);
        let mut w1 = net.workspace(128).unwrap();
        let mut w2 = net.workspace(128).unwrap();
        net.evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::State)
            .unwrap();
        let steal_size = (s128 - s64) + tbl_128;

        let (hit, resume) = arm_once(test_hooks::set_lease_drop_before_restore, "resume_grow");
        let (res_a, stolen) = std::thread::scope(|s| {
            let n_a = Arc::clone(&net);
            let pr100 = &prompt100;
            let w2_ref = &mut w2;
            let ha = s.spawn(move || {
                fail_alloc_after_for_test(Some(4));
                let r = n_a.evaluate_cuda(pr100, 0, w2_ref, CudaOut::State);
                fail_alloc_after_for_test(None);
                r
            });
            hit.wait("at_partial_grow");
            let steal_res = net.device.reserve(steal_size);
            resume.open();
            (ha.join().unwrap(), steal_res)
        });
        test_hooks::set_lease_drop_before_restore(None);
        assert!(res_a.is_err() && stolen.is_err());
        assert_eq!(net.device.reserved_bytes(), s64);
        let mut out = vec![0.0f32; cfg.vocab];
        net.evaluate_cuda(&[7], prompt18.len(), &mut w1, CudaOut::Greedy(&mut out))
            .expect("healthy peer w1 resumes after partial Grow failure");
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(net.device.peak_charged_bytes() <= cap);
    }
}
