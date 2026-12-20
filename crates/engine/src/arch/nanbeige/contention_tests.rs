//! Deterministic and concurrent CUDA budget contention tests for `nanbeige`.

use super::{
    tests::{build_network, synthetic_config},
    workspace::{CudaScratch, INITIAL_SCRATCH_CAP},
};
use crate::{
    CudaCompute, KvPrecision, LoadOptions,
    cuda::Cuda,
    ops::Ops,
    runtime::{execution::CudaOut, kv::BLOCK_TOKENS},
};
use std::sync::{Arc, Barrier};

fn kv_block_bytes(cfg: &super::Config, precision: KvPrecision) -> usize {
    cfg.logical_layers() * BLOCK_TOKENS * precision.bytes_per_token(cfg.heads.kv_width())
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_load_rejection_arc_views_and_deterministic_contention() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();
    let kv_64 = 64usize.div_ceil(BLOCK_TOKENS) * kv_block_bytes(&cfg, KvPrecision::F16);
    let table_64 = 64usize.div_ceil(BLOCK_TOKENS) * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);

    // 1. Model load rejects already-exceeded resident_vram_bytes before publishing.
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    assert!(
        probe
            .configure_load_options(LoadOptions {
                resident_vram_bytes: Some(base - 1),
                ..Default::default()
            })
            .is_err()
    );

    // 2. Arc view lifetime: dropping a view does NOT release charge; dropping last owner does.
    let dev = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = dev.enter().unwrap();
    let b0 = dev.memory().unwrap().allocated;
    let buf = dev.allocate(256, false).unwrap();
    let view = buf.slice_bytes_aligned(0, 512, 256).unwrap();
    assert_eq!(dev.memory().unwrap().allocated, b0 + 1024);
    drop(buf);
    assert_eq!(dev.memory().unwrap().allocated, b0 + 1024);
    drop(view);
    assert_eq!(dev.memory().unwrap().allocated, b0);
    drop(_g);
    drop(dev);

    // 3. Deterministic contention: winner holds scratch live while competitor is rejected,
    //    then competitor retries and succeeds after winner releases.
    let probe_d = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base_d = probe_d.device.memory().unwrap().allocated;
    let cap_d = base_d + 2 * kv_64 + 2 * table_64 + scratch_64;
    let net_d = Arc::new(
        probe_d
            .configure_load_options(LoadOptions {
                kv_precision: Some(KvPrecision::F16),
                max_batch: Some(2),
                resident_vram_bytes: Some(cap_d),
                ..Default::default()
            })
            .unwrap(),
    );
    let wd1 = net_d.workspace(64).unwrap();
    let mut wd2 = net_d.workspace(64).unwrap();
    let held = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    std::thread::scope(|s| {
        let (n1, h_in, h_out) = (Arc::clone(&net_d), Arc::clone(&held), Arc::clone(&release));
        let t1 = s.spawn(move || {
            let _g = n1.device.enter().unwrap();
            n1.with_scratch(18, |_scratch| {
                h_in.wait();
                h_out.wait();
                Ok(())
            })
            .unwrap();
        });
        held.wait();
        // While t1 holds scratch(64) live, a competing scratch request AND a 3rd workspace are both refused.
        assert!(
            net_d
                .evaluate_cuda(&prompt18, 0, &mut wd2, CudaOut::State)
                .is_err()
        );
        assert!(net_d.workspace(64).is_err());
        assert!(net_d.device.memory().unwrap().peak_allocated <= cap_d);
        assert!(net_d.device.peak_charged_bytes() <= cap_d);
        release.wait();
        t1.join().unwrap();
    });
    // After t1 released scratch(64) back to idle, competitor retries and succeeds within cap.
    let mut out = vec![0.0f32; cfg.vocab];
    net_d
        .evaluate_cuda(&prompt18, 0, &mut wd2, CudaOut::Logits(&mut out))
        .unwrap();
    assert!(out.iter().all(|x| x.is_finite()));
    assert_eq!(net_d.device.memory().unwrap().allocated, cap_d);
    assert_eq!(net_d.device.peak_charged_bytes(), cap_d);
    drop((wd1, wd2, net_d));

    // 4. Stress rounds (24 scratch + 48 workspace): 0 breaches of allocated, peak_allocated, peak_charged.
    for _ in 0..24 {
        let p = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
        let b = p.device.memory().unwrap().allocated;
        let cap = b + 2 * kv_64 + 2 * table_64 + scratch_64;
        let net = Arc::new(
            p.configure_load_options(LoadOptions {
                kv_precision: Some(KvPrecision::F16),
                max_batch: Some(2),
                resident_vram_bytes: Some(cap),
                ..Default::default()
            })
            .unwrap(),
        );
        let mut w1 = net.workspace(64).unwrap();
        let mut w2 = net.workspace(64).unwrap();
        let bar = Arc::new(Barrier::new(2));
        std::thread::scope(|s| {
            let (n1, b1, pr1) = (Arc::clone(&net), Arc::clone(&bar), &prompt18);
            let h1 = s.spawn(move || {
                b1.wait();
                n1.evaluate_cuda(pr1, 0, &mut w1, CudaOut::State)
            });
            let (n2, b2, pr2) = (Arc::clone(&net), Arc::clone(&bar), &prompt18);
            let h2 = s.spawn(move || {
                b2.wait();
                n2.evaluate_cuda(pr2, 0, &mut w2, CudaOut::State)
            });
            let (r1, r2) = (h1.join().unwrap(), h2.join().unwrap());
            assert!(r1.is_ok() || r2.is_ok());
        });
        assert!(net.device.memory().unwrap().peak_allocated <= cap);
        assert!(net.device.peak_charged_bytes() <= cap);
    }
    for _ in 0..48 {
        let p = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
        let b = p.device.memory().unwrap().allocated;
        let cap = b + kv_64 + table_64 + scratch_64;
        let net = Arc::new(
            p.configure_load_options(LoadOptions {
                kv_precision: Some(KvPrecision::F16),
                max_batch: Some(1),
                resident_vram_bytes: Some(cap),
                ..Default::default()
            })
            .unwrap(),
        );
        drop(net.workspace(64).unwrap());
        let bar = Arc::new(Barrier::new(2));
        let (r1, r2) = std::thread::scope(|s| {
            let (n1, b1) = (Arc::clone(&net), Arc::clone(&bar));
            let h1 = s.spawn(move || {
                b1.wait();
                n1.workspace(64)
            });
            let (n2, b2) = (Arc::clone(&net), Arc::clone(&bar));
            let h2 = s.spawn(move || {
                b2.wait();
                n2.workspace(64)
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        assert!(r1.is_ok() ^ r2.is_ok(), "exactly one workspace must win");
        assert!(net.device.memory().unwrap().peak_allocated <= cap);
        assert!(net.device.peak_charged_bytes() <= cap);
        drop((r1, r2));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_context_destroyed_in_process_after_into_credit_and_shared_views() {
    let dev = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let observer = dev.context_observer();

    // 1. Shared view prevents unwrapping into_credit; dropping final view releases charge and context.
    {
        let _g = dev.enter().unwrap();
        let b0 = dev.memory().unwrap().allocated;
        let buf = dev.allocate(256, false).unwrap();
        let view = buf.slice_bytes_aligned(0, 512, 256).unwrap();
        assert!(buf.into_credit().is_none());
        assert_eq!(dev.memory().unwrap().allocated, b0 + 1024);
        drop(view);
        assert_eq!(dev.memory().unwrap().allocated, b0);
    }

    // 1b. Driver allocation failure in Buffer::new_with_credit rolls back credit cleanly.
    {
        let _g = dev.enter().unwrap();
        let mem0 = dev.memory().unwrap();
        let credit = dev.reserve(256).unwrap();
        crate::cuda::device::buffer::fail_alloc_after_for_test(Some(0));
        assert!(dev.allocate_words_with_credit(64, true, credit).is_err());
        crate::cuda::device::buffer::fail_alloc_after_for_test(None);
        assert_eq!(dev.reserved_bytes(), 0);
        let mem1 = dev.memory().unwrap();
        assert_eq!(
            (mem1.allocated, mem1.peak_allocated),
            (mem0.allocated, mem0.peak_allocated)
        );
    }

    // 2. Sole-owner Buffer::into_credit must NOT leak Arc<Context>.
    let credit = {
        let _g = dev.enter().unwrap();
        let buf = dev.allocate(256, false).unwrap();
        buf.into_credit().expect("sole owner converts to credit")
    };
    drop(credit);
    drop(dev);
    assert!(
        !observer.is_alive(),
        "Context leaked after Buffer::into_credit: strong_count={}",
        observer.strong_count()
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_repeated_scratch_growth_and_teardown_destroys_context_in_process() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();
    let prompt200: Vec<u32> = (0..200).map(|i| (i * 3 + 1) % 32).collect();

    for cycle in 0..3 {
        let net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
            .configure_load_options(LoadOptions {
                kv_precision: Some(KvPrecision::F16),
                ..Default::default()
            })
            .unwrap();
        let observer = net.device.context_observer();
        let mut w = net.workspace(256).unwrap();
        net.evaluate_cuda(&prompt18, 0, &mut w, CudaOut::State)
            .unwrap();
        net.evaluate_cuda(&prompt200, 0, &mut w, CudaOut::State)
            .unwrap();
        let mut out = vec![0.0f32; cfg.vocab];
        net.evaluate_cuda(&[7], prompt200.len(), &mut w, CudaOut::Logits(&mut out))
            .unwrap();
        assert!(out.iter().all(|x| x.is_finite()));
        drop((w, net));
        assert!(
            !observer.is_alive(),
            "Context leaked in cycle {cycle} after CudaScratch::into_credit: strong_count={}",
            observer.strong_count()
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_cross_context_credit_rejected_in_release_without_double_release() {
    let dev_a = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let dev_b = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let obs_a = dev_a.context_observer();
    let obs_b = dev_b.context_observer();

    let mut c_a = dev_a.reserve(256).unwrap();
    let mut c_b = dev_b.reserve(256).unwrap();
    let split_a = c_a.split(128).unwrap();
    let split_b = c_b.split(128).unwrap();

    // 1. Cross-context merge rejected without mutating c_a or double-releasing split_b.
    assert!(c_a.merge(split_b).is_err());
    assert_eq!(c_a.bytes(), 128);
    assert_eq!(dev_a.reserved_bytes(), 256);
    assert_eq!(dev_b.reserved_bytes(), 128);

    // 2. Cross-context Buffer::new_with_credit rejected before cuMemAlloc; split_a releases once.
    {
        let _g = dev_b.enter().unwrap();
        let alloc_b_before = dev_b.memory().unwrap().allocated;
        assert!(
            dev_b
                .allocate_words_with_credit(32, false, split_a)
                .is_err()
        );
        assert_eq!(dev_b.memory().unwrap().allocated, alloc_b_before);
        assert_eq!(dev_a.reserved_bytes(), 128);
        assert_eq!(dev_b.reserved_bytes(), 128);
    }

    drop((c_a, c_b));
    assert_eq!((dev_a.reserved_bytes(), dev_b.reserved_bytes()), (0, 0));
    drop((dev_a, dev_b));
    assert!(!obs_a.is_alive() && !obs_b.is_alive());
}
