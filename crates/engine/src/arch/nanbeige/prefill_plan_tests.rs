//! Deterministic CUDA regression tests for R6B.2 Stage 1:
//! `prefill_cuda_batch` must propagate non-capacity planning errors (device,
//! lock/invalid state, arithmetic overflow) without invoking a second plan,
//! preparing workspaces, leasing blocks, or mutating outputs, while preserving
//! legitimate capacity fallbacks (`NoFit`, `Fit(1)`) and fail-closed refusal
//! when neither packed nor sequential layouts fit.

use super::{
    prefill_plan::{TilePlan, plan_calls_for_test, reset_plan_seam_for_test},
    tests::{build_network, synthetic_config},
    workspace::{CudaScratch, INITIAL_SCRATCH_CAP},
};
use crate::{
    CudaCompute, DecodeMode, Error, KvPrecision, LoadOptions,
    cuda::{Cuda, cohort::Packed},
    ops::{Ops, WeightType},
    runtime::{execution::CudaOut, kv::BLOCK_TOKENS},
};
use std::sync::{Arc, Barrier};

fn kv_block_bytes(cfg: &super::Config, precision: KvPrecision) -> usize {
    cfg.logical_layers() * BLOCK_TOKENS * precision.bytes_per_token(cfg.heads.kv_width())
}

fn make_tokens(len: usize, seed: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * 7 + seed) % 31 + 1) as u32).collect()
}

#[test]
#[ignore = "requires a CUDA device"]
fn b1_packed_prefill_propagates_non_capacity_planning_errors_without_replan_or_mutation() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 512;
    let net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            context: Some(256),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            ..Default::default()
        })
        .unwrap();

    let p0 = make_tokens(40, 3);
    let p1 = make_tokens(30, 7);

    let cases: [(&str, Error); 3] = [
        (
            "device",
            Error::Device("injected CUDA memory info failure".into()),
        ),
        (
            "invalid_lock",
            Error::invalid("injected nanbeige scratch lock"),
        ),
        (
            "overflow",
            Error::unsupported("CUDA balanced packing size overflow"),
        ),
    ];

    for (label, injected) in cases {
        let mut w0 = net.workspace(256).unwrap();
        let mut w1 = net.workspace(256).unwrap();
        let mut out0 = vec![-77.0f32; cfg.vocab];
        let mut out1 = vec![-88.0f32; cfg.vocab];
        let expected_msg = injected.to_string();
        reset_plan_seam_for_test(Some(Err(injected)));

        let mut batch = Packed::new(2);
        batch.push(&p0, 0, &mut *w0, true, &mut out0, DecodeMode::Logits);
        batch.push(&p1, 0, &mut *w1, true, &mut out1, DecodeMode::Greedy);

        let res = net.prefill_cuda_batch(batch);
        let calls = plan_calls_for_test();
        reset_plan_seam_for_test(None);

        let err = res.expect_err(&format!(
            "case {label}: first-plan non-capacity error must propagate, not fall back and succeed"
        ));
        assert_eq!(
            err.to_string(),
            expected_msg,
            "case {label}: must propagate original error verbatim"
        );
        assert_eq!(
            calls, 1,
            "case {label}: must NOT invoke a second plan_feasible_tile call"
        );
        assert!(
            w0.blocks.is_empty() && w1.blocks.is_empty(),
            "case {label}: must NOT run batch.prepare or allocate lane blocks"
        );
        assert!(
            out0.iter().all(|&x| x == -77.0) && out1.iter().all(|&x| x == -88.0),
            "case {label}: must NOT mutate caller output buffers"
        );
    }

    // Real arithmetic overflow in Cuda::packing_peak_bytes must return Err, not saturate.
    for compute in [CudaCompute::Balanced, CudaCompute::F32] {
        let dev = Cuda::open(0, compute).unwrap();
        let _g = dev.enter().unwrap();
        let q8 = dev
            .matrix(WeightType::Q8_0, 64, 32, vec![0u8; 32 * 2 * 34])
            .unwrap();
        let err = dev
            .packing_peak_bytes(&[&q8], usize::MAX)
            .expect_err("packing_peak_bytes must return overflow error on usize::MAX");
        assert!(
            err.to_string().contains("overflow"),
            "expected overflow error for {compute:?}, got: {err}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn b1_packed_prefill_positive_controls_nofit_fit1_and_neither_fits() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 512;
    let blk = kv_block_bytes(&cfg, KvPrecision::F16);
    let kv_256 = 256usize.div_ceil(BLOCK_TOKENS) * blk;
    let table_256 = 256usize.div_ceil(BLOCK_TOKENS) * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);

    let p0 = make_tokens(40, 5);
    let p1 = make_tokens(30, 11);

    // Reference outputs via ordinary single-sequence evaluation.
    let ctrl = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            context: Some(256),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            ..Default::default()
        })
        .unwrap();
    let mut ref0 = vec![0.0f32; cfg.vocab];
    let mut ref1 = vec![0.0f32; cfg.vocab];
    {
        let mut wr0 = ctrl.workspace(256).unwrap();
        let mut wr1 = ctrl.workspace(256).unwrap();
        ctrl.evaluate_cuda(&p0, 0, &mut wr0, CudaOut::Logits(&mut ref0))
            .unwrap();
        ctrl.evaluate_cuda(&p1, 0, &mut wr1, CudaOut::Logits(&mut ref1))
            .unwrap();
    }
    drop(ctrl);

    // 1. Only packed layout cannot fit (zero extra bytes for packed block table):
    //    call #1 -> NoFit, call #2 -> Fit(40), sequential fallback matches reference bit-exact.
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap_no_bt = base + 2 * kv_256 + 2 * table_256 + scratch_64;
    let net = Arc::new(
        probe
            .configure_load_options(LoadOptions {
                context: Some(256),
                kv_precision: Some(KvPrecision::F16),
                max_batch: Some(2),
                resident_vram_bytes: Some(cap_no_bt),
                ..Default::default()
            })
            .unwrap(),
    );
    {
        let mut w0 = net.workspace(256).unwrap();
        let mut w1 = net.workspace(256).unwrap();
        let mut out0 = vec![0.0f32; cfg.vocab];
        let mut out1 = vec![0.0f32; cfg.vocab];
        reset_plan_seam_for_test(None);
        let mut batch = Packed::new(2);
        batch.push(&p0, 0, &mut *w0, true, &mut out0, DecodeMode::Logits);
        batch.push(&p1, 0, &mut *w1, true, &mut out1, DecodeMode::Logits);
        let sel = net
            .prefill_cuda_batch(batch)
            .expect("sequential fallback must succeed when only packed block table cannot fit");
        assert_eq!(plan_calls_for_test(), 2);
        assert_eq!(sel, vec![None, None]);
        assert_eq!(
            out0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref0.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            out1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert!(net.device.peak_charged_bytes() <= cap_no_bt);
    }

    // 2. Tile 1 is the only feasible packed choice (`Ok(TilePlan::Fit(1))`):
    //    triggers legitimate sequential replan (2 calls) and matches reference bit-exact.
    {
        let mut w0 = net.workspace(256).unwrap();
        let mut w1 = net.workspace(256).unwrap();
        let mut out0 = vec![0.0f32; cfg.vocab];
        let mut out1 = vec![0.0f32; cfg.vocab];
        reset_plan_seam_for_test(Some(Ok(TilePlan::Fit(1))));
        let mut batch = Packed::new(2);
        batch.push(&p0, 0, &mut *w0, true, &mut out0, DecodeMode::Logits);
        batch.push(&p1, 0, &mut *w1, true, &mut out1, DecodeMode::Logits);
        let sel = net
            .prefill_cuda_batch(batch)
            .expect("Fit(1) must cleanly replan sequentially");
        assert_eq!(plan_calls_for_test(), 2);
        assert_eq!(sel, vec![None, None]);
        assert_eq!(
            out0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref0.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            out1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    // 3. Neither layout fits (peer holds the sole scratch(64) live under cap_no_bt):
    //    call #1 -> NoFit, call #2 -> NoFit -> fails cleanly BEFORE batch.prepare.
    {
        let mut w0 = net.workspace(256).unwrap();
        let mut w1 = net.workspace(256).unwrap();
        let mut out0 = vec![-55.0f32; cfg.vocab];
        let mut out1 = vec![-66.0f32; cfg.vocab];
        let held = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        std::thread::scope(|s| {
            let (n1, h_in, h_out) = (Arc::clone(&net), Arc::clone(&held), Arc::clone(&release));
            let t1 = s.spawn(move || {
                let _g = n1.device.enter().unwrap();
                n1.with_scratch(16, |_| {
                    h_in.wait();
                    h_out.wait();
                    Ok(())
                })
                .unwrap();
            });
            held.wait();
            reset_plan_seam_for_test(None);
            let mut batch = Packed::new(2);
            batch.push(&p0, 0, &mut *w0, true, &mut out0, DecodeMode::Logits);
            batch.push(&p1, 0, &mut *w1, true, &mut out1, DecodeMode::Logits);
            let err = net
                .prefill_cuda_batch(batch)
                .expect_err("must fail explicitly when neither packed nor sequential fits");
            assert_eq!(plan_calls_for_test(), 2);
            assert!(
                err.to_string().contains("remaining budget"),
                "expected capacity error, got: {err}"
            );
            assert!(w0.blocks.is_empty() && w1.blocks.is_empty());
            assert!(out0.iter().all(|&x| x == -55.0) && out1.iter().all(|&x| x == -66.0));
            assert!(net.device.peak_charged_bytes() <= cap_no_bt);
            release.wait();
            t1.join().unwrap();
        });
    }
}
