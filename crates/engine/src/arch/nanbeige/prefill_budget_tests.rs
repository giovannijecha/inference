//! Deterministic CUDA regression tests for B-1: Nanbeige prefill scratch/tile
//! planning and ragged packed prefill under tight VRAM budgets.

use super::{
    tests::{build_network, synthetic_config},
    workspace::{CudaScratch, INITIAL_SCRATCH_CAP},
};
use crate::{
    CudaCompute, DecodeMode, KvPrecision, LoadOptions,
    cuda::{Cuda, cohort::Packed, device::buffer::fail_alloc_after_for_test},
    runtime::{execution::CudaOut, kv::BLOCK_TOKENS},
};

fn kv_block_bytes(cfg: &super::Config, precision: KvPrecision) -> usize {
    cfg.logical_layers() * BLOCK_TOKENS * precision.bytes_per_token(cfg.heads.kv_width())
}

fn make_tokens(len: usize, seed: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * 7 + seed) % 31 + 1) as u32).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn fixed_tile_reference(
    net: &super::Network<Cuda>,
    context: usize,
    tokens: &[u32],
    tile: usize,
) -> Vec<f32> {
    let mut w = net.workspace(context).unwrap();
    let mut out = vec![0.0f32; net.config.vocab];
    let mut pos = 0usize;
    while pos < tokens.len() {
        let end = (pos + tile).min(tokens.len());
        if end == tokens.len() {
            net.evaluate_cuda(&tokens[pos..end], pos, &mut w, CudaOut::Logits(&mut out))
                .unwrap();
        } else {
            net.evaluate_cuda(&tokens[pos..end], pos, &mut w, CudaOut::State)
                .unwrap();
        }
        pos = end;
    }
    out
}

#[test]
#[ignore = "requires a CUDA device"]
fn b1_single_prefill_tiling_spare_blocks_and_parity() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let blk = kv_block_bytes(&cfg, KvPrecision::F16);
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let scratch_512 = CudaScratch::required_bytes(&cfg, 512);
    let table_640 = 640usize.div_ceil(BLOCK_TOKENS) * 4;
    let kv_640 = 640usize.div_ceil(BLOCK_TOKENS) * blk;

    let prompt64 = make_tokens(64, 2);
    let prompt65 = make_tokens(65, 3);
    let prompt200 = make_tokens(200, 5);
    let prompt512 = make_tokens(512, 7);
    let prompt513 = make_tokens(513, 11);

    // Unconstrained control for full-tile & equivalent fixed-tiling references.
    let ctrl = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            context: Some(640),
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        })
        .unwrap();
    let ref65_fixed64 = fixed_tile_reference(&ctrl, 640, &prompt65, 64);
    let ref200_fixed64 = fixed_tile_reference(&ctrl, 640, &prompt200, 64);
    let ref513_fixed512 = fixed_tile_reference(&ctrl, 640, &prompt513, 512);
    let mut ref65_full = vec![0.0f32; cfg.vocab];
    let mut ref200_full = vec![0.0f32; cfg.vocab];
    let mut ref513_full = vec![0.0f32; cfg.vocab];
    {
        let mut wc = ctrl.workspace(640).unwrap();
        ctrl.evaluate_cuda(&prompt65, 0, &mut wc, CudaOut::Logits(&mut ref65_full))
            .unwrap();
        let mut wc2 = ctrl.workspace(640).unwrap();
        ctrl.evaluate_cuda(&prompt200, 0, &mut wc2, CudaOut::Logits(&mut ref200_full))
            .unwrap();
        let mut wc3 = ctrl.workspace(640).unwrap();
        ctrl.evaluate_cuda(&prompt513, 0, &mut wc3, CudaOut::Logits(&mut ref513_full))
            .unwrap();
    }
    drop(ctrl);

    // 1. Optional spare-block cap (max_batch = None): spare 16x blocks must leave
    //    room for 512-token prefill without downgrading precision or mandatory KV.
    let probe_sp = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base_sp = probe_sp.device.memory().unwrap().allocated;
    let cap_sp = base_sp + 4 * kv_640 + table_640 + scratch_512;
    let net_sp = probe_sp
        .configure_load_options(LoadOptions {
            context: Some(640),
            kv_precision: Some(KvPrecision::F16),
            resident_vram_bytes: Some(cap_sp),
            ..Default::default()
        })
        .unwrap();
    let mut wsp = net_sp.workspace(640).unwrap();
    let mut out_sp = vec![0.0f32; cfg.vocab];
    net_sp
        .evaluate_cuda(&prompt512, 0, &mut wsp, CudaOut::Logits(&mut out_sp))
        .unwrap();
    assert!(net_sp.device.peak_charged_bytes() <= cap_sp);
    drop((wsp, net_sp));

    // 2. Binding explicit cap_64 (max_batch = Some(2)): 64, 65, multi-tile tail 200,
    //    and mixed-length reuse all succeed with 0 cap breach and bit-exact fixed-tile parity.
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap_64 = base + 2 * kv_640 + 2 * table_640 + scratch_64;
    let net = probe
        .configure_load_options(LoadOptions {
            context: Some(640),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            resident_vram_bytes: Some(cap_64),
            ..Default::default()
        })
        .unwrap();
    let mut w = net.workspace(640).unwrap();
    let mut out = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&prompt64, 0, &mut w, CudaOut::Logits(&mut out))
        .unwrap();
    drop(w);

    let mut w65 = net.workspace(640).unwrap();
    net.evaluate_cuda(&prompt65, 0, &mut w65, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref65_fixed64
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "65-tok 64-tiled fallback must be bit-exact with fixed 64-tok tiling"
    );
    let diff65 = max_abs_diff(&out, &ref65_full);
    assert_eq!(argmax(&out), argmax(&ref65_full));
    assert!(diff65 < 1e-4, "65-tok full-tile diff={diff65}");
    drop(w65);

    let mut w200 = net.workspace(640).unwrap();
    net.evaluate_cuda(&prompt200, 0, &mut w200, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref200_fixed64
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "200-tok multi-tile tail must be bit-exact with fixed 64-tok tiling"
    );
    let diff200 = max_abs_diff(&out, &ref200_full);
    assert_eq!(argmax(&out), argmax(&ref200_full));
    assert!(diff200 < 1e-4, "200-tok full-tile diff={diff200}");
    // Reuse across mixed lengths without extra allocation.
    let alloc_stable = net.device.memory().unwrap().allocated;
    drop(w200);
    for len in [18usize, 64, 65, 135] {
        let mut wr = net.workspace(640).unwrap();
        let p = make_tokens(len, len);
        net.evaluate_cuda(&p, 0, &mut wr, CudaOut::Logits(&mut out))
            .unwrap();
        assert!(out.iter().all(|x| x.is_finite()));
        assert_eq!(net.device.memory().unwrap().allocated, alloc_stable);
    }
    assert!(net.device.peak_charged_bytes() <= cap_64);
    drop(net);

    // 3. Binding cap_512: 512 runs in one tile; 513 tiles at <= 512 and matches fixed 512 ref bit-exact.
    let probe2 = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base2 = probe2.device.memory().unwrap().allocated;
    let cap_512 = base2 + kv_640 + table_640 + scratch_512;
    let net2 = probe2
        .configure_load_options(LoadOptions {
            context: Some(640),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_512),
            ..Default::default()
        })
        .unwrap();
    let mut w2 = net2.workspace(640).unwrap();
    let mut out2 = vec![0.0f32; cfg.vocab];
    net2.evaluate_cuda(&prompt513, 0, &mut w2, CudaOut::Logits(&mut out2))
        .unwrap();
    assert_eq!(
        out2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref513_fixed512
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        "513-tok 512-tiled fallback must be bit-exact with fixed 512-tok tiling"
    );
    let diff513 = max_abs_diff(&out2, &ref513_full);
    assert_eq!(argmax(&out2), argmax(&ref513_full));
    assert!(diff513 < 1e-4, "513-tok full-tile diff={diff513}");
    assert!(net2.device.peak_charged_bytes() <= cap_512);
    eprintln!(
        "b1_single diffs vs full tile: d65={diff65:.3e} d200={diff200:.3e} d513={diff513:.3e}"
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn b1_ragged_packed_prefill_under_tight_and_ultratight_caps() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let blk = kv_block_bytes(&cfg, KvPrecision::F16);
    let kv_256 = 256usize.div_ceil(BLOCK_TOKENS) * blk;
    let table_256 = 256usize.div_ceil(BLOCK_TOKENS) * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let packed_bt_3 = 3 * 256usize.div_ceil(BLOCK_TOKENS) * 4;

    let prefix1 = make_tokens(16, 1);
    let prefix2 = make_tokens(32, 2);
    let p0 = make_tokens(90, 5);
    let p1 = make_tokens(50, 9);
    let p2 = make_tokens(17, 13);
    let next_tok = 7u32;

    // Unconstrained single-pass packed control.
    let ctrl = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            context: Some(256),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(3),
            ..Default::default()
        })
        .unwrap();
    let (mut cw0, mut cw1, mut cw2) = (
        ctrl.workspace(256).unwrap(),
        ctrl.workspace(256).unwrap(),
        ctrl.workspace(256).unwrap(),
    );
    ctrl.evaluate_cuda(&prefix1, 0, &mut cw1, CudaOut::State)
        .unwrap();
    ctrl.evaluate_cuda(&prefix2, 0, &mut cw2, CudaOut::State)
        .unwrap();
    let (mut cout0, mut cout1, mut cout2) = (
        vec![0.0f32; cfg.vocab],
        vec![-99.0f32; cfg.vocab],
        vec![0.0f32; cfg.vocab],
    );
    let mut cbatch = Packed::new(3);
    cbatch.push(&p0, 0, &mut *cw0, true, &mut cout0, DecodeMode::Logits);
    cbatch.push(&p1, 16, &mut *cw1, false, &mut cout1, DecodeMode::Greedy);
    cbatch.push(&p2, 32, &mut *cw2, true, &mut cout2, DecodeMode::Greedy);
    let csel = ctrl.prefill_cuda_batch(cbatch).unwrap();
    assert_eq!(csel[0], None);
    assert_eq!(csel[1], None);
    assert!(csel[2].is_some());
    assert!(cout1.iter().all(|&x| x == -99.0));
    let mut cdec1 = vec![0.0f32; cfg.vocab];
    ctrl.evaluate_cuda(
        &[next_tok],
        16 + p1.len(),
        &mut cw1,
        CudaOut::Logits(&mut cdec1),
    )
    .unwrap();
    drop((cw0, cw1, cw2, ctrl));

    // 1. Tight cap: fits 3 lanes + scratch(64) + packed_bt_3 (total=157 > 64 -> chunked packed).
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap = base + 3 * kv_256 + 3 * table_256 + scratch_64 + packed_bt_3;
    let net = probe
        .configure_load_options(LoadOptions {
            context: Some(256),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(3),
            resident_vram_bytes: Some(cap),
            ..Default::default()
        })
        .unwrap();
    let (mut w0, mut w1, mut w2) = (
        net.workspace(256).unwrap(),
        net.workspace(256).unwrap(),
        net.workspace(256).unwrap(),
    );
    net.evaluate_cuda(&prefix1, 0, &mut w1, CudaOut::State)
        .unwrap();
    net.evaluate_cuda(&prefix2, 0, &mut w2, CudaOut::State)
        .unwrap();
    let (mut out0, mut out1, mut out2) = (
        vec![0.0f32; cfg.vocab],
        vec![-99.0f32; cfg.vocab],
        vec![0.0f32; cfg.vocab],
    );
    let mut batch = Packed::new(3);
    batch.push(&p0, 0, &mut *w0, true, &mut out0, DecodeMode::Logits);
    batch.push(&p1, 16, &mut *w1, false, &mut out1, DecodeMode::Greedy);
    batch.push(&p2, 32, &mut *w2, true, &mut out2, DecodeMode::Greedy);
    let sel = net.prefill_cuda_batch(batch).unwrap();
    assert_eq!(
        sel, csel,
        "lane finish/greedy selection must match unconstrained control"
    );
    assert!(
        out1.iter().all(|&x| x == -99.0),
        "finish=false lane must not touch output slice"
    );
    let d0 = max_abs_diff(&out0, &cout0);
    assert_eq!(argmax(&out0), argmax(&cout0));
    assert!(d0 < 1e-4, "packed lane0 diff={d0}");
    // Verify KV causality and clean seq_ids reset by decoding next token on lane 1 (finish=false).
    let mut dec1 = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(
        &[next_tok],
        16 + p1.len(),
        &mut w1,
        CudaOut::Logits(&mut dec1),
    )
    .unwrap();
    let d1 = max_abs_diff(&dec1, &cdec1);
    assert_eq!(argmax(&dec1), argmax(&cdec1));
    assert!(d1 < 1e-4, "packed lane1 follow-up decode diff={d1}");
    assert!(net.device.peak_charged_bytes() <= cap);
    drop((w0, w1, w2, net));

    // 2. Ultra-tight cap: 0 extra bytes even for temp packed block table -> per-lane tiled fallback
    //    preserves all lanes without dropping tokens or reducing concurrency.
    let probe_u = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base_u = probe_u.device.memory().unwrap().allocated;
    let cap_u = base_u + 2 * kv_256 + 2 * table_256 + scratch_64;
    let net_u = probe_u
        .configure_load_options(LoadOptions {
            context: Some(256),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            resident_vram_bytes: Some(cap_u),
            ..Default::default()
        })
        .unwrap();
    let (mut uw0, mut uw1) = (net_u.workspace(256).unwrap(), net_u.workspace(256).unwrap());
    net_u
        .evaluate_cuda(&prefix1, 0, &mut uw1, CudaOut::State)
        .unwrap();
    let (mut uout0, mut uout1) = (vec![0.0f32; cfg.vocab], vec![0.0f32; cfg.vocab]);
    let mut ubatch = Packed::new(2);
    ubatch.push(&p0, 0, &mut *uw0, true, &mut uout0, DecodeMode::Logits);
    ubatch.push(&p1, 16, &mut *uw1, true, &mut uout1, DecodeMode::Logits);
    let usel = net_u.prefill_cuda_batch(ubatch).unwrap();
    assert_eq!(usel, vec![None, None]);
    assert!(max_abs_diff(&uout0, &cout0) < 1e-4);
    assert_eq!(argmax(&uout0), argmax(&cout0));
    assert!(uout1.iter().all(|x| x.is_finite()));
    assert!(net_u.device.peak_charged_bytes() <= cap_u);
    eprintln!("b1_packed diffs vs full pass: lane0={d0:.3e} lane1_dec={d1:.3e}");
}

#[test]
#[ignore = "requires a CUDA device"]
fn b1_mandatory_budget_refusal_and_driver_growth_error_preserve_peer() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let blk = kv_block_bytes(&cfg, KvPrecision::F16);
    let kv_256 = 256usize.div_ceil(BLOCK_TOKENS) * blk;
    let table_256 = 256usize.div_ceil(BLOCK_TOKENS) * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let scratch_256 = CudaScratch::required_bytes(&cfg, 256);

    // 1. Insufficient mandatory budget (below scratch_64): workspace/pool refuses explicitly.
    let probe_m = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base_m = probe_m.device.memory().unwrap().allocated;
    let cap_too_small = base_m + kv_256 + table_256 + scratch_64 - 1;
    let net_m = probe_m
        .configure_load_options(LoadOptions {
            context: Some(256),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_too_small),
            ..Default::default()
        })
        .unwrap();
    assert!(
        net_m.workspace(256).is_err(),
        "mandatory shortfall must fail explicitly"
    );
    assert!(net_m.device.peak_charged_bytes() <= cap_too_small);
    drop(net_m);

    // 2. Feasible scratch growth (64 -> 256) hitting an injected CUDA driver error must NOT
    //    silently retry smaller tiles, must leak 0 B, and must keep healthy peer bit-exact.
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap_grow = base + 2 * kv_256 + 2 * table_256 + scratch_256;
    let net = probe
        .configure_load_options(LoadOptions {
            context: Some(256),
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            resident_vram_bytes: Some(cap_grow),
            ..Default::default()
        })
        .unwrap();
    let mut w_peer = net.workspace(256).unwrap();
    let mut w_fail = net.workspace(256).unwrap();
    let p18 = make_tokens(18, 4);
    let p200 = make_tokens(200, 6);
    net.evaluate_cuda(&p18, 0, &mut w_peer, CudaOut::State)
        .unwrap();
    let mut ref_peer = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&[9], 18, &mut w_peer, CudaOut::Logits(&mut ref_peer))
        .unwrap();

    // Inject driver failure during 64 -> 256 scratch allocation (w_fail starts empty).
    fail_alloc_after_for_test(Some(2));
    let err = net
        .evaluate_cuda(&p200, 0, &mut w_fail, CudaOut::State)
        .unwrap_err();
    fail_alloc_after_for_test(None);
    assert!(
        err.to_string().contains("injected CUDA driver"),
        "driver error must propagate without smaller-tile retry, got: {err}"
    );
    assert!(net.device.peak_charged_bytes() <= cap_grow);
    assert_eq!(net.device.reserved_bytes(), scratch_64);

    // Healthy peer re-evaluates identically after scratch recovery.
    let mut got_peer = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&[9], 18, &mut w_peer, CudaOut::Logits(&mut got_peer))
        .unwrap();
    assert_eq!(
        got_peer.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_peer.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}
