//! Deterministic CUDA resident-ceiling and budget regression tests for `nanbeige`.

use super::{
    cuda_batch::batch_aux_required_bytes,
    tests::{build_network, synthetic_config},
    workspace::{CudaScratch, INITIAL_SCRATCH_CAP},
};
use crate::{
    CudaCompute, DecodeMode, KvPrecision, LoadOptions,
    cuda::Cuda,
    ops::Ops,
    runtime::{execution::CudaOut, kv::BLOCK_TOKENS},
};

fn kv_block_bytes(cfg: &super::Config, precision: KvPrecision) -> usize {
    cfg.logical_layers() * BLOCK_TOKENS * precision.bytes_per_token(cfg.heads.kv_width())
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_required_byte_formulas_match_exact_cuda_allocations() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = net.device.memory().unwrap().allocated;
    let _g = net.device.enter().unwrap();

    for cap in [INITIAL_SCRATCH_CAP, 256] {
        let s = CudaScratch::allocate(&net.device, &cfg, cap).unwrap();
        let actual = net.device.memory().unwrap().allocated - base;
        assert_eq!(actual, CudaScratch::required_bytes(&cfg, cap));
        drop(s);
        assert_eq!(net.device.memory().unwrap().allocated, base);
    }

    drop(_g);
    let mut w1 = net.workspace(64).unwrap();
    let mut w2 = net.workspace(64).unwrap();
    let prompt: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();
    net.evaluate_cuda(&prompt, 0, &mut w1, CudaOut::State)
        .unwrap();
    net.evaluate_cuda(&prompt, 0, &mut w2, CudaOut::State)
        .unwrap();
    let before_batch = net.device.memory().unwrap().allocated;
    let mut o1 = vec![0.0f32; cfg.vocab];
    let mut o2 = vec![0.0f32; cfg.vocab];
    {
        let mut works = [&mut *w1, &mut *w2];
        let mut outs = [o1.as_mut_slice(), o2.as_mut_slice()];
        net.evaluate_cuda_batch(
            &[7, 9],
            &[prompt.len(), prompt.len()],
            &mut works,
            &mut outs,
            &[DecodeMode::Logits, DecodeMode::Logits],
        )
        .unwrap();
    }
    let actual_batch = net.device.memory().unwrap().allocated - before_batch;
    assert_eq!(
        actual_batch,
        batch_aux_required_bytes(8, 64, cfg.heads, cfg.vocab)
    );
    drop((w1, w2));
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_resident_cap_bounds_pool_workspace_prefill_decode_and_reuse() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();

    // Reference decode on uncapped network for bit-exact peer checks.
    let ref_net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        })
        .unwrap();
    let mut w_ref = ref_net.workspace(64).unwrap();
    let mut ref_pre = vec![0.0f32; cfg.vocab];
    let mut ref_dec = vec![0.0f32; cfg.vocab];
    ref_net
        .evaluate_cuda(&prompt18, 0, &mut w_ref, CudaOut::Logits(&mut ref_pre))
        .unwrap();
    ref_net
        .evaluate_cuda(
            &[7],
            prompt18.len(),
            &mut w_ref,
            CudaOut::Logits(&mut ref_dec),
        )
        .unwrap();
    drop((w_ref, ref_net));

    let bytes_per_block = kv_block_bytes(&cfg, KvPrecision::F16);
    let req_blocks = 64usize.div_ceil(BLOCK_TOKENS);
    let mandatory_kv = req_blocks * bytes_per_block;
    let table_64 = req_blocks * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);

    // 1. Tight logical resident_vram_bytes: fits model + 4 mandatory + 4 optional + table + scratch(64).
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap = base + mandatory_kv + 4 * bytes_per_block + table_64 + scratch_64;
    let net = probe
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            resident_vram_bytes: Some(cap),
            ..Default::default()
        })
        .unwrap();
    let mut w1 = net.workspace(64).unwrap();
    assert_eq!(net.prefix_cache_stats().total_blocks, req_blocks + 4);
    let m_ws = net.device.memory().unwrap();
    assert_eq!(m_ws.allocated, base + 8 * bytes_per_block + table_64);
    assert!(m_ws.allocated <= cap && m_ws.peak_allocated <= cap);

    let mut l_pre = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::Logits(&mut l_pre))
        .unwrap();
    let m_pre = net.device.memory().unwrap();
    assert_eq!(m_pre.allocated, cap);
    assert_eq!(m_pre.peak_allocated, cap);
    assert!(m_pre.free >= crate::runtime::placement::window::DRIVER_HEADROOM);

    // Second workspace needs another block_table_dev (+16 B > cap): refused with 0 B leak.
    assert!(net.workspace(64).is_err());
    let m_refused = net.device.memory().unwrap();
    assert_eq!(m_refused.allocated, cap);
    assert_eq!(m_refused.peak_allocated, cap);

    // Decode step reuses scratch(64) with zero growth and stays bit-exact.
    let mut l_dec = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&[7], prompt18.len(), &mut w1, CudaOut::Logits(&mut l_dec))
        .unwrap();
    assert_eq!(
        l_dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(net.device.memory().unwrap().peak_allocated, cap);

    // Mid-op error (invalid token ID) drops leased scratch cleanly; subsequent valid run recovers within cap.
    let bad = vec![cfg.vocab as u32 + 5, 0];
    assert!(
        net.evaluate_cuda(&bad, prompt18.len() + 1, &mut w1, CudaOut::State)
            .is_err()
    );
    assert_eq!(net.device.memory().unwrap().allocated, cap - scratch_64);
    let mut l_retry = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::Logits(&mut l_retry))
        .unwrap();
    assert_eq!(net.device.memory().unwrap().allocated, cap);
    assert_eq!(net.device.memory().unwrap().peak_allocated, cap);

    // Already-materialized scratch: drop w1 and open workspace(128) (8 blocks + 32 B table);
    // pool already has 8 blocks, scratch(64) is already resident -> no double charge!
    drop(w1);
    let m_after_drop = net.device.memory().unwrap();
    assert_eq!(m_after_drop.allocated, cap - table_64);
    // Now resize-capable cap (extra 16 B for 128-tok table) succeeds without double-charging scratch(64).
    drop(net);

    let cap_reuse = base + 8 * bytes_per_block + 32 + scratch_64;
    let net_reuse = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            resident_vram_bytes: Some(cap_reuse),
            ..Default::default()
        })
        .unwrap();
    let mut wr1 = net_reuse.workspace(64).unwrap();
    net_reuse
        .evaluate_cuda(&prompt18, 0, &mut wr1, CudaOut::State)
        .unwrap();
    drop(wr1);
    // Pool has 8 blocks and scratch(64) is already materialized; opening workspace(128) (32 B table)
    // must fit without double-charging scratch(64).
    let mut wr2 = net_reuse.workspace(128).unwrap();
    net_reuse
        .evaluate_cuda(&prompt18, 0, &mut wr2, CudaOut::State)
        .unwrap();
    let m_reuse = net_reuse.device.memory().unwrap();
    assert_eq!(m_reuse.allocated, cap_reuse);
    assert_eq!(m_reuse.peak_allocated, cap_reuse);
    drop((wr2, net_reuse));

    // 2. Cap too small even for mandatory storage (missing 4 KiB): refuses before allocating anything.
    let cap_too_small = base + mandatory_kv + table_64 + scratch_64 - 4096;
    let net_small = build_network(cfg, Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            resident_vram_bytes: Some(cap_too_small),
            ..Default::default()
        })
        .unwrap();
    assert!(net_small.workspace(64).is_err());
    let m_small = net_small.device.memory().unwrap();
    assert_eq!(m_small.allocated, base);
    assert_eq!(m_small.peak_allocated, base);
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_resident_cap_bounds_scratch_growth_and_preserves_healthy_peer() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();
    let prompt200: Vec<u32> = (0..200).map(|i| (i * 3 + 1) % 32).collect();

    let bytes_per_block = kv_block_bytes(&cfg, KvPrecision::F16);
    let req_256 = 256usize.div_ceil(BLOCK_TOKENS);
    let kv_256 = req_256 * bytes_per_block;
    let table_256 = req_256 * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let scratch_256 = CudaScratch::required_bytes(&cfg, 256);

    // Reference decode for healthy peer verification.
    let ref_net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        })
        .unwrap();
    let mut wr = ref_net.workspace(256).unwrap();
    let mut ref_dec = vec![0.0f32; cfg.vocab];
    ref_net
        .evaluate_cuda(&prompt18, 0, &mut wr, CudaOut::State)
        .unwrap();
    ref_net
        .evaluate_cuda(&[7], prompt18.len(), &mut wr, CudaOut::Logits(&mut ref_dec))
        .unwrap();
    drop((wr, ref_net));

    // Cap allows 2 sessions (2 * mandatory_kv_256 + 2 * table_256) + scratch(64), NOT scratch(256).
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap_no_grow = base + 2 * kv_256 + 2 * table_256 + scratch_64;
    let net = probe
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            resident_vram_bytes: Some(cap_no_grow),
            ..Default::default()
        })
        .unwrap();
    let mut w1 = net.workspace(256).unwrap();
    let mut w2 = net.workspace(256).unwrap();
    net.evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::State)
        .unwrap();
    let m_before = net.device.memory().unwrap();
    assert_eq!(m_before.allocated, cap_no_grow);
    assert_eq!(m_before.peak_allocated, cap_no_grow);

    // Direct scratch(256) growth is refused atomically without breaching cap or dropping scratch(64).
    {
        let _g = net.device.enter().unwrap();
        assert!(net.with_scratch(200, |_| Ok(())).is_err());
    }
    let m_refused = net.device.memory().unwrap();
    assert_eq!(m_refused.allocated, cap_no_grow);
    assert_eq!(m_refused.peak_allocated, cap_no_grow);

    // End-to-end evaluate_cuda(&prompt200) now succeeds via feasible 64-token tiling within cap_no_grow.
    let mut l_grow = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&prompt200, 0, &mut w2, CudaOut::Logits(&mut l_grow))
        .unwrap();
    assert!(l_grow.iter().all(|x| x.is_finite()));
    let m_after = net.device.memory().unwrap();
    assert_eq!(m_after.allocated, cap_no_grow);
    assert_eq!(m_after.peak_allocated, cap_no_grow);

    // Healthy peer w1 still decodes bit-exact.
    let mut dec = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&[7], prompt18.len(), &mut w1, CudaOut::Logits(&mut dec))
        .unwrap();
    assert_eq!(
        dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    drop((w1, w2, net));

    // With cap sized for scratch(256), growth 64 -> 256 succeeds with peak <= cap (old dropped first).
    let cap_grow = base + kv_256 + table_256 + scratch_256;
    let net_g = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_grow),
            ..Default::default()
        })
        .unwrap();
    let mut wg = net_g.workspace(256).unwrap();
    net_g
        .evaluate_cuda(&prompt18, 0, &mut wg, CudaOut::State)
        .unwrap();
    let mut l_200 = vec![0.0f32; cfg.vocab];
    net_g
        .evaluate_cuda(&prompt200, 0, &mut wg, CudaOut::Logits(&mut l_200))
        .unwrap();
    let m_g = net_g.device.memory().unwrap();
    assert_eq!(m_g.allocated, cap_grow);
    assert_eq!(m_g.peak_allocated, cap_grow);
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_caps_bound_batch_aux_vram_budget_and_combined_limits() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;
    let prompt18: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();

    let bytes_per_block = kv_block_bytes(&cfg, KvPrecision::F16);
    let req_64 = 64usize.div_ceil(BLOCK_TOKENS);
    let kv_64 = req_64 * bytes_per_block;
    let table_64 = req_64 * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let batch_aux_bytes = batch_aux_required_bytes(8, 64, cfg.heads, cfg.vocab);

    // 1. BatchAux refused cleanly under tight resident_vram_bytes; healthy peers still run individually.
    let probe = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap_no_batch = base + 2 * kv_64 + 2 * table_64 + scratch_64 + 2 * bytes_per_block;
    let net_nb = probe
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            resident_vram_bytes: Some(cap_no_batch),
            ..Default::default()
        })
        .unwrap();
    let mut w1 = net_nb.workspace(64).unwrap();
    let mut w2 = net_nb.workspace(64).unwrap();
    net_nb
        .evaluate_cuda(&prompt18, 0, &mut w1, CudaOut::State)
        .unwrap();
    net_nb
        .evaluate_cuda(&prompt18, 0, &mut w2, CudaOut::State)
        .unwrap();
    let mut o1 = vec![0.0f32; cfg.vocab];
    let mut o2 = vec![0.0f32; cfg.vocab];
    {
        let mut works = [&mut *w1, &mut *w2];
        let mut outs = [o1.as_mut_slice(), o2.as_mut_slice()];
        assert!(
            net_nb
                .evaluate_cuda_batch(
                    &[7, 9],
                    &[prompt18.len(), prompt18.len()],
                    &mut works,
                    &mut outs,
                    &[DecodeMode::Logits, DecodeMode::Logits],
                )
                .is_err()
        );
    }
    let m_nb = net_nb.device.memory().unwrap();
    assert!(m_nb.allocated <= cap_no_batch && m_nb.peak_allocated <= cap_no_batch);
    net_nb
        .evaluate_cuda(&[7], prompt18.len(), &mut w1, CudaOut::Logits(&mut o1))
        .unwrap();
    drop((w1, w2, net_nb));

    // With BatchAux included in resident_vram_bytes, batch decode succeeds within cap.
    let cap_with_batch = base + 2 * kv_64 + 2 * table_64 + scratch_64 + batch_aux_bytes;
    let net_wb = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(2),
            resident_vram_bytes: Some(cap_with_batch),
            ..Default::default()
        })
        .unwrap();
    let mut wb1 = net_wb.workspace(64).unwrap();
    let mut wb2 = net_wb.workspace(64).unwrap();
    net_wb
        .evaluate_cuda(&prompt18, 0, &mut wb1, CudaOut::State)
        .unwrap();
    net_wb
        .evaluate_cuda(&prompt18, 0, &mut wb2, CudaOut::State)
        .unwrap();
    {
        let mut works = [&mut *wb1, &mut *wb2];
        let mut outs = [o1.as_mut_slice(), o2.as_mut_slice()];
        net_wb
            .evaluate_cuda_batch(
                &[7, 9],
                &[prompt18.len(), prompt18.len()],
                &mut works,
                &mut outs,
                &[DecodeMode::Logits, DecodeMode::Logits],
            )
            .unwrap();
    }
    let m_wb = net_wb.device.memory().unwrap();
    assert_eq!(m_wb.allocated, cap_with_batch);
    assert_eq!(m_wb.peak_allocated, cap_with_batch);
    drop((wb1, wb2, net_wb));

    // 2. vram_budget_bytes only (4 MiB > 2 MiB driver chunk): bounds pool + table + scratch + growth.
    let budget_only = 4 << 20;
    let net_bud = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            vram_budget_bytes: Some(budget_only),
            ..Default::default()
        })
        .unwrap();
    let base_bud = net_bud.device.memory().unwrap().allocated;
    let mut wd = net_bud.workspace(64).unwrap();
    net_bud
        .evaluate_cuda(&prompt18, 0, &mut wd, CudaOut::State)
        .unwrap();
    let md = net_bud.device.memory().unwrap();
    assert!(md.allocated - base_bud <= budget_only);
    assert!(md.peak_allocated - base_bud <= budget_only);
    // Refuses oversized scratch growth (1024 tokens -> ~3.6 MiB + 1 MiB KV > 4 MiB budget).
    let prompt1024: Vec<u32> = (0..1024).map(|i| (i * 7 + 1) % 32).collect();
    let mut wd_big = net_bud.workspace(1024).unwrap_or(wd);
    let _ = net_bud.evaluate_cuda(&prompt1024, 0, &mut wd_big, CudaOut::State);
    let md2 = net_bud.device.memory().unwrap();
    assert!(md2.allocated - base_bud <= budget_only);
    assert!(md2.peak_allocated - base_bud <= budget_only);
    drop((wd_big, net_bud));

    // 3. Both resident_vram_bytes and vram_budget_bytes together: tighter limit governs.
    let cap_both_res = base + kv_64 + 4 * bytes_per_block + table_64 + scratch_64;
    let net_both = build_network(cfg, Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            resident_vram_bytes: Some(cap_both_res),
            vram_budget_bytes: Some(32 << 20),
            ..Default::default()
        })
        .unwrap();
    let mut wboth = net_both.workspace(64).unwrap();
    assert_eq!(net_both.prefix_cache_stats().total_blocks, req_64 + 4);
    net_both
        .evaluate_cuda(&prompt18, 0, &mut wboth, CudaOut::State)
        .unwrap();
    let mb = net_both.device.memory().unwrap();
    assert_eq!(mb.allocated, cap_both_res);
    assert_eq!(mb.peak_allocated, cap_both_res);
}
