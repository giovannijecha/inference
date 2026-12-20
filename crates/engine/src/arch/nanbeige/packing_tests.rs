//! Permanent CUDA quantized packing, driver-failure rollback, and concurrent
//! admission regression tests for shared `AllocationAccounting` and `nanbeige`.

use super::workspace::{CudaScratch, INITIAL_SCRATCH_CAP};
use crate::{
    CudaCompute, KvPrecision, LoadOptions,
    arch::looped::LoopSpec,
    cuda::{Cuda, device::buffer::fail_alloc_after_for_test},
    ops::{Heads, Ops, WeightType},
    runtime::{execution::CudaOut, kv::BLOCK_TOKENS},
};

fn kv_block_bytes(cfg: &super::Config, precision: KvPrecision) -> usize {
    cfg.logical_layers() * BLOCK_TOKENS * precision.bytes_per_token(cfg.heads.kv_width())
}

fn encode_q8_0_matrix(seed: u64, cols: usize, rows: usize) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let blocks_per_row = cols / 32;
    let mut out = Vec::with_capacity(rows * blocks_per_row * 34);
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let scale_f16: [u8; 2] = 0x2400u16.to_le_bytes();
    for _ in 0..(rows * blocks_per_row) {
        out.extend_from_slice(&scale_f16);
        for _ in 0..32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let q = ((s % 7) as i8) - 3;
            out.push(q as u8);
        }
    }
    out
}

fn build_q8_network(cfg: super::Config, device: Cuda) -> super::Network<Cuda> {
    let (embedding, output_norm, output, layers, rotations) = {
        let _guard = device.enter().unwrap();
        let qw = cfg.heads.query_width();
        let kvw = cfg.heads.kv_width();
        let mk_q8 = |seed, cols, rows| {
            device
                .matrix(
                    WeightType::Q8_0,
                    cols,
                    rows,
                    encode_q8_0_matrix(seed, cols, rows),
                )
                .unwrap()
        };
        let mk_vec = |len| device.vector(vec![1.0f32; len]).unwrap();
        let embedding = mk_q8(1, cfg.width, cfg.vocab);
        let output_norm = mk_vec(cfg.width);
        let output = mk_q8(3, cfg.width, cfg.vocab);
        let mut layers = Vec::new();
        for i in 0..cfg.physical_layers() {
            let base = 100 + (i as u64) * 20;
            layers.push(super::weights::LayerWeights {
                attn_norm: mk_vec(cfg.width),
                q: mk_q8(base + 2, cfg.width, qw),
                k: mk_q8(base + 3, cfg.width, kvw),
                v: mk_q8(base + 4, cfg.width, kvw),
                o: mk_q8(base + 5, qw, cfg.width),
                ffn_norm: mk_vec(cfg.width),
                gate: mk_q8(base + 7, cfg.width, cfg.hidden),
                up: mk_q8(base + 8, cfg.width, cfg.hidden),
                down: mk_q8(base + 9, cfg.hidden, cfg.width),
            });
        }
        let rotations = device.rotary_frequencies(cfg.rope_frequencies()).unwrap();
        (embedding, output_norm, output, layers, rotations)
    };
    super::Network {
        device,
        config: cfg,
        embedding,
        layers,
        output_norm,
        output,
        rotations,
        options: LoadOptions::default(),
        shared_pool: std::sync::Mutex::new(None),
        shared_scratch: std::sync::Mutex::new(super::workspace::ScratchState::default()),
        batch_aux: std::sync::Mutex::new(None),
    }
}

fn q8_packing_config() -> super::Config {
    super::Config {
        width: 256,
        hidden: 4096,
        heads: Heads {
            query: 4,
            kv: 2,
            width: 64,
        },
        rotary_dim: 64,
        rope_base: 10_000.0,
        rope_interleaved: true,
        epsilon: 1e-5,
        context: 512,
        vocab: 64,
        loop_spec: LoopSpec::new(1, 0, 1, 1).unwrap(),
        skip_loop_final_norm: false,
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_balanced_q8_packing_enforces_caps_coexistence_and_partial_failure() {
    let cfg = q8_packing_config();
    let kv_256 = 256usize.div_ceil(BLOCK_TOKENS) * kv_block_bytes(&cfg, KvPrecision::F16);
    let table_256 = 256usize.div_ceil(BLOCK_TOKENS) * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    let scratch_256 = CudaScratch::required_bytes(&cfg, 256);
    // 136 * 4096 = 557,056 -> digits + scales + sums = 696,320 B
    let pack_129 = 557_056 + 2 * (557_056 / 32) * 4;
    // 256 * 4096 = 1,048,576 -> digits + scales + sums = 1,310,720 B
    let pack_256 = 1_048_576 + 2 * (1_048_576 / 32) * 4;
    let p128: Vec<u32> = (0..128).map(|i| (i * 3 + 1) % 64).collect();
    let p129: Vec<u32> = (0..129).map(|i| (i * 5 + 1) % 64).collect();
    let p256: Vec<u32> = (0..256).map(|i| (i * 7 + 1) % 64).collect();

    // 1. Tight resident_vram_bytes (no room for lazy packing): 128 passes, 129 refused, peer intact.
    let probe = build_q8_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base = probe.device.memory().unwrap().allocated;
    let cap_tight = base + kv_256 + table_256 + scratch_256;
    let net = probe
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_tight),
            ..Default::default()
        })
        .unwrap();
    let mut w = net.workspace(256).unwrap();
    let mut ref_128 = vec![0.0f32; cfg.vocab];
    net.evaluate_cuda(&p128, 0, &mut w, CudaOut::Logits(&mut ref_128))
        .unwrap();
    let mut out = vec![0.0f32; cfg.vocab];
    // Direct 129-token MMQ projection refuses lazy packing atomically without breaching cap_tight.
    {
        let _g = net.device.enter().unwrap();
        assert!(
            net.with_scratch(129, |s| {
                net.device
                    .project(&net.layers[0].down, &s.gate, &mut s.branch, 129)
            })
            .is_err()
        );
    }
    let m = net.device.memory().unwrap();
    assert!(m.peak_allocated <= cap_tight);
    assert!(net.device.peak_charged_bytes() <= cap_tight);
    assert_eq!(net.device.reserved_bytes(), scratch_64);
    // Healthy peer re-run stays bit-exact and re-materializes scratch cleanly.
    net.evaluate_cuda(&p128, 0, &mut w, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_128.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    // End-to-end p129 succeeds via feasible 128-token tiling reusing decode_packing within cap_tight.
    net.evaluate_cuda(&p129, 0, &mut w, CudaOut::Logits(&mut out))
        .unwrap();
    assert!(out.iter().all(|x| x.is_finite()));
    assert!(net.device.peak_charged_bytes() <= cap_tight);
    drop((w, net));

    // 2. Tight vram_budget_bytes: direct 129-token packing refused with zero overshoot; tiled p129 fits.
    let bud_tight = kv_256 + table_256 + scratch_256;
    let probe_b = build_q8_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base_b = probe_b.device.memory().unwrap().allocated;
    let net_b = probe_b
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            vram_budget_bytes: Some(bud_tight),
            ..Default::default()
        })
        .unwrap();
    let mut wb = net_b.workspace(256).unwrap();
    {
        let _g = net_b.device.enter().unwrap();
        assert!(
            net_b
                .with_scratch(129, |s| {
                    net_b
                        .device
                        .project(&net_b.layers[0].down, &s.gate, &mut s.branch, 129)
                })
                .is_err()
        );
    }
    assert!(net_b.device.memory().unwrap().peak_allocated - base_b <= bud_tight);
    assert!(net_b.device.peak_charged_bytes() - base_b <= bud_tight);
    net_b
        .evaluate_cuda(&p129, 0, &mut wb, CudaOut::Logits(&mut out))
        .unwrap();
    assert!(net_b.device.peak_charged_bytes() - base_b <= bud_tight);
    drop((wb, net_b));

    // 3. Coexisting replacement & partial multi-buffer driver failure:
    //    Cap fits pack_256 alone (1,310,720 B) and pack_129 (696,320 B), NOT pack_129 + pack_256.
    //    Growing 129 -> 256 must refuse without dropping old pack_129; injected component #2 driver
    //    failure must leak 0 B and keep pack_129 valid and reusable.
    let probe_c = build_q8_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base_c = probe_c.device.memory().unwrap().allocated;
    let cap_final_only = base_c + kv_256 + table_256 + scratch_256 + pack_256;
    let net_c = probe_c
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_final_only),
            ..Default::default()
        })
        .unwrap();
    let mut wc = net_c.workspace(256).unwrap();
    let mut ref_129 = vec![0.0f32; cfg.vocab];
    net_c
        .evaluate_cuda(&p129, 0, &mut wc, CudaOut::Logits(&mut ref_129))
        .unwrap();
    let alloc_with_129 = net_c.device.memory().unwrap().allocated;
    assert_eq!(
        alloc_with_129,
        base_c + kv_256 + table_256 + scratch_256 + pack_129
    );
    // Direct replacement 129 -> 256 requires coexistence (pack_129 + pack_256 > cap_final_only): rejected cleanly.
    {
        let _g = net_c.device.enter().unwrap();
        assert!(
            net_c
                .with_scratch(256, |s| {
                    net_c
                        .device
                        .project(&net_c.layers[0].down, &s.gate, &mut s.branch, 256)
                })
                .is_err()
        );
    }
    assert_eq!(
        net_c.device.memory().unwrap().allocated,
        alloc_with_129 - scratch_256
    );
    assert!(net_c.device.peak_charged_bytes() <= cap_final_only);
    assert_eq!(net_c.device.reserved_bytes(), scratch_64);
    // Old pack_129 remains live and produces bit-exact logits on reuse with 0 B allocated.
    net_c
        .evaluate_cuda(&p129, 0, &mut wc, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(net_c.device.memory().unwrap().allocated, alloc_with_129);
    assert_eq!(
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_129.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    // End-to-end p256 succeeds via feasible 136-token tiling reusing pack_129 with 0 B extra.
    net_c
        .evaluate_cuda(&p256, 0, &mut wc, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(net_c.device.memory().unwrap().allocated, alloc_with_129);
    assert!(net_c.device.peak_charged_bytes() <= cap_final_only);
    drop((wc, net_c));

    // Partial driver failure on component #2 (scales) when growing 129 -> 256 under generous cap.
    let probe_f = build_q8_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap());
    let base_f = probe_f.device.memory().unwrap().allocated;
    let cap_coexist = base_f + kv_256 + table_256 + scratch_256 + pack_129 + pack_256;
    let net_f = probe_f
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_coexist),
            ..Default::default()
        })
        .unwrap();
    let mut wf = net_f.workspace(256).unwrap();
    net_f
        .evaluate_cuda(&p129, 0, &mut wf, CudaOut::Logits(&mut out))
        .unwrap();
    let alloc_before_fail = net_f.device.memory().unwrap().allocated;
    // Inject driver failure on 2nd allocation (scales) of pack_256 -> component #1 freed, 0 B leak.
    fail_alloc_after_for_test(Some(1));
    let err = net_f
        .evaluate_cuda(&p256, 0, &mut wf, CudaOut::Logits(&mut out))
        .unwrap_err();
    fail_alloc_after_for_test(None);
    assert!(
        err.to_string().contains("injected CUDA driver"),
        "got: {err}"
    );
    assert_eq!(
        net_f.device.memory().unwrap().allocated,
        alloc_before_fail - scratch_256
    );
    assert_eq!(net_f.device.reserved_bytes(), scratch_64);
    // Retry succeeds cleanly and stays within coexisting cap.
    net_f
        .evaluate_cuda(&p256, 0, &mut wf, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(
        net_f.device.memory().unwrap().allocated,
        base_f + kv_256 + table_256 + scratch_256 + pack_256
    );
    assert!(net_f.device.peak_charged_bytes() <= cap_coexist);
}

#[test]
#[ignore = "requires a CUDA device"]
fn nanbeige_row_packing_and_strict_q8_packing_enforce_caps() {
    let cfg = q8_packing_config();
    let kv_64 = 64usize.div_ceil(BLOCK_TOKENS) * kv_block_bytes(&cfg, KvPrecision::F32);
    let table_64 = 64usize.div_ceil(BLOCK_TOKENS) * 4;
    let scratch_64 = CudaScratch::required_bytes(&cfg, INITIAL_SCRATCH_CAP);
    // Strict count=8, cols=4096 -> capacity=32,768 -> 303,104 B
    let pack_strict_8 = 32_768 * 5 + 1_024 * 4 + 32_768 * 4 + 1_024 * 4;
    let p7: Vec<u32> = (0..7).map(|i| (i * 3 + 1) % 64).collect();
    let p8: Vec<u32> = (0..8).map(|i| (i * 5 + 1) % 64).collect();
    let mut out = vec![0.0f32; cfg.vocab];

    // 1. Strict Q8_0 resident_vram_bytes: 7 passes, 8 refused, peer intact.
    let probe_s = build_q8_network(cfg.clone(), Cuda::open(0, CudaCompute::F32).unwrap());
    let base_s = probe_s.device.memory().unwrap().allocated;
    let cap_s = base_s + kv_64 + table_64 + scratch_64;
    let net_s = probe_s
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F32),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_s),
            ..Default::default()
        })
        .unwrap();
    let mut ws = net_s.workspace(64).unwrap();
    let mut ref_7 = vec![0.0f32; cfg.vocab];
    net_s
        .evaluate_cuda(&p7, 0, &mut ws, CudaOut::Logits(&mut ref_7))
        .unwrap();
    // Direct strict 8-token Q8_0 projection refuses packing atomically without breaching cap_s.
    {
        let _g = net_s.device.enter().unwrap();
        assert!(
            net_s
                .with_scratch(8, |s| {
                    net_s
                        .device
                        .project(&net_s.layers[0].down, &s.gate, &mut s.branch, 8)
                })
                .is_err()
        );
    }
    assert!(net_s.device.memory().unwrap().peak_allocated <= cap_s);
    assert!(net_s.device.peak_charged_bytes() <= cap_s);
    net_s
        .evaluate_cuda(&p7, 0, &mut ws, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_7.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    // End-to-end p8 succeeds via feasible 7-token tiling (BatchQ8, 0 packing bytes) within cap_s.
    net_s
        .evaluate_cuda(&p8, 0, &mut ws, CudaOut::Logits(&mut out))
        .unwrap();
    assert!(net_s.device.peak_charged_bytes() <= cap_s);
    drop((ws, net_s));

    // 2. Strict Q8_0 vram_budget_bytes + partial failure on 3rd component (residuals) + retry.
    let probe_sb = build_q8_network(cfg.clone(), Cuda::open(0, CudaCompute::F32).unwrap());
    let base_sb = probe_sb.device.memory().unwrap().allocated;
    let bud_tight = kv_64 + table_64 + scratch_64;
    let net_sb = probe_sb
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F32),
            max_batch: Some(1),
            vram_budget_bytes: Some(bud_tight),
            ..Default::default()
        })
        .unwrap();
    let mut wsb = net_sb.workspace(64).unwrap();
    {
        let _g = net_sb.device.enter().unwrap();
        assert!(
            net_sb
                .with_scratch(8, |s| {
                    net_sb
                        .device
                        .project(&net_sb.layers[0].down, &s.gate, &mut s.branch, 8)
                })
                .is_err()
        );
    }
    assert!(net_sb.device.memory().unwrap().peak_allocated - base_sb <= bud_tight);
    assert!(net_sb.device.peak_charged_bytes() - base_sb <= bud_tight);
    net_sb
        .evaluate_cuda(&p8, 0, &mut wsb, CudaOut::Logits(&mut out))
        .unwrap();
    assert!(net_sb.device.peak_charged_bytes() - base_sb <= bud_tight);
    drop((wsb, net_sb));

    // Coexisting strict replacement: first q/k/v (width=256, count=8) allocates 18,944 B,
    // then down (hidden=4096, count=8) replaces it with 303,104 B while old 18,944 B stays live.
    let pack_strict_w8 = 2_048 * 5 + 64 * 4 + 2_048 * 4 + 64 * 4;
    let probe_sf = build_q8_network(cfg.clone(), Cuda::open(0, CudaCompute::F32).unwrap());
    let base_sf = probe_sf.device.memory().unwrap().allocated;
    let cap_sf = base_sf + kv_64 + table_64 + scratch_64 + pack_strict_w8 + pack_strict_8;
    let net_sf = probe_sf
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F32),
            max_batch: Some(1),
            resident_vram_bytes: Some(cap_sf),
            ..Default::default()
        })
        .unwrap();
    let mut wsf = net_sf.workspace(64).unwrap();
    net_sf
        .evaluate_cuda(&p7, 0, &mut wsf, CudaOut::Logits(&mut out))
        .unwrap();
    let before_sf = net_sf.device.memory().unwrap().allocated;
    // Fail 3rd buffer of q/k/v packing (4 buffers) -> 0 B packing leak, scratch promise restored.
    fail_alloc_after_for_test(Some(2));
    let err_sf = net_sf
        .evaluate_cuda(&p8, 0, &mut wsf, CudaOut::Logits(&mut out))
        .unwrap_err();
    fail_alloc_after_for_test(None);
    assert!(
        err_sf.to_string().contains("injected CUDA driver"),
        "got: {err_sf}"
    );
    assert_eq!(
        net_sf.device.memory().unwrap().allocated,
        before_sf - scratch_64
    );
    assert_eq!(net_sf.device.reserved_bytes(), scratch_64);
    net_sf
        .evaluate_cuda(&p8, 0, &mut wsf, CudaOut::Logits(&mut out))
        .unwrap();
    assert_eq!(
        net_sf.device.memory().unwrap().allocated,
        base_sf + kv_64 + table_64 + scratch_64 + pack_strict_8
    );
    assert!(net_sf.device.peak_charged_bytes() <= cap_sf);
    drop((wsf, net_sf));

    // 3. Direct `with_q8_1_row_packing` boundary (rows_in=129, cols=4096 -> 528,384 > 524,288 -> 660,480 B).
    let dev = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = dev.enter().unwrap();
    let input = dev.allocate(129 * 4096, false).unwrap();
    let base_r = dev.memory().unwrap().allocated;
    let row_pack_bytes = (129 * 4096) + 2 * ((129 * 4096) / 32) * 4;
    dev.configure_allocation_limits(Some(base_r + row_pack_bytes - 1), None)
        .unwrap();
    assert!(
        dev.with_q8_1_row_packing(&input, 4096, 129, |_| Ok(()))
            .is_err()
    );
    assert_eq!(dev.memory().unwrap().allocated, base_r);
    assert_eq!(dev.reserved_bytes(), 0);
    assert!(dev.peak_charged_bytes() < base_r + row_pack_bytes);
    // Exact fit succeeds and reuses cleanly.
    drop(_g);
    drop((input, dev));

    let dev2 = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g2 = dev2.enter().unwrap();
    let input2 = dev2.allocate(129 * 4096, false).unwrap();
    let base_r2 = dev2.memory().unwrap().allocated;
    dev2.configure_allocation_limits(Some(base_r2 + row_pack_bytes), None)
        .unwrap();
    dev2.with_q8_1_row_packing(&input2, 4096, 129, |_| Ok(()))
        .unwrap();
    assert_eq!(dev2.memory().unwrap().allocated, base_r2 + row_pack_bytes);
    assert_eq!(dev2.peak_charged_bytes(), base_r2 + row_pack_bytes);
}
