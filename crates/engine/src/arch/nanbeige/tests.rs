use super::{Config, Network, weights::LayerWeights};
use crate::{
    CpuKernel, LoadOptions,
    arch::looped::LoopSpec,
    cpu::Cpu,
    ops::{Heads, WeightType},
};

#[cfg(feature = "cuda")]
use {
    crate::runtime::execution::CudaOut,
    crate::{CudaCompute, DecodeMode, KvPrecision, cuda::Cuda},
};

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn synthetic_config(num_loops: usize, skip_loop_final_norm: bool) -> Config {
    Config {
        width: 64,
        hidden: 128,
        heads: Heads {
            query: 4,
            kv: 2,
            width: 32,
        },
        rotary_dim: 32,
        rope_base: 10_000.0,
        rope_interleaved: true,
        epsilon: 1e-5,
        context: 128,
        vocab: 32,
        loop_spec: LoopSpec::new(2, 0, 2, num_loops).unwrap(),
        skip_loop_final_norm,
    }
}

pub(super) fn build_network<D: crate::ops::DeviceBackend>(cfg: Config, device: D) -> Network<D> {
    let (embedding, output_norm, output, layers, rotations) = {
        let _guard = device.enter().unwrap();
        let qw = cfg.heads.query_width();
        let kvw = cfg.heads.kv_width();
        let mk_mat = |seed, cols, rows| {
            let vals = det_vec(seed, cols * rows, 0.08);
            device
                .matrix(WeightType::F32, cols, rows, f32_bytes(&vals))
                .unwrap()
        };
        let mk_vec = |seed, len| {
            let vals: Vec<f32> = det_vec(seed, len, 0.1)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            device.vector(vals).unwrap()
        };
        let embedding = mk_mat(1, cfg.width, cfg.vocab);
        let output_norm = mk_vec(2, cfg.width);
        let output = mk_mat(3, cfg.width, cfg.vocab);
        let mut layers = Vec::new();
        for i in 0..cfg.physical_layers() {
            let base = 100 + (i as u64) * 20;
            layers.push(LayerWeights {
                attn_norm: mk_vec(base + 1, cfg.width),
                q: mk_mat(base + 2, cfg.width, qw),
                k: mk_mat(base + 3, cfg.width, kvw),
                v: mk_mat(base + 4, cfg.width, kvw),
                o: mk_mat(base + 5, qw, cfg.width),
                ffn_norm: mk_vec(base + 6, cfg.width),
                gate: mk_mat(base + 7, cfg.width, cfg.hidden),
                up: mk_mat(base + 8, cfg.width, cfg.hidden),
                down: mk_mat(base + 9, cfg.hidden, cfg.width),
            });
        }
        let rotations = device.rotary_frequencies(cfg.rope_frequencies()).unwrap();
        (embedding, output_norm, output, layers, rotations)
    };
    Network {
        device,
        config: cfg,
        embedding,
        layers,
        output_norm,
        output,
        rotations,
        options: LoadOptions::default(),
        #[cfg(feature = "cuda")]
        shared_pool: std::sync::Mutex::new(None),
        #[cfg(feature = "cuda")]
        shared_scratch: std::sync::Mutex::new(super::workspace::ScratchState::default()),
        #[cfg(feature = "cuda")]
        batch_aux: std::sync::Mutex::new(None),
    }
}

#[test]
fn cpu_prefill_matches_incremental_decode() {
    let cfg = synthetic_config(2, false);
    let net = build_network(cfg.clone(), Cpu::serial(CpuKernel::Scalar));
    let tokens = [1u32, 5, 12, 3, 9, 21];

    let mut w_prefill = net.workspace(64).unwrap();
    let mut logits_prefill = vec![0.0; cfg.vocab];
    net.evaluate(&tokens, 0, &mut w_prefill, Some(&mut logits_prefill))
        .unwrap();

    let mut w_step = net.workspace(64).unwrap();
    let mut logits_step = vec![0.0; cfg.vocab];
    for (pos, &tok) in tokens.iter().enumerate() {
        let out = if pos + 1 == tokens.len() {
            Some(logits_step.as_mut_slice())
        } else {
            None
        };
        net.evaluate(&[tok], pos, &mut w_step, out).unwrap();
    }

    let max_diff = logits_prefill
        .iter()
        .zip(&logits_step)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "CPU prefill vs step diff={max_diff}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_strict_and_balanced_match_cpu_and_batch_and_prefix() {
    let cfg = synthetic_config(2, false);
    let cpu_net = build_network(cfg.clone(), Cpu::serial(CpuKernel::Scalar));
    let prompt: Vec<u32> = (0..20).map(|i| (i * 7 + 1) % 32).collect();
    let next_tok = 11u32;

    let mut cpu_work = cpu_net.workspace(64).unwrap();
    let mut cpu_prefill = vec![0.0; cfg.vocab];
    let mut cpu_decode = vec![0.0; cfg.vocab];
    cpu_net
        .evaluate(&prompt, 0, &mut cpu_work, Some(&mut cpu_prefill))
        .unwrap();
    cpu_net
        .evaluate(
            &[next_tok],
            prompt.len(),
            &mut cpu_work,
            Some(&mut cpu_decode),
        )
        .unwrap();

    for (compute, kv_prec, tol) in [
        (CudaCompute::F32, KvPrecision::F32, 5e-4f32),
        (CudaCompute::Balanced, KvPrecision::F16, 2e-3),
        (CudaCompute::Balanced, KvPrecision::Q8_0, 1e-2),
        (CudaCompute::Balanced, KvPrecision::Q4_0, 2e-1),
    ] {
        let net = build_network(cfg.clone(), Cuda::open(0, compute).unwrap()).with_load_options(
            LoadOptions {
                kv_precision: Some(kv_prec),
                ..Default::default()
            },
        );
        let mut w = net.workspace(64).unwrap();
        let mut got_prefill = vec![0.0; cfg.vocab];
        let mut got_decode = vec![0.0; cfg.vocab];
        net.evaluate_cuda(&prompt, 0, &mut w, CudaOut::Logits(&mut got_prefill))
            .unwrap();
        // Seal 16-token prefix and verify zero-copy Radix prefix reuse on a fresh workspace!
        net.save_prefix(&prompt[..16], &mut w).unwrap();
        net.evaluate_cuda(
            &[next_tok],
            prompt.len(),
            &mut w,
            CudaOut::Logits(&mut got_decode),
        )
        .unwrap();

        let d_pre = cpu_prefill
            .iter()
            .zip(&got_prefill)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let d_dec = cpu_decode
            .iter()
            .zip(&got_decode)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_pre < tol,
            "{compute:?}/{kv_prec:?} prefill diff={d_pre} >= {tol}"
        );
        assert!(
            d_dec < tol,
            "{compute:?}/{kv_prec:?} decode diff={d_dec} >= {tol}"
        );

        // Prefix reuse on a fresh workspace must reproduce prefill logits closely.
        let mut w_reuse = net.workspace(64).unwrap();
        let hit = net.restore_prefix(&prompt, &mut w_reuse).unwrap();
        assert_eq!(
            hit, 16,
            "{compute:?}/{kv_prec:?} expected 16-tok prefix hit"
        );
        let mut got_reuse = vec![0.0; cfg.vocab];
        net.evaluate_cuda(
            &prompt[16..],
            16,
            &mut w_reuse,
            CudaOut::Logits(&mut got_reuse),
        )
        .unwrap();
        let d_reuse = got_prefill
            .iter()
            .zip(&got_reuse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_reuse < 2e-3,
            "{compute:?}/{kv_prec:?} prefix reuse diff={d_reuse}"
        );

        // Continuous batching C=2 decode must match single-sequence decode!
        let mut w_a = net.workspace(64).unwrap();
        let mut w_b = net.workspace(64).unwrap();
        net.evaluate_cuda(&prompt, 0, &mut w_a, CudaOut::State)
            .unwrap();
        net.evaluate_cuda(&prompt, 0, &mut w_b, CudaOut::State)
            .unwrap();
        let mut out_a = vec![0.0; cfg.vocab];
        let mut out_b = vec![0.0; cfg.vocab];
        let mut works = [&mut *w_a, &mut *w_b];
        let mut outs = [out_a.as_mut_slice(), out_b.as_mut_slice()];
        net.evaluate_cuda_batch(
            &[next_tok, next_tok],
            &[prompt.len(), prompt.len()],
            &mut works,
            &mut outs,
            &[DecodeMode::Logits, DecodeMode::Logits],
        )
        .unwrap();
        let d_batch = got_decode
            .iter()
            .zip(&out_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_batch < 2e-3,
            "{compute:?}/{kv_prec:?} batch C=2 diff={d_batch}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and INFERENCE_TEST_DENSE_GGUF"]
fn real_nanbeige_gguf_logits_match_reference() {
    let file = std::env::var_os("INFERENCE_TEST_DENSE_GGUF")
        .expect("set INFERENCE_TEST_DENSE_GGUF to a verified Nanbeige GGUF");
    let q4_path = std::path::Path::new(&file);
    let bf16_path = q4_path.with_file_name("Nanbeige4.3-3B-BF16.gguf");
    if bf16_path.is_file() {
        let model = crate::Model::load_on(
            bf16_path,
            crate::Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::F32,
            },
        )
        .unwrap();
        let tok = model.tokenizer();
        let mut ids = vec![tok.bos_id().unwrap()];
        ids.extend(tok.encode("The capital of Italy is").unwrap());
        let mut sess = model.session(512).unwrap();
        let logits = sess.prefill(&ids).unwrap();
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max_l + logits.iter().map(|&x| (x - max_l).exp()).sum::<f32>().ln();
        let mut ranked: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &x)| (i as u32, x - lse))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!("BF16 STRICT TOP-5: {:?}", &ranked[..5]);
        // Exact llama.cpp b13075 BF16 reference:
        // [(16957, -0.163697), (152382, -2.905908), (42440, -3.911634), (49886, -4.384912), (42289, -4.59142)]
        assert_eq!(ranked[0].0, 16957);
        assert_eq!(ranked[1].0, 152382);
        assert_eq!(ranked[2].0, 42440);
        assert_eq!(ranked[3].0, 49886);
        assert_eq!(ranked[4].0, 42289);
        assert!(
            (ranked[0].1 - (-0.163_697)).abs() < 0.015,
            "BF16 top-1 logprob diff: {}",
            ranked[0].1
        );
    }
    let model = crate::Model::load_on(
        q4_path,
        crate::Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::Balanced,
        },
    )
    .unwrap();
    let tok = model.tokenizer();
    let mut ids = vec![tok.bos_id().unwrap()];
    ids.extend(tok.encode("The capital of Italy is").unwrap());
    let mut sess = model.session(512).unwrap();
    let logits = sess.prefill(&ids).unwrap();
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = max_l + logits.iter().map(|&x| (x - max_l).exp()).sum::<f32>().ln();
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u32, x - lse))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    eprintln!("Q4_K_M BALANCED TOP-5: {:?}", &ranked[..5]);
    assert_eq!(ranked[0].0, 16957);
    assert_eq!(ranked[1].0, 152382);
    // Also verify greedy continuation produces coherent Rome completion
    let mut generated = vec![ranked[0].0];
    let mut cur = ranked[0].0;
    for _ in 0..11 {
        let l = sess.step(cur).unwrap();
        let next = l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        generated.push(next);
        cur = next;
    }
    let text = tok.decode(&generated).unwrap();
    eprintln!("Q4_K_M BALANCED GREEDY: {text:?}");
    assert!(
        text.starts_with(" Rome"),
        "expected Rome completion, got {text:?}"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_nanbeige_live_reserve_guard_rejects_shortfall_and_drops_tentative_pool() {
    use crate::ops::Ops;
    let cfg = synthetic_config(2, false);
    let net = build_network(cfg, Cuda::open(0, CudaCompute::F32).unwrap());
    let m0 = net.device.memory().unwrap();
    crate::cuda::kv::set_extra_reserve_for_test(m0.free);
    let err = net.workspace(64);
    crate::cuda::kv::set_extra_reserve_for_test(0);
    assert!(
        err.is_err(),
        "simulated shortfall must reject Nanbeige pool"
    );
    assert!(
        net.shared_pool.lock().unwrap().is_none(),
        "failed Nanbeige pool must not be published"
    );
    {
        let _g = net.device.enter().unwrap();
        net.device.synchronize().unwrap();
    }
    let m1 = net.device.memory().unwrap();
    assert_eq!(m1.allocated, m0.allocated);
    assert_eq!(m1.free, m0.free);
    let mut work = net.workspace(64).unwrap();
    assert!(net.shared_pool.lock().unwrap().is_some());
    assert!(
        net.workspace(1024).is_err(),
        "resize while Nanbeige session is active must fail"
    );
    let mut out = vec![0.0f32; net.config.vocab];
    net.evaluate_cuda(&[1, 2, 3], 0, &mut work, CudaOut::Logits(&mut out))
        .unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_nanbeige_explicit_caps_rollback_retry_and_peer_isolation() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 2048;

    // Explicit vram_budget_bytes < 1,024 MiB must admit a valid small pool
    // (previously double-subtracted driver reserve to 0 MiB) while still
    // rejecting over-budget requests and preserving healthy peers.
    let net_bud = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            vram_budget_bytes: Some(32 << 20),
            ..Default::default()
        })
        .unwrap();
    let prompt: Vec<u32> = (0..18).map(|i| (i * 5 + 1) % 32).collect();
    let mut w_ok = net_bud.workspace(64).unwrap();
    let mut pre = vec![0.0f32; cfg.vocab];
    net_bud
        .evaluate_cuda(&prompt, 0, &mut w_ok, CudaOut::Logits(&mut pre))
        .unwrap();

    // Baseline next step on healthy peer before triggering failed resize
    let mut w_ref = net_bud.workspace(64).unwrap();
    let mut ref_pre = vec![0.0f32; cfg.vocab];
    let mut ref_dec = vec![0.0f32; cfg.vocab];
    net_bud
        .evaluate_cuda(&prompt, 0, &mut w_ref, CudaOut::Logits(&mut ref_pre))
        .unwrap();
    net_bud
        .evaluate_cuda(
            &[7],
            prompt.len(),
            &mut w_ref,
            CudaOut::Logits(&mut ref_dec),
        )
        .unwrap();
    drop(w_ref);

    // Simulated live reserve shortfall on pool growth rejects cleanly with 0 B repeated leak
    let grow_ctx = (net_bud.prefix_cache_stats().total_blocks + 32) * 16;
    assert!(grow_ctx <= cfg.context);
    let m = net_bud.device.memory().unwrap();
    crate::cuda::kv::set_extra_reserve_for_test(m.free);
    assert!(net_bud.workspace(grow_ctx).is_err());
    let alloc_after1 = net_bud.device.memory().unwrap().allocated;
    assert!(net_bud.workspace(grow_ctx).is_err());
    let alloc_after2 = net_bud.device.memory().unwrap().allocated;
    crate::cuda::kv::set_extra_reserve_for_test(0);
    assert_eq!(alloc_after2, alloc_after1, "repeated failed growth leaked");

    // Existing healthy session from the original pool remains bit-exact
    let mut dec = vec![0.0f32; cfg.vocab];
    net_bud
        .evaluate_cuda(&[7], prompt.len(), &mut w_ok, CudaOut::Logits(&mut dec))
        .unwrap();
    assert_eq!(
        dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    drop(w_ok);
    // Retry growth after clearing shortfall succeeds cleanly
    let w_retry = net_bud.workspace(grow_ctx).unwrap();
    drop(w_retry);
    drop(net_bud);

    // resident_vram_bytes already-consumed boundary rejects cleanly without touching live GPU floor
    let base_net = build_network(cfg, Cuda::open(0, CudaCompute::Balanced).unwrap());
    let already_alloc = base_net.device.memory().unwrap().allocated;
    let net_tight = base_net
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            resident_vram_bytes: Some(already_alloc),
            ..Default::default()
        })
        .unwrap();
    assert!(net_tight.workspace(64).is_err());
    assert_eq!(net_tight.device.memory().unwrap().allocated, already_alloc);
}
