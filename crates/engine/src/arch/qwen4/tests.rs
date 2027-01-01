//! Unit, synthetic CPU-vs-CUDA end-to-end parity, and real-checkpoint sanity
//! tests for the Qwen4 (`qwen4exp`) architecture adapter.

#[path = "test_fixtures.rs"]
pub(super) mod fixtures;
#[path = "ple_fixture_tests.rs"]
mod ple_fixture_tests;

use super::ple::PleTokenHistory;

#[test]
fn ple_token_history_shifts_and_resets_across_eos_and_snapshots() {
    let eos = 248_044_u32;
    let mut hist = PleTokenHistory::new(eos);
    let first = hist.advance_ngrams(&[10, 20, 30]);
    assert_eq!(first, vec![[10, eos, eos], [20, 10, eos], [30, 20, 10]]);

    let snap = hist.snapshot();
    let after_eos = hist.advance_ngrams(&[eos, 40, 50]);
    assert_eq!(
        after_eos,
        vec![[eos, 30, 20], [40, eos, eos], [50, 40, eos]]
    );

    hist.restore(snap);
    let replayed = hist.advance_ngrams(&[eos, 40, 50]);
    assert_eq!(replayed, after_eos);
}

#[test]
fn cpu_prefill_matches_incremental_decode() {
    let cfg = fixtures::tiny_config();
    let net = fixtures::build_cpu_network(cfg.clone());
    let prompt = [1_u32, 4, 7, 2, 11, 5, 9];

    let mut w_pf = net.workspace(32).unwrap();
    let mut logits_pf = vec![0.0_f32; cfg.vocab];
    net.evaluate(&prompt, 0, &mut w_pf, Some(&mut logits_pf), false)
        .unwrap();

    let mut w_step = net.workspace(32).unwrap();
    let mut logits_step = vec![0.0_f32; cfg.vocab];
    for (pos, &tok) in prompt.iter().enumerate() {
        let out = if pos + 1 == prompt.len() {
            Some(logits_step.as_mut_slice())
        } else {
            None
        };
        net.evaluate(&[tok], pos, &mut w_step, out, false).unwrap();
    }

    let max_diff = logits_pf
        .iter()
        .zip(&logits_step)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-5,
        "CPU Qwen4 prefill vs step decode max_diff={max_diff:.3e}"
    );
}

#[test]
fn cpu_mtp2_matches_k0_exact_greedy_with_rollback() {
    use super::{
        mtp::MtpWeights,
        weights::{
            ExpertStore, FullAttnWeights, HcWeights, Layer, MixerWeights, SharedExpertWeights,
        },
    };
    use crate::{
        SamplingOptions, Tokenizer,
        execution::sampling::Sampler,
        ops::{Ops, WeightType},
    };

    let mut cfg = fixtures::tiny_config();
    cfg.vocab = 257;
    cfg.nextn_layers = 1;
    let mut net = fixtures::build_cpu_network(cfg.clone());
    let d = &net.device;
    let w = cfg.width;
    let sw = cfg.stream_width();
    let lr = cfg.hc_low_rank;
    let inj = lr + cfg.hc_count;
    let mat_f32 = |seed: u64, cols: usize, rows: usize, sc: f32| {
        let mut bytes = Vec::with_capacity(cols * rows * 4);
        for v in fixtures::det_f32(seed, cols * rows, sc) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        d.matrix(WeightType::F32, cols, rows, bytes).unwrap()
    };
    let vec_norm = |seed: u64, len: usize| {
        d.vector(
            fixtures::det_f32(seed, len, 0.1)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect(),
        )
        .unwrap()
    };
    let mtp_layer = Layer {
        hc_attn: HcWeights {
            norm: vec_norm(7001, sw),
            down_inject: mat_f32(7002, sw, inj, 0.12),
            up: mat_f32(7003, lr, sw, 0.12),
        },
        mixer: MixerWeights::FullSparseGqa(FullAttnWeights {
            q: mat_f32(7004, w, 2 * cfg.heads.query_width(), 0.15),
            k: mat_f32(7005, w, cfg.heads.kv_width(), 0.15),
            v: mat_f32(7006, w, cfg.heads.kv_width(), 0.15),
            q_norm: vec_norm(7007, cfg.heads.width),
            k_norm: vec_norm(7008, cfg.heads.width),
            output: mat_f32(7009, cfg.heads.query_width(), w, 0.15),
            idx_q_proj: mat_f32(
                7010,
                w,
                cfg.indexer.num_q_heads * cfg.indexer.head_dim,
                0.15,
            ),
            idx_k_proj: mat_f32(7011, w, cfg.indexer.head_dim, 0.15),
            idx_q_norm: vec_norm(7012, cfg.indexer.head_dim),
            idx_k_norm: vec_norm(7013, cfg.indexer.head_dim),
        }),
        ple: None,
        hc_ffn: HcWeights {
            norm: vec_norm(7014, sw),
            down_inject: mat_f32(7015, sw, inj, 0.12),
            up: mat_f32(7016, lr, sw, 0.12),
        },
        router: mat_f32(7017, w, cfg.expert_count, 0.2),
        shared: SharedExpertWeights {
            gate_inp: mat_f32(7018, w, 1, 0.2),
            gate: mat_f32(7019, w, cfg.shared_ffn, 0.15),
            up: mat_f32(7020, w, cfg.shared_ffn, 0.15),
            down: mat_f32(7021, cfg.shared_ffn, w, 0.15),
        },
    };
    net.mtp = Some(MtpWeights {
        enorm: vec_norm(7030, w),
        hnorm: vec_norm(7031, sw),
        eh_proj: mat_f32(7032, 2 * w, w, 0.12),
        hc_head_norm: vec_norm(7033, sw),
        hc_head_down: mat_f32(7034, sw, lr, 0.12),
        hc_head_up: mat_f32(7035, lr, sw, 0.12),
        layer: mtp_layer,
        expert_layer_idx: 0,
    });
    assert!(matches!(net.experts, ExpertStore::Cpu(_)));

    let mut pieces = Vec::with_capacity(257);
    let mut types = Vec::with_capacity(257);
    let mut special = 0x100_u32;
    for byte in 0_u16..=255 {
        let b = byte as u8;
        let printable = matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let ch = char::from_u32(if printable { u32::from(b) } else { special }).unwrap();
        if !printable {
            special += 1;
        }
        pieces.push(ch.to_string());
        types.push(1);
    }
    pieces.push("<|im_end|>".to_string());
    types.push(3);
    let tokenizer = Tokenizer::new(pieces, types, Vec::new(), 256).unwrap();
    let prompt = [1_u32, 4, 7, 2, 5];

    let run = |net: &mut super::weights::Network<crate::cpu::Cpu>, depth: usize| -> Vec<u32> {
        net.set_mtp_draft_depth(depth);
        let mut ws = net.workspace(32).unwrap();
        let mut host = vec![0.0_f32; cfg.vocab];
        let mut sampler = Sampler::new(SamplingOptions::default(), cfg.vocab).unwrap();
        let mut spec = crate::execution::speculative::adaptive::AdaptiveSpeculator::new(
            crate::SpeculationMode::Mtp,
        );
        let mut out = Vec::new();
        let mut pos = 0;
        let mut tok = net
            .select_with_mtp(
                &prompt,
                pos,
                &mut ws,
                &mut host,
                &mut sampler,
                &tokenizer,
                &mut spec,
            )
            .unwrap();
        pos += prompt.len();
        for _ in 0..10 {
            out.push(tok);
            tok = net
                .select_with_mtp(
                    &[tok],
                    pos,
                    &mut ws,
                    &mut host,
                    &mut sampler,
                    &tokenizer,
                    &mut spec,
                )
                .unwrap();
            pos += 1;
        }
        if depth == 2 {
            let (proposed, _) = ws.draft_counts().expect("mtp counts");
            assert!(proposed > 0);
        }
        out
    };

    let base = run(&mut net, 0);
    let mtp1 = run(&mut net, 1);
    let mtp2 = run(&mut net, 2);
    assert_eq!(base, mtp1, "CPU Qwen4 MTP K=1 diverged from K=0");
    assert_eq!(base, mtp2, "CPU Qwen4 MTP K=2 diverged from K=0");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_strict_and_balanced_match_cpu_scalar_end_to_end() {
    let cfg = fixtures::tiny_config();
    let cpu_net = fixtures::build_cpu_network(cfg.clone());
    let prompt = [1_u32, 4, 7, 2, 11, 5, 9];
    let next_tok = 3_u32;

    let mut w_cpu = cpu_net.workspace(32).unwrap();
    let mut cpu_pf = vec![0.0_f32; cfg.vocab];
    let mut cpu_dec = vec![0.0_f32; cfg.vocab];
    cpu_net
        .evaluate(&prompt, 0, &mut w_cpu, Some(&mut cpu_pf), false)
        .unwrap();
    cpu_net
        .evaluate(
            &[next_tok],
            prompt.len(),
            &mut w_cpu,
            Some(&mut cpu_dec),
            false,
        )
        .unwrap();

    for (compute, tol) in [
        (crate::CudaCompute::F32, 1e-4_f32),
        (crate::CudaCompute::Balanced, 5e-2_f32),
    ] {
        let cuda_net = fixtures::build_cuda_network(cfg.clone(), compute);
        let mut w_gpu = cuda_net.workspace(32).unwrap();
        let mut gpu_pf = vec![0.0_f32; cfg.vocab];
        let mut gpu_dec = vec![0.0_f32; cfg.vocab];
        cuda_net
            .evaluate(&prompt, 0, &mut w_gpu, Some(&mut gpu_pf), false)
            .unwrap();
        cuda_net
            .evaluate(
                &[next_tok],
                prompt.len(),
                &mut w_gpu,
                Some(&mut gpu_dec),
                false,
            )
            .unwrap();

        let pf_diff = cpu_pf
            .iter()
            .zip(&gpu_pf)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let dec_diff = cpu_dec
            .iter()
            .zip(&gpu_dec)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            pf_diff <= tol && dec_diff <= tol,
            "Qwen4 CUDA {compute:?} mismatch: pf_diff={pf_diff:.3e} dec_diff={dec_diff:.3e} (tol={tol:.1e})"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and the local Qwen4-35B-A3B-UD-IQ3_XXS checkpoint"]
fn pinned_qwen4_cuda_loads_and_generates_coherently() {
    use crate::{CudaCompute, Device, Model};
    let path = std::env::var("INFERENCE_TEST_QWEN4_GGUF").expect("pinned sparse MoE split GGUF");
    let compute = match std::env::var("INFERENCE_TEST_QWEN4_COMPUTE").as_deref() {
        Ok("strict") | Ok("f32") => CudaCompute::F32,
        _ => CudaCompute::Balanced,
    };
    let t0 = std::time::Instant::now();
    let model = Model::load_on(
        &path,
        Device::Cuda {
            ordinal: 0,
            compute,
        },
    )
    .expect("load real Qwen4-35B-A3B");
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "Loaded Qwen4 in {load_s:.2}s | placement={} | mem={:?}",
        model.placement(),
        model.device_memory().unwrap()
    );

    let prompt = "The capital of Italy is";
    let ids = model.tokenizer().encode(prompt).unwrap();
    eprintln!("Prompt tokens ({}): {:?}", ids.len(), ids);
    let mut session = model.session(4096).unwrap();
    let t_pf = std::time::Instant::now();
    let logits = session.prefill(&ids).unwrap();
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = ranked[0].1;
    let lse = max_l
        + logits
            .iter()
            .map(|&v| (v - max_l).exp() as f64)
            .sum::<f64>()
            .ln() as f32;
    eprintln!("Prefill {} tok in {pf_ms:.1} ms | top-5:", ids.len());
    for &(tok, val) in &ranked[..5] {
        let piece = model.tokenizer().decode(&[tok as u32]).unwrap_or_default();
        eprintln!(
            "  id={tok:6} logit={val:8.4} logprob={:8.4} piece={piece:?}",
            val - lse
        );
    }

    let mut next = ranked[0].0 as u32;
    let mut generated = vec![next];
    let t_dec = std::time::Instant::now();
    for _ in 1..16 {
        let l = session.step(next).unwrap();
        let (best, _) = l
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        next = best as u32;
        generated.push(next);
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let text = model.tokenizer().decode(&generated).unwrap();
    eprintln!(
        "Decode 15 tok in {dec_ms:.1} ms ({:.2} tok/s) | ids={generated:?} | text={text:?}",
        15.0 / (dec_ms / 1000.0)
    );
    assert!(
        text.contains("Rome"),
        "expected Qwen4 completion to mention Rome, got {text:?}"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and the local Qwen4-35B-A3B-UD-IQ3_XXS checkpoint"]
fn pinned_qwen4_mtp_exact_greedy_and_sampling() {
    use crate::{CudaCompute, Device, GenerationOptions, LoadOptions, Model, SamplingOptions};
    let path = std::env::var("INFERENCE_TEST_QWEN4_GGUF").expect("pinned sparse MoE split GGUF");
    let compute = match std::env::var("INFERENCE_TEST_QWEN4_COMPUTE").as_deref() {
        Ok("strict") | Ok("f32") => CudaCompute::F32,
        _ => CudaCompute::Balanced,
    };
    let ctx = 2048;
    let mut model = Model::load_on_configured(
        &path,
        Device::Cuda {
            ordinal: 0,
            compute,
        },
        LoadOptions {
            context: Some(ctx),
            mtp_depth: Some(2),
            ..LoadOptions::default()
        },
    )
    .expect("load real Qwen4-35B-A3B with native MTP");
    eprintln!("Placement: {}", model.placement());

    let prompt =
        "Write a concise Rust function that computes Fibonacci numbers iteratively:\n```rust\n";
    let n_tok = 64;

    model.set_mtp_draft_depth(0);
    let t0 = std::time::Instant::now();
    let base = model.generate(prompt, n_tok, ctx).expect("base greedy");
    let base_tps = base.tokens.len() as f64 / t0.elapsed().as_secs_f64();

    model.set_mtp_draft_depth(2);
    let ids = model.tokenizer().encode(prompt).unwrap();
    let mut sess = model.session(ctx).expect("mtp2 session");
    let mut g_sampler = crate::execution::sampling::Sampler::new(
        SamplingOptions::default(),
        model.tokenizer().vocab_size(),
    )
    .unwrap();
    let t1 = std::time::Instant::now();
    let mut mtp_tokens = Vec::with_capacity(n_tok);
    let mut next = sess
        .select_with_tokenizer(&ids, &mut g_sampler, model.tokenizer())
        .unwrap();
    for _ in 0..n_tok {
        if model.tokenizer().is_stop(next) {
            break;
        }
        mtp_tokens.push(next);
        if mtp_tokens.len() == n_tok {
            break;
        }
        next = sess
            .select_with_tokenizer(
                std::slice::from_ref(&next),
                &mut g_sampler,
                model.tokenizer(),
            )
            .unwrap();
    }
    let mtp_tps = mtp_tokens.len() as f64 / t1.elapsed().as_secs_f64();
    let counts = sess.draft_counts().expect("qwen4 mtp draft counts");
    drop(sess);

    let samp = model
        .generate_with(
            prompt,
            GenerationOptions {
                max_new_tokens: 32,
                sampling: SamplingOptions {
                    temperature: 0.7,
                    top_k: 20,
                    top_p: 0.95,
                    seed: 42,
                },
            },
            ctx,
        )
        .expect("qwen4 mtp lossless sampling");

    eprintln!(
        "Qwen4 ({compute:?}): base={base_tps:.1} tok/s | MTP2={mtp_tps:.1} tok/s ({:.2}x) | accept={}/{} ({:.1}%) | sampled_len={}",
        mtp_tps / base_tps,
        counts.1,
        counts.0,
        100.0 * counts.1 as f64 / counts.0.max(1) as f64,
        samp.tokens.len()
    );
    eprintln!(
        "base text: {:?}",
        model.tokenizer().decode(&base.tokens).unwrap()
    );
    eprintln!(
        "mtp2 text: {:?}",
        model.tokenizer().decode(&mtp_tokens).unwrap()
    );
    assert!(counts.1 > 0, "Qwen4 MTP2 accepted 0 tokens");
    assert_eq!(
        base.tokens, mtp_tokens,
        "Qwen4 MTP2 greedy tokens diverged from K=0 base"
    );
}
