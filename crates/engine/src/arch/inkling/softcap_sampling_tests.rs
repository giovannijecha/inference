//! Permanent CUDA regression tests for B-3: Inkling single-sequence selection
//! and device-side sampling over post-softcap logits (values, metadata, greedy ties,
//! softmax, top-k/top-p, softcap-disabled, non-finite errors, and batch parity).

use super::test_fixtures::build_synthetic_inkling_gguf;
use crate::{
    CudaCompute, DecodeMode, LoadOptions, SamplingOptions,
    cuda::Cuda,
    execution::CudaOut,
    execution::sampling::Sampler,
    format::gguf::Gguf,
    ops::{Ops, WeightType},
};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn temp_gguf(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "inference-r6b1-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    let p = dir.join("inkling_b3.gguf");
    fs::write(&p, build_synthetic_inkling_gguf(false, false)).unwrap();
    p
}

fn set_target_raw_logits(net: &mut super::Network<Cuda>, v: &[f32], target_raw: &[f32]) {
    let d = net.config.width;
    let vocab = net.config.vocab;
    assert_eq!(v.len(), d);
    assert_eq!(target_raw.len(), vocab);
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    assert!(norm_sq > 1e-6);
    let mut raw_bytes = Vec::with_capacity(vocab * d * 4);
    for &t in target_raw {
        let scale = t / norm_sq;
        for &vj in v {
            raw_bytes.extend_from_slice(&(scale * vj).to_le_bytes());
        }
    }
    let _g = net.device.enter().unwrap();
    net.output = net
        .device
        .matrix(WeightType::F32, d, vocab, raw_bytes)
        .unwrap();
}

fn capture_head_input(net: &super::Network<Cuda>, prompt: &[u32]) -> Vec<f32> {
    let mut w = net.workspace(64).unwrap();
    let mut host = vec![0.0f32; net.config.vocab];
    net.evaluate_cuda(prompt, &mut w, CudaOut::Logits(&mut host))
        .unwrap();
    let _g = net.device.enter().unwrap();
    let guard = net.scratch_pool.lock().unwrap();
    let s = guard.as_ref().unwrap();
    let mut bytes = vec![0u8; net.config.width * 4];
    s.ffn_normed.download_bytes_at(0, &mut bytes).unwrap();
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn cpu_ref_sample(post_logits: &[f32], opts: SamplingOptions, draw: f64) -> u32 {
    let mut sampler = Sampler::new(opts, post_logits.len()).unwrap();
    sampler.sample_with_draw(post_logits, draw).unwrap()
}

fn cpu_ref_greedy(post_logits: &[f32]) -> u32 {
    post_logits
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
        .map(|(i, _)| i as u32)
        .unwrap()
}

#[test]
#[ignore = "requires a CUDA device"]
fn b3_logits_softcapped_metadata_matches_enabled_disabled_tie_and_nan() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = cuda.enter().unwrap();
    let cols = 32usize;
    let vocab = 64usize;
    let mut x_host = vec![0.0f32; cols];
    x_host[0] = 1.0;
    let x = cuda.scratch(cols).unwrap();
    x.upload_f32(&x_host).unwrap();

    let make_mat = |raw: &[f32]| {
        let mut bytes = vec![0u8; vocab * cols * 4];
        for (r, &v) in raw.iter().enumerate() {
            bytes[r * cols * 4..r * cols * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        cuda.matrix(WeightType::F32, cols, vocab, bytes).unwrap()
    };

    let mut raw = vec![-10.0f32; vocab];
    raw[2] = 350.0;
    raw[5] = 400.0;
    let mat = make_mat(&raw);
    let mut scratch = cuda.logits_buffer(vocab).unwrap();
    let mut host = vec![0.0f32; vocab];

    // Softcap enabled (30.0): both ID 2 and ID 5 saturate to exact 30.0 -> lower ID 2 wins, max == 30.0.
    cuda.logits_softcapped(&mat, &x, &mut scratch, &mut host, Some(30.0))
        .unwrap();
    let sel = scratch.download_selected_for_test().unwrap();
    assert_eq!(sel[0], 2, "saturated softcap tie must select lower ID 2");
    assert_eq!(sel[1], 0, "finite post-softcap logits must have invalid=0");
    assert_eq!(f32::from_bits(sel[2]), 30.0f32);
    assert_eq!(cuda.read_greedy(&scratch, &mut host).unwrap(), Some(2));

    // Softcap disabled (None): raw max 400.0 at ID 5 wins.
    cuda.logits_softcapped(&mat, &x, &mut scratch, &mut host, None)
        .unwrap();
    let sel = scratch.download_selected_for_test().unwrap();
    assert_eq!(sel[0], 5);
    assert_eq!(sel[1], 0);
    assert_eq!(f32::from_bits(sel[2]), 400.0f32);
    assert_eq!(cuda.read_greedy(&scratch, &mut host).unwrap(), Some(5));

    // Non-finite (NaN) propagates through softcap -> invalid=1 -> greedy and sampled both fail.
    let mut nan_raw = vec![-1.0f32; vocab];
    nan_raw[7] = f32::NAN;
    let nan_mat = make_mat(&nan_raw);
    cuda.logits_softcapped(&nan_mat, &x, &mut scratch, &mut host, Some(30.0))
        .unwrap();
    let sel = scratch.download_selected_for_test().unwrap();
    assert_ne!(sel[1], 0, "NaN logit must set invalid flag");
    assert!(cuda.read_greedy(&scratch, &mut host).is_err());
    let opts = SamplingOptions {
        temperature: 0.7,
        top_k: 8,
        top_p: 0.9,
        seed: 1,
    };
    assert!(cuda.read_sampled(&scratch, opts, 0.5).is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn b3_inkling_single_head_sampling_greedy_and_batch_parity_after_softcap() {
    let gguf_path = temp_gguf("b3-green");
    let gguf = Gguf::open(&gguf_path).unwrap();
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let mut net = super::Network::load_cuda(
        gguf,
        64,
        cuda,
        LoadOptions {
            context: Some(64),
            disk_cache_mib: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    let vocab = net.config.vocab;
    let prompt = [1u32, 2, 3];
    let head_in = capture_head_input(&net, &prompt);
    let mut post_logits = vec![0.0f32; vocab];
    let mut host = vec![0.0f32; vocab];

    // Helper verifying single-sequence device sampling (Some(id), not host fallback),
    // CPU reference over the same post-softcap logits, and C=2 batch parity.
    let check_case = |net: &super::Network<Cuda>,
                      post_logits: &[f32],
                      opts: SamplingOptions,
                      draw: f64,
                      label: &str| {
        let expected = cpu_ref_sample(post_logits, opts, draw);
        let mut w_s = net.workspace(64).unwrap();
        let mut h = vec![0.0f32; vocab];
        let got_single = net
            .evaluate_cuda(&prompt, &mut w_s, CudaOut::Sampled(&mut h, opts, draw))
            .unwrap()
            .expect("device sampling must return Some(id) without host fallback");
        assert_eq!(got_single, expected, "{label}: single != CPU ref");

        let mut b1 = net.workspace(64).unwrap();
        let mut b2 = net.workspace(64).unwrap();
        net.evaluate_cuda(&prompt[..2], &mut b1, CudaOut::State)
            .unwrap();
        net.evaluate_cuda(&prompt[..2], &mut b2, CudaOut::State)
            .unwrap();
        let mut o1 = vec![0.0f32; vocab];
        let mut o2 = vec![0.0f32; vocab];
        let mut ws = [&mut *b1, &mut *b2];
        let mut os = [o1.as_mut_slice(), o2.as_mut_slice()];
        let batch = net
            .decode_batch_cuda(
                &mut ws,
                &[prompt[2], prompt[2]],
                &[
                    DecodeMode::Sampled(opts, draw),
                    DecodeMode::Sampled(opts, draw),
                ],
                &mut os,
            )
            .unwrap();
        assert_eq!(
            batch,
            vec![Some(expected), Some(expected)],
            "{label}: batch mismatch"
        );
    };

    // 1. Positive high raw logits (+120, +119.5, +118) with softcap=30:
    //    both pure softmax AND top-k/top-p must match post-softcap reference.
    let mut pos_raw = vec![-20.0f32; vocab];
    pos_raw[2] = 120.0;
    pos_raw[3] = 119.5;
    pos_raw[4] = 118.0;
    set_target_raw_logits(&mut net, &head_in, &pos_raw);
    let mut w = net.workspace(64).unwrap();
    net.evaluate_cuda(&prompt, &mut w, CudaOut::Logits(&mut post_logits))
        .unwrap();
    check_case(
        &net,
        &post_logits,
        SamplingOptions {
            temperature: 0.1,
            top_k: 0,
            top_p: 1.0,
            seed: 7,
        },
        0.85,
        "positive_softmax",
    );
    check_case(
        &net,
        &post_logits,
        SamplingOptions {
            temperature: 0.1,
            top_k: 4,
            top_p: 0.95,
            seed: 7,
        },
        0.85,
        "positive_nucleus",
    );

    // 2. All negative raw logits (-25, -26, -35) with softcap=30:
    //    both pure softmax AND top-k/top-p must match post-softcap reference.
    let mut neg_raw = vec![-200.0f32; vocab];
    neg_raw[1] = -25.0;
    neg_raw[2] = -26.0;
    neg_raw[3] = -35.0;
    set_target_raw_logits(&mut net, &head_in, &neg_raw);
    let mut w2 = net.workspace(64).unwrap();
    net.evaluate_cuda(&prompt, &mut w2, CudaOut::Logits(&mut post_logits))
        .unwrap();
    check_case(
        &net,
        &post_logits,
        SamplingOptions {
            temperature: 0.25,
            top_k: 0,
            top_p: 1.0,
            seed: 9,
        },
        0.70,
        "negative_softmax",
    );
    check_case(
        &net,
        &post_logits,
        SamplingOptions {
            temperature: 0.25,
            top_k: 3,
            top_p: 0.95,
            seed: 9,
        },
        0.70,
        "negative_nucleus",
    );

    // 3. Saturated greedy tie (+350 at ID 2, +400 at ID 5) -> exact lower-ID tie (2)
    //    across Output::Logits, Output::Greedy, and decode_batch_cuda.
    let mut tie_raw = vec![-10.0f32; vocab];
    tie_raw[2] = 350.0;
    tie_raw[5] = 400.0;
    set_target_raw_logits(&mut net, &head_in, &tie_raw);
    let mut w3 = net.workspace(64).unwrap();
    net.evaluate_cuda(&prompt, &mut w3, CudaOut::Logits(&mut post_logits))
        .unwrap();
    assert_eq!(post_logits[2], post_logits[5]);
    assert_eq!(cpu_ref_greedy(&post_logits), 2);
    let mut w4 = net.workspace(64).unwrap();
    assert_eq!(
        net.evaluate_cuda(&prompt, &mut w4, CudaOut::Greedy(&mut host))
            .unwrap(),
        Some(2)
    );
    let mut b1 = net.workspace(64).unwrap();
    let mut b2 = net.workspace(64).unwrap();
    net.evaluate_cuda(&prompt[..2], &mut b1, CudaOut::State)
        .unwrap();
    net.evaluate_cuda(&prompt[..2], &mut b2, CudaOut::State)
        .unwrap();
    let mut o1 = vec![0.0f32; vocab];
    let mut o2 = vec![0.0f32; vocab];
    let mut ws = [&mut *b1, &mut *b2];
    let mut os = [o1.as_mut_slice(), o2.as_mut_slice()];
    let batch_tie = net
        .decode_batch_cuda(
            &mut ws,
            &[prompt[2], prompt[2]],
            &[DecodeMode::Greedy, DecodeMode::Greedy],
            &mut os,
        )
        .unwrap();
    assert_eq!(batch_tie, vec![Some(2), Some(2)]);

    // 4. Non-finite (NaN) fails explicitly and poisons workspace across Logits, Greedy, Sampled.
    let mut nan_raw = vec![-1.0f32; vocab];
    nan_raw[11] = f32::NAN;
    set_target_raw_logits(&mut net, &head_in, &nan_raw);
    let opts_any = SamplingOptions {
        temperature: 0.7,
        top_k: 4,
        top_p: 0.9,
        seed: 3,
    };
    for mode in 0..3 {
        let mut wn = net.workspace(64).unwrap();
        let res = match mode {
            0 => net.evaluate_cuda(&prompt, &mut wn, CudaOut::Logits(&mut host)),
            1 => net.evaluate_cuda(&prompt, &mut wn, CudaOut::Greedy(&mut host)),
            _ => net.evaluate_cuda(&prompt, &mut wn, CudaOut::Sampled(&mut host, opts_any, 0.5)),
        };
        assert!(res.is_err(), "NaN mode {mode} must fail explicitly");
        assert!(wn.poisoned, "NaN mode {mode} must poison workspace");
    }

    let _ = fs::remove_dir_all(gguf_path.parent().unwrap());
}
