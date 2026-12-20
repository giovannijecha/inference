#[allow(dead_code)]
#[path = "support/mod.rs"]
mod common;
#[cfg(feature = "cuda")]
#[path = "cuda/gates.rs"]
mod cuda;
use common::{Checkpoint, END_OF_TEXT, EOS, Encoding, FileFixture, VOCAB, scalar_reference};
use inference_engine::{Model, StopReason};
#[test]
fn shared_prefill_and_observed_generation_match_incremental_and_raw_paths() {
    use inference_engine::GenerationEvent::{PrefillFinished, PrefillStarted, Token};

    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, None).bytes());
    let model = Model::load(file.path()).unwrap();
    let prefix = b"ABCA".map(u32::from);
    let mut chunk = model.session(prefix.len()).unwrap();
    assert!(chunk.prefill(&[prefix[0], VOCAB as u32]).is_err());
    let logits = chunk.prefill(&prefix).unwrap();
    let mut steps = model.session(prefix.len()).unwrap();
    for &token in &prefix[..3] {
        steps.step(token).unwrap();
    }
    assert_eq!(logits, steps.step(prefix[3]).unwrap());
    assert!(chunk.prefill(&[prefix[0]]).is_err());

    let raw = model.generate("AB", 4, 6).unwrap();
    let mut events = Vec::new();
    let measured = model
        .generate_ids(&prefix[..2], 4, 6, |event| events.push(event))
        .unwrap();
    assert_eq!(raw.text, measured.text);
    assert_eq!(raw.tokens, measured.tokens);
    assert_eq!(raw.stop_reason, measured.stop_reason);
    assert_eq!(
        events,
        [PrefillStarted, PrefillFinished]
            .into_iter()
            .chain(raw.tokens.into_iter().map(Token))
            .collect::<Vec<_>>()
    );
}

#[test]
fn cached_logits_match_the_independent_prefix_oracle() {
    let prefix = b"ABCA".map(u32::from);
    let expected = scalar_reference::logits(&prefix);
    let winners = [217, 240, 55, 214];
    for encoding in [Encoding::F32, Encoding::Q8] {
        let file = FileFixture::write(&Checkpoint::new(encoding, None).bytes());
        let model = Model::load(file.path()).unwrap();
        let mut session = model.session(4).unwrap();
        assert!(session.step(VOCAB as u32).is_err());
        for (i, (&token, oracle)) in prefix.iter().zip(&expected).enumerate() {
            let scores = session.step(token).unwrap();
            assert_eq!(scores.len(), VOCAB);
            let best = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(best, winners[i], "position {i}");
            for (id, (&actual, &reference)) in scores.iter().zip(oracle).enumerate() {
                let error = (f64::from(actual) - reference).abs();
                assert!(error < 3e-5, "position {i}, token {id}: error {error}");
            }
        }
        assert!(session.step(u32::from(b'A')).is_err());

        let result = model.generate("AB", 4, 6).unwrap();
        assert_eq!(result.tokens, [240, 214, 3, 92]);
        assert_eq!(result.stop_reason, StopReason::TokenLimit);
        assert!(model.generate("", 4, 6).is_err());
        assert!(model.generate("AB", 0, 6).is_err());
        assert!(model.session(model.context_limit() + 1).is_err());
    }
}

#[test]
fn eos_and_end_of_text_stop_before_emission() {
    for stop in [EOS, END_OF_TEXT] {
        let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, Some(stop)).bytes());
        let result = Model::load(file.path())
            .unwrap()
            .generate("A", 3, 4)
            .unwrap();
        assert_eq!(result.stop_reason, StopReason::EndOfSequence);
        assert!(result.tokens.is_empty());
        assert!(result.text.is_empty());
    }
}

#[test]
fn hybrid_runs_past_its_convolution_and_attention_windows() {
    let all_scores = |encoding| {
        let model = common::hybrid::checkpoint(encoding, [0, 2, 2]);
        let file = FileFixture::write(&model.bytes());
        let model = Model::load(file.path()).unwrap();
        let mut session = model.session(5).unwrap();
        let scores: Vec<_> = b"ABCDA"
            .iter()
            .map(|&token| session.step(u32::from(token)).unwrap().to_vec())
            .collect();
        assert!(session.step(u32::from(b'A')).is_err());
        scores
    };
    let f32_scores = all_scores(Encoding::F32);
    let q8_scores = all_scores(Encoding::Q8);
    assert_ne!(
        f32_scores[0], f32_scores[4],
        "prefix state must affect repeated input tokens"
    );
    for (dense, quantized) in f32_scores.iter().zip(q8_scores) {
        for (&a, b) in dense.iter().zip(quantized) {
            assert!((a - b).abs() < 5e-5, "F32 {a}, Q8_0 {b}");
        }
    }
}

#[test]
fn packed_hybrid_matches_scalar_and_its_single_tokens() {
    use inference_engine::CpuKernel;
    for kernel in [CpuKernel::Avx2Packed, CpuKernel::AvxVnni] {
        if !kernel.is_available() {
            continue;
        }
        let prefix: Vec<_> = b"ABCADEFBACDEAFBCADBEACDFBECD"
            .iter()
            .copied()
            .cycle()
            .take(216)
            .map(u32::from)
            .collect();
        for encoding in [Encoding::F32, Encoding::Q8] {
            let mut checkpoint = common::hybrid::checkpoint(encoding, [0, 2, 2]);
            let (_, context) = checkpoint
                .metadata
                .iter_mut()
                .find(|(key, _)| key == "lfm3.context_length")
                .unwrap();
            context[4..].copy_from_slice(&256_u32.to_le_bytes());
            let file = FileFixture::write(&checkpoint.bytes());
            let scalar_model = Model::load(file.path()).unwrap();
            let model = Model::load_with_kernel(file.path(), kernel).unwrap();
            let mut scalar = scalar_model.session(256).unwrap();
            let mut singles = model.session(256).unwrap();
            let mut tiled = model.session(256).unwrap();
            let tol = if kernel == CpuKernel::AvxVnni {
                1.5e-1
            } else {
                3e-5
            };
            let compare = |reference: &[f32], single: &[f32], tile: &[f32]| {
                for ((&a, &b), &c) in reference.iter().zip(single).zip(tile) {
                    if kernel == CpuKernel::Avx2Packed {
                        assert_eq!(b.to_bits(), c.to_bits());
                        assert_eq!(a.to_bits(), c.to_bits());
                    } else {
                        assert!((b - c).abs() < tol, "single {b}, tile {c}");
                    }
                    assert!((a - c).abs() < tol, "scalar {a}, {kernel:?} {c}");
                }
            };
            let mut start = 0;
            for end in [1, 9, 74, 80, 209, prefix.len()] {
                let ids = &prefix[start..end];
                for &id in &ids[..ids.len() - 1] {
                    singles.step(id).unwrap();
                }
                compare(
                    scalar.prefill(ids).unwrap(),
                    singles.step(*ids.last().unwrap()).unwrap(),
                    tiled.prefill(ids).unwrap(),
                );
                start = end;
            }
            compare(
                scalar.step(65).unwrap(),
                singles.step(65).unwrap(),
                tiled.step(65).unwrap(),
            );
            // A context below the maximum tile size must still use partial tiles.
            let mut scalar = scalar_model.session(5).unwrap();
            let mut singles = model.session(5).unwrap();
            let mut tiled = model.session(5).unwrap();
            for &id in &prefix[..2] {
                singles.step(id).unwrap();
            }
            compare(
                scalar.prefill(&prefix[..3]).unwrap(),
                singles.step(prefix[2]).unwrap(),
                tiled.prefill(&prefix[..3]).unwrap(),
            );
            compare(
                scalar.step(prefix[3]).unwrap(),
                singles.step(prefix[3]).unwrap(),
                tiled.step(prefix[3]).unwrap(),
            );
        }
    }
}

#[test]
fn non_finite_tiled_prefill_cannot_leave_live_history() {
    use inference_engine::CpuKernel;
    let mut checkpoint = common::hybrid::checkpoint(Encoding::F32, [0, 2, 2]);
    let embedding = checkpoint
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    let offset = usize::from(b'A') * embedding.shape[0] as usize * 4;
    embedding.bytes[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let file = FileFixture::write(&checkpoint.bytes());
    for (kernel, count) in [(CpuKernel::Avx2Packed, 8), (CpuKernel::AvxVnni, 8)] {
        if !kernel.is_available() {
            continue;
        }
        let model = Model::load_with_kernel(file.path(), kernel).unwrap();
        let mut session = model.session(9).unwrap();
        assert!(
            session
                .prefill(
                    &b"ABCDABCD"[..count]
                        .iter()
                        .copied()
                        .map(u32::from)
                        .collect::<Vec<_>>()
                )
                .unwrap_err()
                .to_string()
                .contains("non-finite")
        );
        assert!(
            session
                .step(u32::from(b'E'))
                .unwrap_err()
                .to_string()
                .contains("cannot be reused")
        );
    }
}

#[test]
fn cpu_kernels_reject_unknown_architecture_before_open() {
    use inference_engine::CpuKernel;
    let mut checkpoint = Checkpoint::new(Encoding::Q8, None);
    checkpoint.set_architecture("unverified_test_architecture");
    let file = FileFixture::write(&checkpoint.bytes());
    for kernel in [CpuKernel::Scalar, CpuKernel::Avx2Packed, CpuKernel::AvxVnni] {
        let error = Model::load_with_kernel(file.path(), kernel).err().unwrap();
        assert!(error.to_string().contains("architecture"));
    }
}

#[test]
fn hybrid_validates_signed_layer_metadata() {
    let invalid = common::hybrid::checkpoint(Encoding::F32, [0, -1, 2]);
    reject(
        &invalid.bytes(),
        "LFM3 KV head counts must be between zero and the query head count",
    );
    let mut invalid = common::hybrid::checkpoint(Encoding::F32, [0, 2, 2]);
    let (_, pattern) = invalid
        .metadata
        .iter_mut()
        .find(|(key, _)| key == "lfm3.attention.sliding_window_pattern")
        .unwrap();
    pattern[16] = 2;
    reject(&invalid.bytes(), "GGUF bool must be 0 or 1");
}

fn reject(bytes: &[u8], message: &str) {
    let file = FileFixture::write(bytes);
    let error = match Model::load(file.path()) {
        Ok(_) => panic!("expected a checkpoint rejection: {message}"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains(message), "{error}");
}

#[test]
fn loader_rejects_truncation_and_wrong_shapes() {
    let mut model = Checkpoint::new(Encoding::Q8, None);
    let mut bytes = model.bytes();
    bytes.pop();
    reject(&bytes, "truncated GGUF tensor data");
    let norm = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.1.attn_q_norm.weight")
        .unwrap();
    norm.shape[0] /= 2;
    reject(
        &model.bytes(),
        "tensor blk.1.attn_q_norm.weight: expected shape",
    );
}

#[test]
fn loader_rejects_duplicate_metadata_and_unsupported_architecture_options() {
    let mut model = Checkpoint::new(Encoding::F32, None);
    model.put_text("lfm3.rope.scaling.type", "yarn");
    reject(&model.bytes(), "LFM3 metadata lfm3.rope.scaling.type");
    model.put_text("general.architecture", "lfm3");
    reject(&model.bytes(), "duplicate metadata general.architecture");
}

#[test]
fn non_qwen4_default_speculation_stays_auto_on_cpu() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, None).bytes());
    let model = Model::load(file.path()).unwrap();
    assert_eq!(
        model.speculation_mode(),
        inference_engine::SpeculationMode::Auto
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_non_qwen4_balanced_default_speculation_stays_auto() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, None).bytes());
    let model = Model::load_on(
        file.path(),
        inference_engine::Device::Cuda {
            ordinal: 0,
            compute: inference_engine::CudaCompute::Balanced,
        },
    )
    .unwrap();
    assert_eq!(
        model.speculation_mode(),
        inference_engine::SpeculationMode::Auto
    );
}
