#[allow(dead_code)] // Shared support also has core-only chat helpers.
#[path = "../../core/tests/support/mod.rs"]
mod common;
#[cfg(feature = "cuda")]
#[path = "cuda/gates.rs"]
mod cuda;
#[path = "generation/mod.rs"]
mod generation;

use std::process::Command;

use common::{AB, Checkpoint, END_OF_TEXT, EOS, Encoding, FileFixture, VOCAB, lfm_reference};
use inference_core::{Model, StopReason};

fn inference() -> Command {
    Command::new(env!("CARGO_BIN_EXE_inference"))
}

#[test]
fn help_describes_supported_commands() {
    let output = inference().arg("--help").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("inference tokenize <model.gguf> <prompt>"));
    assert!(stdout.contains("inference run <model.gguf> <prompt>"));
    assert!(stdout.contains("without a chat template"));
}

#[test]
fn version_comes_from_the_shared_core() {
    let output = inference().arg("--version").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        stdout.trim(),
        format!("inference {}", inference_core::VERSION)
    );
}

#[test]
fn unsupported_arguments_fail_explicitly() {
    let output = inference().arg("run").output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8(output.stderr).unwrap().contains("--help"));
    let output = inference()
        .args(["run", "not-opened.gguf", "prompt", "--context", "0"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("positive integer")
    );
}

#[test]
fn cuda_rejects_a_cpu_kernel_option() {
    let output = inference()
        .args([
            "run",
            "not-opened.gguf",
            "prompt",
            "--device",
            "cuda:0",
            "--kernel",
            "scalar",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--kernel is only valid on the CPU"));
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cuda_without_the_feature_fails_before_model_open() {
    use inference_core::Device;

    let error = Model::load_on("not-opened.gguf", Device::cuda(0))
        .err()
        .unwrap();
    assert!(error.to_string().contains("no CUDA feature"));
    let output = inference()
        .args(["run", "not-opened.gguf", "prompt", "--device", "cuda"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("no CUDA feature"));
}

#[test]
fn cli_tokenizes_and_runs_a_generated_q8_checkpoint() {
    let file = FileFixture::write(&Checkpoint::new(Encoding::Q8, Some(u32::from(b'!'))).bytes());
    let ids = inference()
        .arg("tokenize")
        .arg(file.path())
        .arg("ab à")
        .output()
        .unwrap();
    assert!(
        ids.status.success(),
        "{}",
        String::from_utf8_lossy(&ids.stderr)
    );
    assert_eq!(
        String::from_utf8(ids.stdout).unwrap().trim(),
        format!("[{AB}, 32, 195, 160]")
    );

    let run = |context: &str| {
        inference()
            .arg("run")
            .arg(file.path())
            .args(["A", "--max-new-tokens", "1", "--context", context])
            .output()
            .unwrap()
    };
    let output = run("2");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"!");
    let output = run("1");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("exceed context")
    );
}

#[test]
fn shared_prefill_and_observed_generation_match_incremental_and_raw_paths() {
    use inference_core::GenerationEvent::{PrefillFinished, PrefillStarted, Token};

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
    let expected = lfm_reference::logits(&prefix);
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
fn lfm3_runs_past_its_convolution_and_attention_windows() {
    let all_scores = |encoding| {
        let model = common::lfm3::checkpoint(encoding, [0, 2, 2]);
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
fn lfm3_tiles_match_avx2_through_chunk_tails_and_decode() {
    use inference_core::CpuKernel;
    if !CpuKernel::Avx2Batch.is_available() {
        return;
    }
    let prefix = b"ABCADEFBACDEAFBCADBEACDFBECD".map(u32::from);
    for encoding in [Encoding::F32, Encoding::Q8] {
        let checkpoint = common::lfm3::checkpoint(encoding, [0, 2, 2]);
        let file = FileFixture::write(&checkpoint.bytes());
        let single = Model::load_with_kernel(file.path(), CpuKernel::Avx2).unwrap();
        for (kernel, ends) in [
            (CpuKernel::Avx2Batch, [1, 5, 14, 22, 25, prefix.len()]),
            (CpuKernel::Avx2Wide, [1, 9, 26, 27, 28, prefix.len()]),
        ] {
            let tiled = Model::load_with_kernel(file.path(), kernel).unwrap();
            let mut single = single.session(32).unwrap();
            let mut tiled = tiled.session(32).unwrap();
            let exact = |reference: &[f32], actual: &[f32]| {
                assert_eq!(reference.len(), actual.len());
                for (&a, &b) in reference.iter().zip(actual) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            };
            let mut start = 0;
            assert!(tiled.prefill(&[65, 66, 67, u32::MAX]).is_err());
            // Start on a non-tile-aligned position, then exercise exact tiles,
            // multiple tiles with a tail and appends below the tile size.
            for end in ends {
                if end == start {
                    continue;
                }
                let ids = &prefix[start..end];
                exact(single.prefill(ids).unwrap(), tiled.prefill(ids).unwrap());
                start = end;
            }
            exact(single.step(65).unwrap(), tiled.step(65).unwrap());
        }
    }
}

#[test]
fn packed_lfm3_matches_scalar_and_its_single_tokens() {
    use inference_core::CpuKernel;
    for kernel in [CpuKernel::VnniPrecise, CpuKernel::Avx2Packed] {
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
            let mut checkpoint = common::lfm3::checkpoint(encoding, [0, 2, 2]);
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
            let compare = |reference: &[f32], single: &[f32], tile: &[f32]| {
                for ((&a, &b), &c) in reference.iter().zip(single).zip(tile) {
                    assert_eq!(b.to_bits(), c.to_bits());
                    assert!((a - c).abs() < 3e-5, "scalar {a}, {kernel:?} {c}");
                    if kernel == CpuKernel::Avx2Packed {
                        assert_eq!(a.to_bits(), c.to_bits());
                    }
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
    use inference_core::CpuKernel;
    if !CpuKernel::Avx2Batch.is_available() {
        return;
    }
    let mut checkpoint = common::lfm3::checkpoint(Encoding::F32, [0, 2, 2]);
    let embedding = checkpoint
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    let offset = usize::from(b'A') * embedding.shape[0] as usize * 4;
    embedding.bytes[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let file = FileFixture::write(&checkpoint.bytes());
    for (kernel, count) in [
        (CpuKernel::Avx2Batch, 4),
        (CpuKernel::Avx2Wide, 8),
        (CpuKernel::VnniPrecise, 8),
        (CpuKernel::Avx2Packed, 8),
    ] {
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
    use inference_core::CpuKernel;
    let mut checkpoint = Checkpoint::new(Encoding::Q8, None);
    checkpoint.set_architecture("unverified_test_architecture");
    let file = FileFixture::write(&checkpoint.bytes());
    for kernel in [
        CpuKernel::Scalar,
        CpuKernel::Avx2Batch,
        CpuKernel::Avx2Wide,
        CpuKernel::VnniPrecise,
        CpuKernel::Avx2Packed,
    ] {
        let error = Model::load_with_kernel(file.path(), kernel).err().unwrap();
        assert!(error.to_string().contains("architecture"));
    }
}

#[test]
fn lfm3_validates_signed_layer_metadata() {
    let invalid = common::lfm3::checkpoint(Encoding::F32, [0, -1, 2]);
    reject(
        &invalid.bytes(),
        "LFM3 KV head counts must be between zero and the query head count",
    );
    let mut invalid = common::lfm3::checkpoint(Encoding::F32, [0, 2, 2]);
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
