//! Opt-in CUDA gates over the generated LFM3 checkpoints.

use super::{Checkpoint, Encoding, FileFixture, VOCAB, common, inference};
use inference_core::{CpuKernel, CudaCompute, Device, Model};

const MAX_LOGIT_ERROR: f32 = 3e-5;
const MAX_Q16_LOGIT_ERROR: f32 = 5e-3;

#[test]
#[ignore = "requires an explicitly selected CUDA GPU"]
fn cuda_q16_sessions_keep_causal_state_across_tiles_and_reuse() {
    let file = FileFixture::write(&common::lfm3::checkpoint(Encoding::Q8, [0, 2, 2]).bytes());
    let gpu = Model::load_on(
        file.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::Q16,
        },
    )
    .unwrap();
    let prefix = b"ABCADEFBACDEAFBCADBEACDFBECD".map(u32::from);
    let mut steps = gpu.session(32).unwrap();
    let mut split = gpu.session(32).unwrap();
    let mut full = gpu.session(32).unwrap();
    let expected: Vec<_> = prefix
        .iter()
        .map(|&id| steps.step(id).unwrap().to_vec())
        .collect();
    let compare_tiles = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        assert_eq!(winner(a), winner(b));
        assert!(a.iter().zip(b).all(|(&x, &y)| x.is_finite()
            && y.is_finite()
            && (x - y).abs() <= MAX_Q16_LOGIT_ERROR));
    };
    let mut start = 0;
    for end in [1, 5, 14, 22, 25, prefix.len()] {
        compare_tiles(
            &expected[end - 1],
            split.prefill(&prefix[start..end]).unwrap(),
        );
        start = end;
    }
    compare_tiles(expected.last().unwrap(), full.prefill(&prefix).unwrap());
    let next = steps.step(u32::from(b'A')).unwrap().to_vec();
    compare_tiles(&next, split.step(u32::from(b'A')).unwrap());
    compare_tiles(&next, full.step(u32::from(b'A')).unwrap());
    drop((steps, split, full));
    let a = gpu.generate_ids(&prefix[..5], 4, 9, |_| {}).unwrap().tokens;
    let _ = gpu.generate_ids(&prefix[6..11], 4, 9, |_| {}).unwrap();
    let b = gpu.generate_ids(&prefix[..5], 4, 9, |_| {}).unwrap().tokens;
    assert_eq!(a, b);
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU"]
fn cuda_q16_repeated_prefill_shapes_advance_current_session() {
    let mut checkpoint = common::lfm3::checkpoint(Encoding::Q8, [0, 2, 2]);
    checkpoint
        .metadata
        .retain(|(key, _)| key != "lfm3.context_length");
    checkpoint.put("lfm3.context_length", 4, 128_u32.to_le_bytes().to_vec());
    let file = FileFixture::write(&checkpoint.bytes());
    let cpu = Model::load(file.path()).unwrap();
    let gpu = Model::load_on(
        file.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::Q16,
        },
    )
    .unwrap();
    let compare = |a: &[f32], b: &[f32]| {
        assert_eq!(winner(a), winner(b));
        assert!(a.iter().zip(b).all(|(&x, &y)| x.is_finite()
            && y.is_finite()
            && (x - y).abs() <= MAX_Q16_LOGIT_ERROR));
    };
    for count in [32, 33] {
        // First run captures and replays; the second recycles the workspace.
        // Every append has different IDs and a different populated position.
        for pass in 0..2 {
            let mut reference = cpu.session(128).unwrap();
            let mut actual = gpu.session(128).unwrap();
            let mut other = gpu.session(128).unwrap();
            for append in 0..3 {
                let tokens: Vec<_> = (0..count)
                    .map(|i| u32::from(b'A' + ((i * 3 + append + pass * 2) % 6) as u8))
                    .collect();
                // Another live session must not overwrite captured encoding.
                other.prefill(&tokens).unwrap();
                compare(
                    reference.prefill(&tokens).unwrap(),
                    actual.prefill(&tokens).unwrap(),
                );
            }
            compare(reference.step(65).unwrap(), actual.step(65).unwrap());
            // Drop the other workspace after the tested one is recycled.
            drop(actual);
            drop(other);
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU and a long 4096-token session"]
fn cuda_q16_long_context_replays_prefill_and_decode_graphs_after_recycling() {
    let mut checkpoint = common::lfm3::checkpoint(Encoding::Q8, [0, 2, 2]);
    let (_, context) = checkpoint
        .metadata
        .iter_mut()
        .find(|(key, _)| key == "lfm3.context_length")
        .unwrap();
    context[4..].copy_from_slice(&4096_u32.to_le_bytes());
    let file = FileFixture::write(&checkpoint.bytes());
    let cpu = Model::load(file.path()).unwrap();
    let gpu = Model::load_on(
        file.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::Q16,
        },
    )
    .unwrap();
    let prefix: Vec<_> = (0..4096)
        .map(|index| u32::from(b'A' + ((index * 5 + index / 7) % 7) as u8))
        .collect();
    let compare_q16 = |reference: &[f32], actual: &[f32], position: usize| {
        assert_eq!(reference.len(), VOCAB);
        assert_eq!(actual.len(), VOCAB);
        assert_eq!(
            winner(reference),
            winner(actual),
            "token {position}: greedy ID"
        );
        for (id, (&expected, &observed)) in reference.iter().zip(actual).enumerate() {
            assert!(
                expected.is_finite() && observed.is_finite(),
                "token {position}: non-finite logit {id}"
            );
            let error = (expected - observed).abs();
            assert!(
                error <= MAX_Q16_LOGIT_ERROR,
                "token {position}, logit {id}: error {error:.8e}"
            );
        }
    };

    let mut reference = cpu.session(4096).unwrap();
    let mut actual = gpu.session(4096).unwrap();
    let mut start = 0;
    // The second 256-token append captures this shape; later appends replay
    // it with new input and cursor positions on both sides of 1024 and 2048.
    for end in (256..=3840).step_by(256) {
        compare_q16(
            reference.prefill(&prefix[start..end]).unwrap(),
            actual.prefill(&prefix[start..end]).unwrap(),
            end,
        );
        start = end;
    }
    compare_q16(
        reference.prefill(&prefix[start..4093]).unwrap(),
        actual.prefill(&prefix[start..4093]).unwrap(),
        4093,
    );
    // First decode captures; the next two replay at the final live positions.
    for (position, &token) in prefix.iter().enumerate().skip(4093) {
        compare_q16(
            reference.step(token).unwrap(),
            actual.step(token).unwrap(),
            position + 1,
        );
    }
    assert_eq!(actual.position(), 4096);
    assert!(actual.step(u32::from(b'A')).is_err());
    assert_eq!(actual.position(), 4096);
    drop(actual);

    // The pooled workspace still owns its captured decode graph. New history
    // starts from zero and a new cursor, with different input tokens.
    let mut fresh = cpu.session(4096).unwrap();
    let mut recycled = gpu.session(4096).unwrap();
    compare_q16(
        fresh.prefill(&prefix[64..97]).unwrap(),
        recycled.prefill(&prefix[64..97]).unwrap(),
        33,
    );
    compare_q16(
        fresh.step(prefix[97]).unwrap(),
        recycled.step(prefix[97]).unwrap(),
        34,
    );
}

fn winner(scores: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..scores.len() {
        if scores[index] > scores[best] {
            best = index;
        }
    }
    best
}

fn compare(reference: &[f32], actual: &[f32], case: &str) {
    assert_eq!(reference.len(), VOCAB);
    assert_eq!(actual.len(), VOCAB);
    assert_eq!(winner(actual), winner(reference), "{case}: greedy ID");
    for (id, (&cpu, &cuda)) in reference.iter().zip(actual).enumerate() {
        assert!(
            cpu.is_finite() && cuda.is_finite(),
            "{case}: non-finite logit {id}"
        );
        let error = (cpu - cuda).abs();
        assert!(
            error <= MAX_LOGIT_ERROR,
            "{case}: logit {id} differs by {error:.8e} (CPU {cpu}, CUDA {cuda})"
        );
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU"]
fn cuda_lfm3_matches_scalar_for_f32_and_q8_stateful_paths() {
    // The tiny checkpoint has a two-token attention window and a three-tap
    // convolution. The split positions also exercise nonaligned appends.
    let prefix = b"ABCADEFBACDEAFBCADBEACDFBECD".map(u32::from);
    for encoding in [Encoding::F32, Encoding::Q8] {
        let file = FileFixture::write(&common::lfm3::checkpoint(encoding, [0, 2, 2]).bytes());
        let cpu = Model::load_on(file.path(), Device::Cpu(CpuKernel::Scalar)).unwrap();
        let gpu = Model::load_on(file.path(), Device::cuda(0)).unwrap();
        let mut cpu_steps = cpu.session(32).unwrap();
        let mut gpu_steps = gpu.session(32).unwrap();
        let mut cpu_split = cpu.session(32).unwrap();
        let mut gpu_split = gpu.session(32).unwrap();
        let mut gpu_full = gpu.session(32).unwrap();
        let mut step_scores = Vec::new();
        for (position, &id) in prefix.iter().enumerate() {
            let reference = cpu_steps.step(id).unwrap();
            let actual = gpu_steps.step(id).unwrap();
            compare(reference, actual, &format!("{encoding:?} step {position}"));
            step_scores.push(reference.to_vec());
        }

        let mut start = 0;
        for end in [1, 5, 14, 22, 25, prefix.len()] {
            let reference = cpu_split.prefill(&prefix[start..end]).unwrap();
            let actual = gpu_split.prefill(&prefix[start..end]).unwrap();
            compare(reference, actual, &format!("{encoding:?} split {end}"));
            compare(
                &step_scores[end - 1],
                actual,
                &format!("{encoding:?} step/split {end}"),
            );
            start = end;
        }
        let full = gpu_full.prefill(&prefix).unwrap();
        compare(
            &step_scores[prefix.len() - 1],
            full,
            &format!("{encoding:?} full"),
        );

        for (label, session) in [
            ("steps", &mut gpu_steps),
            ("split", &mut gpu_split),
            ("full", &mut gpu_full),
        ] {
            let actual = session.step(u32::from(b'A')).unwrap();
            let mut reference = cpu.session(32).unwrap();
            reference.prefill(&prefix).unwrap();
            compare(reference.step(u32::from(b'A')).unwrap(), actual, label);
        }
        let cpu_ids = cpu.generate_ids(&prefix[..5], 4, 9, |_| {}).unwrap().tokens;
        let gpu_ids = gpu.generate_ids(&prefix[..5], 4, 9, |_| {}).unwrap().tokens;
        assert_eq!(gpu_ids, cpu_ids, "{encoding:?}: generated IDs");
        // A recycled device workspace and its decode graph must not retain
        // visible history, even when the new prompt has the same length.
        for prompt in [&prefix[6..11], &prefix[..5]] {
            let expected = cpu.generate_ids(prompt, 4, 9, |_| {}).unwrap().tokens;
            let actual = gpu.generate_ids(prompt, 4, 9, |_| {}).unwrap().tokens;
            assert_eq!(actual, expected, "{encoding:?}: recycled generation");
        }
        let mut reused = gpu.session(9).unwrap();
        let mut fresh = cpu.session(9).unwrap();
        for &id in &prefix[..8] {
            compare(
                fresh.step(id).unwrap(),
                reused.step(id).unwrap(),
                "recycled graph cursor",
            );
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU"]
fn cuda_rejected_input_preserves_session_and_failed_evaluation_poisoning() {
    let file = FileFixture::write(&common::lfm3::checkpoint(Encoding::Q8, [0, 2, 2]).bytes());
    let gpu = Model::load_on(file.path(), Device::cuda(0)).unwrap();
    let mut session = gpu.session(3).unwrap();
    assert!(session.prefill(&[65, VOCAB as u32]).is_err());
    assert!(session.prefill(&[65, 66, 67, 68]).is_err());
    let actual = session.prefill(&[65, 66]).unwrap();
    let cpu = Model::load(file.path()).unwrap();
    compare(
        cpu.session(3).unwrap().prefill(&[65, 66]).unwrap(),
        actual,
        "after rejected input",
    );
    compare(
        cpu.session(3).unwrap().prefill(&[65, 66, 67]).unwrap(),
        session.step(67).unwrap(),
        "after rejected capacity",
    );
    assert!(session.step(65).is_err());

    let mut damaged = common::lfm3::checkpoint(Encoding::F32, [0, 2, 2]);
    let embedding = damaged
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == "token_embd.weight")
        .unwrap();
    let offset = usize::from(b'A') * embedding.shape[0] as usize * 4;
    embedding.bytes[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let damaged_file = FileFixture::write(&damaged.bytes());
    let damaged_gpu = Model::load_on(damaged_file.path(), Device::cuda(0)).unwrap();
    assert!(
        damaged_gpu
            .generate_ids(&[65, 66], 1, 4, |_| {})
            .unwrap_err()
            .to_string()
            .contains("non-finite")
    );
    let mut damaged_session = damaged_gpu.session(4).unwrap();
    assert!(
        damaged_session
            .prefill(&[65, 66])
            .unwrap_err()
            .to_string()
            .contains("non-finite")
    );
    assert!(
        damaged_session
            .step(67)
            .unwrap_err()
            .to_string()
            .contains("cannot be reused")
    );
}

#[test]
fn cuda_rejects_unknown_architecture_before_opening_a_device() {
    let mut checkpoint = Checkpoint::new(Encoding::Q8, None);
    checkpoint.set_architecture("unverified_test_architecture");
    let file = FileFixture::write(&checkpoint.bytes());
    let error = Model::load_on(file.path(), Device::cuda(0)).err().unwrap();
    assert!(error.to_string().contains("architecture"));
    let output = inference()
        .arg("run")
        .arg(file.path())
        .args(["A", "--device", "cuda", "--max-new-tokens", "1"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("architecture"));
}
