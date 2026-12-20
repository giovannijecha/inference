//! Opt-in CUDA gates over the generated hybrid checkpoints.

use super::{Checkpoint, Encoding, FileFixture, VOCAB, common};
use inference_engine::{CpuKernel, CudaCompute, Device, Model};

const MAX_LOGIT_ERROR: f32 = 3e-5;
const MAX_BALANCED_LOGIT_ERROR: f32 = 2.5e-1;

#[test]
#[ignore = "requires an explicitly selected CUDA GPU"]
fn cuda_balanced_sessions_keep_causal_state_across_tiles_and_reuse() {
    let file = FileFixture::write(&common::hybrid::checkpoint(Encoding::Q8, [0, 2, 2]).bytes());
    let gpu = Model::load_on(
        file.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::Balanced,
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
            && (x - y).abs() <= MAX_BALANCED_LOGIT_ERROR));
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
fn cuda_balanced_repeated_prefill_shapes_advance_current_session() {
    let mut checkpoint = common::hybrid::checkpoint(Encoding::Q8, [0, 2, 2]);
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
            compute: CudaCompute::Balanced,
        },
    )
    .unwrap();
    let compare = |a: &[f32], b: &[f32]| {
        assert_eq!(winner(a), winner(b));
        assert!(a.iter().zip(b).all(|(&x, &y)| x.is_finite()
            && y.is_finite()
            && (x - y).abs() <= MAX_BALANCED_LOGIT_ERROR));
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
fn cuda_balanced_long_context_replays_prefill_and_decode_graphs_after_recycling() {
    let mut checkpoint = common::hybrid::checkpoint(Encoding::Q8, [0, 2, 2]);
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
            compute: CudaCompute::Balanced,
        },
    )
    .unwrap();
    let prefix: Vec<_> = (0..4096)
        .map(|index| u32::from(b'A' + ((index * 5 + index / 7) % 7) as u8))
        .collect();
    let compare_balanced = |reference: &[f32], actual: &[f32], position: usize| {
        assert_eq!(reference.len(), VOCAB);
        assert_eq!(actual.len(), VOCAB);
        let ref_best = winner(reference);
        let act_best = winner(actual);
        assert!(
            reference[ref_best] - reference[act_best] <= 2.0 * MAX_BALANCED_LOGIT_ERROR,
            "token {position}: winner {act_best} far below scalar winner {ref_best} ({} vs {})",
            reference[act_best],
            reference[ref_best]
        );
        for (id, (&expected, &observed)) in reference.iter().zip(actual).enumerate() {
            assert!(
                expected.is_finite() && observed.is_finite(),
                "token {position}: non-finite logit {id}"
            );
            let error = (expected - observed).abs();
            assert!(
                error <= MAX_BALANCED_LOGIT_ERROR,
                "token {position}, logit {id}: error {error:.8e}"
            );
        }
    };

    let mut reference = cpu.session(4096).unwrap();
    let mut actual = gpu.session(4096).unwrap();
    let mut start = 0;
    // Exercise repeated 256-token prefill tiles on both sides of 1024 and 2048.
    for end in (256..=3840).step_by(256) {
        compare_balanced(
            reference.prefill(&prefix[start..end]).unwrap(),
            actual.prefill(&prefix[start..end]).unwrap(),
            end,
        );
        start = end;
    }
    compare_balanced(
        reference.prefill(&prefix[start..4093]).unwrap(),
        actual.prefill(&prefix[start..4093]).unwrap(),
        4093,
    );
    // First decode captures; the next two replay at the final live positions.
    for (position, &token) in prefix.iter().enumerate().skip(4093) {
        compare_balanced(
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
    compare_balanced(
        fresh.prefill(&prefix[64..97]).unwrap(),
        recycled.prefill(&prefix[64..97]).unwrap(),
        33,
    );
    compare_balanced(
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
fn cuda_hybrid_matches_scalar_for_f32_and_q8_stateful_paths() {
    // The tiny checkpoint has a two-token attention window and a three-tap
    // convolution. The split positions also exercise nonaligned appends.
    let prefix = b"ABCADEFBACDEAFBCADBEACDFBECD".map(u32::from);
    for encoding in [Encoding::F32, Encoding::Q8] {
        let file = FileFixture::write(&common::hybrid::checkpoint(encoding, [0, 2, 2]).bytes());
        let cpu = Model::load_on(file.path(), Device::Cpu(CpuKernel::Scalar)).unwrap();
        let gpu = Model::load_on(
            file.path(),
            Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::F32,
            },
        )
        .unwrap();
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
    let file = FileFixture::write(&common::hybrid::checkpoint(Encoding::Q8, [0, 2, 2]).bytes());
    let gpu = Model::load_on(
        file.path(),
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::F32,
        },
    )
    .unwrap();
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

    let mut damaged = common::hybrid::checkpoint(Encoding::F32, [0, 2, 2]);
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
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU"]
fn b4_lfm3_shorter_ram_plus_corrupt_longer_ssd_matches_cold_control() {
    use inference_engine::LoadOptions;
    use std::{
        fs::{self, OpenOptions},
        io::{Read, Seek, SeekFrom, Write},
        time::{SystemTime, UNIX_EPOCH},
    };

    let mut ckpt = common::hybrid::checkpoint(Encoding::Q8, [0, 2, 2]);
    let (_, val) = ckpt
        .metadata
        .iter_mut()
        .find(|(k, _)| k == "lfm3.context_length")
        .unwrap();
    let mut enc = 4_u32.to_le_bytes().to_vec();
    enc.extend_from_slice(&1536_u32.to_le_bytes());
    *val = enc;
    let file = FileFixture::write(&ckpt.bytes());

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let cache_dir = std::env::temp_dir().join(format!(
        "inference-r6b1-lfm3-b4-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&cache_dir).unwrap();

    let dev = Device::Cuda {
        ordinal: 0,
        compute: CudaCompute::Balanced,
    };
    let prompt: Vec<u32> = (0..1056).map(|i| 65 + (i % 16) as u32).collect();

    let cold_model = Model::load_on_configured(
        file.path(),
        dev,
        LoadOptions {
            context: Some(1536),
            disk_cache_mib: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    let mut cold_s = cold_model.session(1536).unwrap();
    let cold_logits = cold_s.prefill(&prompt).unwrap().to_vec();
    drop(cold_s);
    drop(cold_model);

    // Persist 1040-token SSD entry (`65 * 16` blocks).
    let writer = Model::load_on_configured(
        file.path(),
        dev,
        LoadOptions {
            context: Some(1536),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    let mut ws = writer.session(1536).unwrap();
    let _ = ws.prefill(&prompt[..1040]).unwrap();
    ws.save_prefix(&prompt[..1040]).unwrap();
    drop(ws);
    drop(writer);

    // Reload with empty RAM + 1040-token SSD entry, populate shorter 1024-token RAM cache only.
    let model = Model::load_on_configured(
        file.path(),
        dev,
        LoadOptions {
            context: Some(1536),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_ram = model.session(1536).unwrap();
    let _ = s_ram.prefill(&prompt[..1024]).unwrap();
    // 1024 tokens saved to RAM (disk cache already has 1040 entry; corrupt the 1040 file below).
    s_ram.save_prefix(&prompt[..1024]).unwrap();
    drop(s_ram);

    // Corrupt ALL `.infcache` files' last byte so longer SSD restore fails post-mutation.
    for entry in fs::read_dir(&cache_dir).unwrap().flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("infcache") {
            let mut f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
            let len = f.metadata().unwrap().len();
            f.seek(SeekFrom::Start(len - 1)).unwrap();
            let mut b = [0u8; 1];
            f.read_exact(&mut b).unwrap();
            b[0] ^= 0xff;
            f.seek(SeekFrom::Start(len - 1)).unwrap();
            f.write_all(&b).unwrap();
        }
    }

    let mut s_test = model.session(1536).unwrap();
    let hit = s_test.prefill_cached(&prompt).unwrap();
    assert_eq!(hit, 1024);
    let got_logits = s_test.prefill(&prompt[hit..]).unwrap().to_vec();
    let max_diff = cold_logits
        .iter()
        .zip(&got_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    drop(s_test);
    drop(model);
    let _ = fs::remove_dir_all(&cache_dir);
    assert_eq!(winner(&got_logits), winner(&cold_logits));
    assert!(
        max_diff <= 1e-4,
        "LFM3 continuation diverged after failed longer SSD restore: max_diff={max_diff}"
    );
}
