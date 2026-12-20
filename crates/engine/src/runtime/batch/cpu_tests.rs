use super::*;
use crate::{
    CpuConfig, CpuKernel,
    test_support::{Encoding, FileFixture, hybrid},
};
use std::cell::Cell;

thread_local! {
    static FAIL_AFTER_EVALUATION: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn fail_after_evaluation<T>(result: Result<T>) -> Result<T> {
    if FAIL_AFTER_EVALUATION.replace(false) {
        result.and_then(|_| Err(Error::Device("injected CPU pair completion failure".into())))
    } else {
        result
    }
}

fn packed_model() -> Option<(FileFixture, Model)> {
    if !CpuKernel::Avx2Packed.is_available() {
        return None;
    }
    let file = FileFixture::write(&hybrid::checkpoint(Encoding::Q8, [0, 2, 2]).bytes());
    let model = Model::load_with_kernel(file.path(), CpuKernel::Avx2Packed).unwrap();
    Some((file, model))
}

#[test]
fn cpu_pair_keeps_independent_positions_states_and_every_logit_bit() {
    let Some((_file, model)) = packed_model() else {
        return;
    };
    assert_eq!(model.max_decode_batch(), 2);
    let mut a = model.session(16).unwrap();
    let mut b = model.session(16).unwrap();
    let mut a_ref = model.session(16).unwrap();
    let mut b_ref = model.session(16).unwrap();
    for session in [&mut a, &mut a_ref] {
        session.retain(&[1, 2]).unwrap();
    }
    for session in [&mut b, &mut b_ref] {
        session.retain(&[3, 4, 5, 6]).unwrap();
    }
    {
        let mut pair = [
            DecodeStep::new(&mut a, 7, DecodeMode::Logits),
            DecodeStep::new(&mut b, 8, DecodeMode::Logits),
        ];
        model.decode_batch(&mut pair).unwrap();
        let expected = [a_ref.step(7).unwrap(), b_ref.step(8).unwrap()];
        for (lane, reference) in pair.iter().zip(expected) {
            assert_eq!(
                lane.scores()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    {
        let mut pair = [
            DecodeStep::new(&mut a, 9, DecodeMode::Greedy),
            DecodeStep::new(&mut b, 10, DecodeMode::Logits),
        ];
        model.decode_batch(&mut pair).unwrap();
        assert_eq!(pair[0].selected(), Some(argmax(a_ref.step(9).unwrap())));
        assert_eq!(
            pair[1]
                .scores()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            b_ref
                .step(10)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
    assert_eq!((a.position(), b.position()), (4, 6));
    for (actual, reference) in [(&mut a, &mut a_ref), (&mut b, &mut b_ref)] {
        assert_eq!(
            actual
                .step(11)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            reference
                .step(11)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn cpu_pair_prevalidation_preserves_both_and_execution_failure_invalidates_both() {
    let Some((_file, model)) = packed_model() else {
        return;
    };
    let mut a = model.session(16).unwrap();
    let mut b = model.session(16).unwrap();
    let mut peer = model.session(16).unwrap();
    let mut reference = model.session(16).unwrap();
    {
        let mut pair = [
            DecodeStep::new(&mut a, 1, DecodeMode::Logits),
            DecodeStep::new(&mut b, 999, DecodeMode::Greedy),
        ];
        assert!(model.decode_batch(&mut pair).is_err());
        assert!(pair.iter().all(|lane| lane.scores().is_none()));
    }
    assert_eq!((a.position(), b.position()), (0, 0));
    {
        let mut pair = [
            DecodeStep::new(&mut a, 1, DecodeMode::Greedy),
            DecodeStep::new(&mut b, 2, DecodeMode::Logits),
        ];
        FAIL_AFTER_EVALUATION.set(true);
        assert!(model.decode_batch(&mut pair).is_err());
        assert!(
            pair.iter()
                .all(|lane| lane.selected().is_none() && lane.scores().is_none())
        );
    }
    assert_eq!((a.position(), b.position()), (0, 0));
    assert!(a.step(3).is_err());
    assert!(b.step(4).is_err());
    assert_eq!(peer.step(5).unwrap(), reference.step(5).unwrap());
}

#[test]
fn unsupported_cpu_kernel_keeps_single_lane_limit() {
    let file = FileFixture::write(&hybrid::checkpoint(Encoding::Q8, [0, 2, 2]).bytes());
    let model = Model::load_with_kernel(file.path(), CpuKernel::Scalar).unwrap();
    assert_eq!(model.max_decode_batch(), 1);
    let mut a = model.session(8).unwrap();
    let mut b = model.session(8).unwrap();
    let mut pair = [
        DecodeStep::new(&mut a, 1, DecodeMode::Logits),
        DecodeStep::new(&mut b, 2, DecodeMode::Logits),
    ];
    assert!(model.decode_batch(&mut pair).is_err());
    assert_eq!((a.position(), b.position()), (0, 0));
}

#[test]
#[ignore = "requires pinned hybrid Q8 GGUF and exclusive CPU slot"]
fn trained_cpu_pair_matches_independent_full_logits() {
    let path = std::env::var("INFERENCE_LFM_GGUF").expect("pinned hybrid GGUF path");
    let model = Model::load_cpu(
        path,
        CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        },
    )
    .unwrap();
    assert_eq!(model.max_decode_batch(), 2);
    let text =
        "Archive entries record maps, locations, and dates for a distant reader.\n".repeat(32);
    let ids = model.tokenizer().encode(&text).unwrap();
    assert!(ids.len() >= 160);
    let mut a = model.session(512).unwrap();
    let mut b = model.session(512).unwrap();
    let mut a_ref = model.session(512).unwrap();
    let mut b_ref = model.session(512).unwrap();
    for session in [&mut a, &mut a_ref] {
        session.prefill(&ids[..32]).unwrap();
    }
    for session in [&mut b, &mut b_ref] {
        session.prefill(&ids[..128]).unwrap();
    }
    for step in 0..8 {
        let tokens = [ids[128 + step], ids[144 + step]];
        let mut pair = [
            DecodeStep::new(&mut a, tokens[0], DecodeMode::Logits),
            DecodeStep::new(&mut b, tokens[1], DecodeMode::Logits),
        ];
        model.decode_batch(&mut pair).unwrap();
        let reference = [
            a_ref.step(tokens[0]).unwrap(),
            b_ref.step(tokens[1]).unwrap(),
        ];
        for (lane, expected) in pair.iter().zip(reference) {
            assert_eq!(
                lane.scores()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    assert_eq!((a.position(), b.position()), (40, 136));
}

#[test]
#[ignore = "requires pinned hybrid Q8 GGUF and exclusive CPU slot"]
fn trained_cpu_pair_decode_abba() {
    let path = std::env::var("INFERENCE_LFM_GGUF").expect("pinned hybrid GGUF path");
    let model = Model::load_cpu(
        path,
        CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        },
    )
    .unwrap();
    let text =
        "Archive entries record maps, locations, and dates for a distant reader.\n".repeat(32);
    let ids = model.tokenizer().encode(&text).unwrap();
    assert!(ids.len() >= 160);
    let mut baseline: Option<[Vec<u32>; 2]> = None;
    for (run, paired) in [false, true, true, false].into_iter().enumerate() {
        let mut a = model.session(512).unwrap();
        let mut b = model.session(512).unwrap();
        a.prefill(&ids[..32]).unwrap();
        b.prefill(&ids[..128]).unwrap();
        let started = std::time::Instant::now();
        for step in 0..8 {
            let tokens = [ids[128 + step], ids[144 + step]];
            if paired {
                let mut lanes = [
                    DecodeStep::new(&mut a, tokens[0], DecodeMode::Logits),
                    DecodeStep::new(&mut b, tokens[1], DecodeMode::Logits),
                ];
                model.decode_batch(&mut lanes).unwrap();
            } else {
                a.step(tokens[0]).unwrap();
                b.step(tokens[1]).unwrap();
            }
        }
        let micros = started.elapsed().as_micros();
        let bits = [
            a.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ];
        if let Some(expected) = &baseline {
            assert_eq!(&bits, expected);
        } else {
            baseline = Some(bits);
        }
        eprintln!("cpu_pair_abba run={run} paired={paired} decode_us={micros}");
    }
}
