//! Sealed, test-only P2 decode after one real cold prefill per lane.

use super::*;
use crate::arch::{Forward, Network};
use crate::{CpuConfig, CpuKernel};
use std::{
    fs,
    time::{Duration, Instant},
};

struct Lane {
    prefix: Vec<u32>,
    tail: Vec<u32>,
}

fn sealed_inputs() -> [Lane; 2] {
    let path = std::env::var("INFERENCE_LFM_PAIR_INPUTS").expect("sealed CPU pair inputs");
    let text = fs::read_to_string(path).unwrap();
    let rows = text.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 2);
    let mut lanes = Vec::new();
    for (row, name) in rows.into_iter().zip(["lfm-a", "lfm-b"]) {
        let fields = row.split('\t').collect::<Vec<_>>();
        assert_eq!(fields.len(), 4);
        assert_eq!(fields[0], name);
        assert_eq!(fields[1], "16384");
        let ids = |field: &str| {
            field
                .split(' ')
                .map(str::parse::<u32>)
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap()
        };
        lanes.push(Lane {
            prefix: ids(fields[2]),
            tail: ids(fields[3]),
        });
    }
    let [a, b]: [Lane; 2] = lanes.try_into().ok().unwrap();
    assert_eq!((a.prefix.len(), a.tail.len()), (16_320, 64));
    assert_eq!((b.prefix.len(), b.tail.len()), (16_319, 64));
    assert_ne!(&a.prefix[..b.prefix.len()], b.prefix.as_slice());
    [a, b]
}

fn reset_from(model: &Model, source: &Session<'_>, target: &mut Session<'_>) {
    let Network::Cpu(net) = &model.network else {
        panic!("expected hybrid CPU model")
    };
    let (Forward::Cpu(_, source_work), Forward::Cpu(_, target_work)) =
        (&source.forward, &mut target.forward)
    else {
        panic!("expected hybrid CPU sessions")
    };
    net.clone_cpu_state(
        source_work.as_deref().expect("live workspace"),
        target_work.as_deref_mut().expect("live workspace"),
    )
    .unwrap();
    target.position = source.position;
    target.logits.copy_from_slice(&source.logits);
    target.failed = source.failed;
}

type StepLogits = [Vec<u32>; 2];

fn record(scores: [&[f32]; 2], ids: &mut [Vec<u32>; 2], logits: &mut Vec<StepLogits>) {
    for lane in 0..2 {
        ids[lane].push(argmax(scores[lane]));
    }
    logits.push(scores.map(|row| row.iter().map(|value| value.to_bits()).collect()));
}

fn decode(
    model: &Model,
    sessions: [&mut Session<'_>; 2],
    inputs: &[Lane; 2],
    paired: bool,
) -> (Duration, [Vec<u32>; 2], Vec<StepLogits>) {
    let [a, b] = sessions;
    let mut elapsed = Duration::ZERO;
    let mut ids = [Vec::with_capacity(64), Vec::with_capacity(64)];
    let mut logits = Vec::with_capacity(64);
    for step in 0..64 {
        let tokens = [inputs[0].tail[step], inputs[1].tail[step]];
        if paired {
            let mut pair = [
                DecodeStep::new(&mut *a, tokens[0], DecodeMode::Logits),
                DecodeStep::new(&mut *b, tokens[1], DecodeMode::Logits),
            ];
            let start = Instant::now();
            model.decode_batch(&mut pair).unwrap();
            elapsed += start.elapsed();
            record(
                [pair[0].scores().unwrap(), pair[1].scores().unwrap()],
                &mut ids,
                &mut logits,
            );
        } else {
            let start = Instant::now();
            let first = a.step(tokens[0]).unwrap();
            let second = b.step(tokens[1]).unwrap();
            elapsed += start.elapsed();
            record([first, second], &mut ids, &mut logits);
        }
    }
    (elapsed, ids, logits)
}

fn memory_bound(model: &Model, model_bytes: u64) {
    let mib = 1_u64 << 20;
    let sessions = model.session_memory(16_384).unwrap().host as u64;
    let shared = model.shared_memory(16_384, 2).unwrap().host as u64;
    let captured = 2_u64 * 64 * 2 * model.tokenizer().vocab_size() as u64 * 4;
    let total = 4 * sessions + shared + 2 * model_bytes + captured;
    assert!(
        total <= 13_824 * mib,
        "CPU P2 long reservation exceeds 13.5 GiB"
    );
    eprintln!("cpu_pair_long_bound_bytes={total}");
}

#[test]
#[ignore = "requires sealed hybrid raw IDs and exclusive monitored CPU slot"]
fn trained_cpu_pair_16k_full_logits_and_decode_abba() {
    let path = std::env::var("INFERENCE_LFM_GGUF").expect("pinned hybrid GGUF");
    let model_bytes = fs::metadata(&path).unwrap().len();
    let inputs = sealed_inputs();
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
    memory_bound(&model, model_bytes);
    let mut source_a = model.session(16_384).unwrap();
    let mut source_b = model.session(16_384).unwrap();
    let started = Instant::now();
    source_a.prefill(&inputs[0].prefix).unwrap();
    eprintln!("cpu_pair_long_cold_a_us={}", started.elapsed().as_micros());
    let started = Instant::now();
    source_b.prefill(&inputs[1].prefix).unwrap();
    eprintln!("cpu_pair_long_cold_b_us={}", started.elapsed().as_micros());
    let mut work_a = model.session(16_384).unwrap();
    let mut work_b = model.session(16_384).unwrap();
    let mut baseline: Option<([Vec<u32>; 2], Vec<StepLogits>)> = None;
    for (run, paired) in [false, true, true, false].into_iter().enumerate() {
        reset_from(&model, &source_a, &mut work_a);
        reset_from(&model, &source_b, &mut work_b);
        let (elapsed, ids, logits) = decode(&model, [&mut work_a, &mut work_b], &inputs, paired);
        assert_eq!((work_a.position(), work_b.position()), (16_384, 16_383));
        if let Some((expected_ids, expected_logits)) = &baseline {
            assert_eq!(&ids, expected_ids, "output IDs differ in run {run}");
            for (step, (actual, expected)) in logits.iter().zip(expected_logits).enumerate() {
                for lane in 0..2 {
                    assert!(
                        actual[lane] == expected[lane],
                        "full logits differ in run {run}, step {step}, lane {lane}"
                    );
                }
            }
        } else {
            eprintln!("cpu_pair_long_ids_a={:?}", ids[0]);
            eprintln!("cpu_pair_long_ids_b={:?}", ids[1]);
            baseline = Some((ids, logits));
        }
        eprintln!(
            "cpu_pair_long_abba run={run} paired={paired} decode_us={}",
            elapsed.as_micros()
        );
    }
    let position = work_a.position();
    assert!(work_a.step(inputs[0].tail[0]).is_err());
    assert_eq!(work_a.position(), position);
    work_b.step(inputs[1].tail[0]).unwrap();
    assert_eq!(work_b.position(), 16_384);
    assert!(work_b.step(inputs[1].tail[1]).is_err());
    assert_eq!(work_b.position(), 16_384);
}
