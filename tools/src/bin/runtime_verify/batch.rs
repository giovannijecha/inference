//! Trained-checkpoint verification and timing for independent CUDA decode lanes.

#[path = "batch/bench.rs"]
mod bench;
#[path = "batch/conversation.rs"]
mod conversation;
#[path = "batch/verify.rs"]
mod verify;

use std::{path::Path, time::Instant};

use inference_engine::{Device, Model, Tokenizer};

use super::{Profile, VerifyResult, milliseconds, require};

const OUTPUT_IDS: usize = 64;

#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    capacity: usize,
    positions: [usize; 2],
}

const SHAPES: [Shape; 2] = [
    Shape {
        name: "short",
        capacity: 512,
        positions: [128, 384],
    },
    Shape {
        name: "long",
        capacity: 4096,
        positions: [3072, 4032],
    },
];

const SINGLE_SHAPES: [Shape; 4] = [
    Shape {
        name: "short-128",
        capacity: 512,
        positions: [128, 128],
    },
    Shape {
        name: "short-384",
        capacity: 512,
        positions: [384, 384],
    },
    Shape {
        name: "long-3072",
        capacity: 4096,
        positions: [3072, 3072],
    },
    Shape {
        name: "long-4032",
        capacity: 4096,
        positions: [4032, 4032],
    },
];

fn input(tokenizer: &Tokenizer, target: usize, lane: usize) -> VerifyResult<Vec<u32>> {
    let mut ids = Vec::with_capacity(target);
    let mut section = 0;
    while ids.len() < target {
        let text = format!(
            "Lane {lane}, section {section:04}: observations about local models, \
             blue skies, careful arithmetic, and a distinct sequence of words.\n"
        );
        ids.extend(tokenizer.encode(&text)?);
        section += 1;
    }
    ids.truncate(target);
    Ok(ids)
}

fn inputs(model: &Model, shape: Shape, count: usize) -> VerifyResult<Vec<Vec<u32>>> {
    (0..count)
        .map(|lane| input(model.tokenizer(), shape.positions[lane % 2], lane))
        .collect()
}

fn winner(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, &value) in logits.iter().enumerate().skip(1) {
        if value > logits[best] {
            best = index;
        }
    }
    best as u32
}

fn fingerprint(ids: &[u32]) -> u64 {
    ids.iter()
        .flat_map(|id| id.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// Verify full-logit, ID, graph-reuse and conversation semantics, then time
/// warmed sequential and cohort decode on the same loaded checkpoint.
pub(super) fn run(
    path: &Path,
    profile: Profile,
    repetitions: usize,
    warmups: usize,
    reverse: bool,
) -> VerifyResult<()> {
    require(
        matches!(profile.device, Device::Cuda { .. }),
        "batch mode requires CUDA",
    )?;
    require(
        repetitions > 0 && repetitions <= 32,
        "batch repetitions must be 1..=32",
    )?;
    require(warmups <= 32, "batch warmups must be <=32")?;
    let load_start = Instant::now();
    let model = profile.load(path)?;
    println!(
        "batch profile={} load_ms={:.1} raw_fixed_budget_ids={} repetitions={} warmups={} first_order={}",
        profile.name,
        milliseconds(load_start.elapsed()),
        OUTPUT_IDS,
        repetitions,
        warmups,
        if reverse {
            "cohort,serial"
        } else {
            "serial,cohort"
        }
    );
    require(
        model.context_limit() >= 4096,
        "verified context is below the 4096-token batch regression",
    )?;
    require(
        model.session(model.context_limit() + 1).is_err(),
        "capacity above the verified limit was accepted",
    )?;
    require(
        model.tokenizer().vocab_size() == 128_000,
        "expected pinned 128000-token vocabulary",
    )?;
    require(
        model.max_decode_batch() == 8,
        "CUDA cohort width differs from expected eight",
    )?;
    verify::run(&model, profile.tolerance.expect("CUDA logit tolerance"))?;
    conversation::run(&model)?;
    bench::run(&model, repetitions, warmups, reverse)
}
