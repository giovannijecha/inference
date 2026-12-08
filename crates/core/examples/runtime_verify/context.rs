use std::{path::Path, time::Instant};

use inference_core::{CpuKernel, Device, Model, Session, Tokenizer};

use super::{Profile, VerifyResult, milliseconds, require};

const CONTEXT: usize = 4096;
const CHECKPOINTS: &[usize] = &[
    1, 128, 512, 1023, 1024, 1025, 2047, 2048, 2049, 3072, 4095, 4096,
];

struct Snapshot {
    position: usize,
    logits: Vec<f32>,
    fingerprint: u64,
    winner: u32,
}

fn tokens(tokenizer: &Tokenizer) -> VerifyResult<Vec<u32>> {
    let mut ids = Vec::with_capacity(CONTEXT);
    let mut index = 0;
    while ids.len() < CONTEXT {
        let text = format!(
            "Section {index:04}: città, café, 東京, Δ, 3.14159; brackets [] {{}}; lines\nnext line {index}.\n"
        );
        ids.extend(tokenizer.encode(&text)?);
        index += 1;
    }
    ids.truncate(CONTEXT);
    require(
        ids.len() == CONTEXT,
        "failed to populate exactly 4096 tokens",
    )?;
    Ok(ids)
}

fn fingerprint(logits: &[f32]) -> u64 {
    logits
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

fn winner(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate().skip(1) {
        if *value > logits[best] {
            best = index;
        }
    }
    best as u32
}

fn capture(session: &mut Session<'_>, ids: &[u32]) -> VerifyResult<Vec<Snapshot>> {
    let mut snapshots = Vec::with_capacity(CHECKPOINTS.len());
    for &target in CHECKPOINTS {
        while session.position() + 1 < target {
            let start = session.position();
            let count = (target - start - 1).min(96);
            session.prefill(&ids[start..start + count])?;
        }
        let last = session.position();
        let logits = session.step(ids[last])?.to_vec();
        require(
            session.position() == target,
            "mixed prefill/step lost the target position",
        )?;
        snapshots.push(Snapshot {
            position: target,
            fingerprint: fingerprint(&logits),
            winner: winner(&logits),
            logits,
        });
    }
    require(
        session.position() == CONTEXT && session.remaining() == 0,
        "context was not fully populated",
    )?;
    let before = session.position();
    require(
        session.step(ids[0]).is_err(),
        "append after 4096 tokens was accepted",
    )?;
    require(
        session.position() == before,
        "rejected append advanced the session",
    )?;
    Ok(snapshots)
}

fn run_profile(path: &Path, profile: &Profile, ids: &[u32]) -> VerifyResult<Vec<Snapshot>> {
    let load_start = Instant::now();
    let model = profile.load(path)?;
    let load_ms = milliseconds(load_start.elapsed());
    run_loaded(model, profile, ids, load_ms)
}

fn run_loaded(
    model: Model,
    profile: &Profile,
    ids: &[u32],
    load_ms: f64,
) -> VerifyResult<Vec<Snapshot>> {
    require(
        model.supports_chat(),
        "checkpoint has no recognized pinned chat template",
    )?;
    require(
        model.tokenizer().vocab_size() == 128_000,
        "expected pinned 128000-token LFM3 vocabulary",
    )?;
    require(
        model.context_limit() >= CONTEXT,
        "verified context is below the pinned 4096-token regression",
    )?;
    require(
        model.session(model.context_limit() + 1).is_err(),
        "capacity above the verified limit was accepted",
    )?;
    let mut session = model.session(CONTEXT)?;
    let start = Instant::now();
    let snapshots = capture(&mut session, ids)?;
    let evaluation_ms = milliseconds(start.elapsed());
    println!(
        "profile={} load_ms={load_ms:.1} 4096_evaluation_ms={evaluation_ms:.1}",
        profile.name
    );
    for snapshot in &snapshots {
        println!(
            "  position={} winner={} fingerprint={:016x}",
            snapshot.position, snapshot.winner, snapshot.fingerprint
        );
    }
    if let Some(memory) = model.device_memory()? {
        println!(
            "  device_memory allocated={} peak={} free={} total={}",
            memory.allocated, memory.peak_allocated, memory.free, memory.total
        );
    }
    Ok(snapshots)
}

fn compare(reference: &[Snapshot], actual: &[Snapshot], profile: &Profile) -> VerifyResult<()> {
    require(reference.len() == actual.len(), "checkpoint count differs")?;
    let mut worst = (0.0_f32, 0_usize, 0_usize);
    for (expected, observed) in reference.iter().zip(actual) {
        require(
            expected.position == observed.position,
            "checkpoint positions differ",
        )?;
        require(
            expected.logits.len() == observed.logits.len(),
            "logit vector lengths differ",
        )?;
        require(
            expected.winner == observed.winner,
            format!("greedy winner differs at position {}", expected.position),
        )?;
        for (index, (&left, &right)) in expected.logits.iter().zip(&observed.logits).enumerate() {
            if profile.tolerance.is_none() {
                if left.to_bits() != right.to_bits() {
                    return Err(std::io::Error::other(format!(
                        "packed CPU logit differs at position {}, ID {index}",
                        expected.position
                    ))
                    .into());
                }
            } else {
                let error = (left - right).abs();
                if error > worst.0 {
                    worst = (error, expected.position, index);
                }
            }
        }
        if profile.tolerance.is_none() {
            require(
                expected.fingerprint == observed.fingerprint,
                "packed CPU logit fingerprint differs",
            )?;
        }
    }
    if let Some(limit) = profile.tolerance {
        require(
            worst.0 <= limit,
            format!(
                "{} maximum absolute logit error {:.6} exceeds {:.6} at position {}, ID {}",
                profile.name, worst.0, limit, worst.1, worst.2
            ),
        )?;
        println!(
            "profile={} max_abs={:.6} limit={:.6} at_position={} id={} winners=exact",
            profile.name, worst.0, limit, worst.1, worst.2
        );
    } else {
        println!(
            "profile={} logits=bitwise_equal winners=exact",
            profile.name
        );
    }
    Ok(())
}

fn print_input(ids: &[u32]) {
    println!(
        "populated_tokens={} input_fingerprint={:016x}",
        ids.len(),
        ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            })
    );
}

/// This mode emits receipts; the caller must compare them with the fixed
/// previous platform/profile receipts. It does not claim a fresh oracle.
pub(super) fn fingerprints(path: &Path, profiles: &[Profile]) -> VerifyResult<()> {
    let ids = tokens(&Tokenizer::from_gguf(path)?)?;
    print_input(&ids);
    for profile in profiles {
        run_profile(path, profile, &ids)?;
    }
    Ok(())
}

pub(super) fn run(path: &Path, profiles: &[Profile]) -> VerifyResult<()> {
    let oracle = Profile {
        name: "scalar".to_owned(),
        device: Device::Cpu(CpuKernel::Scalar),
        tolerance: None,
        threads: 1,
        affinity: None,
        gpu_layers: None,
    };
    let load_start = Instant::now();
    let model = Model::load_on(path, oracle.device)?;
    let load_ms = milliseconds(load_start.elapsed());
    require(
        model.supports_chat(),
        "checkpoint has no recognized pinned chat template",
    )?;
    require(
        model.context_limit() == CONTEXT,
        "expected pinned 4096-token context limit",
    )?;
    let ids = tokens(model.tokenizer())?;
    print_input(&ids);
    let reference = run_loaded(model, &oracle, &ids, load_ms)?;
    for profile in profiles {
        let actual = run_profile(path, profile, &ids)?;
        compare(&reference, &actual, profile)?;
    }
    Ok(())
}
