//! Fixed trained-checkpoint positions beyond the previous 4,096-token gate.

use std::{
    fs::OpenOptions,
    io::{Cursor, Read, Write},
    path::Path,
    time::Instant,
};

use inference_core::{Session, Tokenizer};

use super::{Profile, VerifyResult, milliseconds, require};

struct Capture {
    first: Vec<f32>,
    last: Vec<f32>,
    winners: Vec<u32>,
    peak_device_bytes: Option<usize>,
}

fn ids(tokenizer: &Tokenizer, capacity: usize) -> VerifyResult<Vec<u32>> {
    let mut ids = Vec::with_capacity(capacity);
    let mut record = 0;
    while ids.len() < capacity {
        let line = format!(
            "Archive record {record}: shelf {}, route {}, seal {}; a separate entry follows.\n",
            record % 37,
            record % 11,
            record % 29
        );
        ids.extend(tokenizer.encode(&line)?);
        record += 1;
    }
    ids.truncate(capacity);
    Ok(ids)
}

fn fingerprint(ids: &[u32]) -> u64 {
    ids.iter()
        .flat_map(|id| id.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

fn winner(scores: &[f32]) -> u32 {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map_or(0, |(id, _)| id as u32)
}

fn fill(session: &mut Session<'_>, ids: &[u32]) -> VerifyResult<Capture> {
    let prefix = ids.len() - 64;
    let start = Instant::now();
    session.prefill(&ids[..prefix - 1])?;
    let first = session.step(ids[prefix - 1])?.to_vec();
    let prefill_ms = milliseconds(start.elapsed());
    require(
        first.iter().all(|value| value.is_finite()),
        "non-finite prefix logits",
    )?;
    require(session.position() == prefix, "long prefix position differs")?;
    println!(
        "prefix_anchor_position={} winner={}",
        prefix,
        winner(&first)
    );
    let mut winners = vec![winner(&first)];
    let mut last = Vec::new();
    let tail = Instant::now();
    for &id in &ids[prefix..] {
        let scores = session.step(id)?;
        require(
            scores.iter().all(|value| value.is_finite()),
            "non-finite tail logits",
        )?;
        winners.push(winner(scores));
        last.clear();
        last.extend_from_slice(scores);
    }
    println!(
        "prefill_tokens={prefix} prefill_ms={prefill_ms:.3} forced_full_logit_steps=64 forced_wall_ms={:.3}",
        milliseconds(tail.elapsed())
    );
    require(
        session.position() == ids.len(),
        "long tail did not fill capacity",
    )?;
    require(session.step(ids[0]).is_err(), "limit+1 append was accepted")?;
    require(
        session.position() == ids.len(),
        "rejected append advanced state",
    )?;
    Ok(Capture {
        first,
        last,
        winners,
        peak_device_bytes: None,
    })
}

fn write_capture(
    path: &Path,
    profile: &Profile,
    ids: &[u32],
    capture: &Capture,
) -> VerifyResult<()> {
    std::fs::create_dir_all(path)?;
    let name: String = profile
        .name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let file = path.join(format!(
        "{}-{name}-{:016x}.bin",
        ids.len(),
        fingerprint(ids)
    ));
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"M04LFM1\0");
    bytes.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&fingerprint(ids).to_le_bytes());
    for row in [&capture.first, &capture.last] {
        bytes.extend_from_slice(&(row.len() as u32).to_le_bytes());
        for &value in row {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    bytes.extend_from_slice(&(capture.winners.len() as u32).to_le_bytes());
    for &id in &capture.winners {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&file)?
        .write_all(&bytes)?;
    println!("anchor_file={}", file.display());
    Ok(())
}

fn read_capture(file: &Path, ids: &[u32]) -> VerifyResult<Capture> {
    let bytes = std::fs::read(file)?;
    let mut input = Cursor::new(bytes.as_slice());
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    require(&magic == b"M04LFM1\0", "long anchor magic differs")?;
    let mut next_u32 = || -> VerifyResult<u32> {
        let mut bytes = [0; 4];
        input.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    };
    require(
        next_u32()? as usize == ids.len(),
        "long anchor capacity differs",
    )?;
    let low = next_u32()? as u64;
    let high = next_u32()? as u64;
    require(
        low | high << 32 == fingerprint(ids),
        "long anchor input differs",
    )?;
    let mut logits = Vec::new();
    for _ in 0..2 {
        let len = next_u32()? as usize;
        require(
            (1..=1_000_000).contains(&len),
            "long anchor vocabulary length",
        )?;
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            row.push(f32::from_bits(next_u32()?));
        }
        logits.push(row);
    }
    let count = next_u32()? as usize;
    require(count == 65, "long anchor winner count differs")?;
    let winners = (0..count)
        .map(|_| next_u32())
        .collect::<VerifyResult<Vec<_>>>()?;
    require(
        input.position() as usize == bytes.len(),
        "long anchor trailing bytes",
    )?;
    Ok(Capture {
        first: logits.remove(0),
        last: logits.remove(0),
        winners,
        peak_device_bytes: None,
    })
}

fn run_profile(
    path: &Path,
    profile: &Profile,
    ids: &[u32],
    output: Option<&Path>,
) -> VerifyResult<Capture> {
    let started = Instant::now();
    let model = profile.load(path)?;
    require(
        model.context_limit() >= ids.len(),
        "profile capacity is below target",
    )?;
    require(
        model.session(model.context_limit() + 1).is_err(),
        "profile accepted a capacity above its verified limit",
    )?;
    let mut session = model.session(ids.len())?;
    let loaded_ms = milliseconds(started.elapsed());
    let evaluated = Instant::now();
    let mut capture = fill(&mut session, ids)?;
    let evaluation_ms = milliseconds(evaluated.elapsed());
    let memory = model.device_memory()?;
    capture.peak_device_bytes = memory.as_ref().map(|memory| memory.peak_allocated);
    if let Some(output) = output {
        write_capture(output, profile, ids, &capture)?;
    }
    println!(
        "profile={} populated={} prefix={} tail=64 load_ms={loaded_ms:.1} evaluation_ms={:.1} peak_device_bytes={:?} first_winner={} last_winner={}",
        profile.name,
        ids.len(),
        ids.len() - 64,
        evaluation_ms,
        capture.peak_device_bytes,
        capture.winners[0],
        capture.winners[64]
    );
    if let Some(memory) = memory {
        println!(
            "  device_allocated={} device_peak={} device_free={} device_total={} whole_device_used={}",
            memory.allocated,
            memory.peak_allocated,
            memory.free,
            memory.total,
            memory.total - memory.free
        );
    }
    Ok(capture)
}

fn compare(reference: &Capture, actual: &Capture, tolerance: f32) -> VerifyResult<()> {
    let first_winner_mismatch = reference
        .winners
        .iter()
        .zip(&actual.winners)
        .position(|(left, right)| left != right);
    let mut worst = (0.0_f32, 0_usize, 0_usize);
    let mut anchor_worst = [0.0_f32; 2];
    let mut different_bits = [0; 2];
    let mut above_limit = [0; 2];
    for (anchor, (left, right)) in [
        (&reference.first, &actual.first),
        (&reference.last, &actual.last),
    ]
    .into_iter()
    .enumerate()
    {
        require(left.len() == right.len(), "logit vocabulary length differs")?;
        for (id, (&a, &b)) in left.iter().zip(right).enumerate() {
            require(a.is_finite() && b.is_finite(), "non-finite long logits")?;
            let error = (a - b).abs();
            different_bits[anchor] += usize::from(a.to_bits() != b.to_bits());
            above_limit[anchor] += usize::from(error > tolerance);
            anchor_worst[anchor] = anchor_worst[anchor].max(error);
            if error > worst.0 {
                worst = (error, anchor, id);
            }
        }
    }
    println!(
        "prefix_max_abs={} last_max_abs={} max_abs={} anchor={} id={} tolerance={} first_winner_mismatch={:?} different_bits={different_bits:?} above_limit={above_limit:?}",
        anchor_worst[0],
        anchor_worst[1],
        worst.0,
        worst.1,
        worst.2,
        tolerance,
        first_winner_mismatch
    );
    require(
        first_winner_mismatch.is_none(),
        "forced-prefix winner IDs differ",
    )?;
    require(worst.0 <= tolerance, "long full-logit ceiling exceeded")?;
    require(
        tolerance != 0.0 || different_bits == [0, 0],
        "packed long logits differ in bits",
    )?;
    Ok(())
}

pub(super) fn diff(
    path: &Path,
    capacity: usize,
    reference: &Path,
    candidate: &Path,
    profile: &Profile,
) -> VerifyResult<()> {
    require(valid_capacity(capacity), "invalid long comparison capacity")?;
    let ids = ids(&Tokenizer::from_gguf(path)?, capacity)?;
    let reference = read_capture(reference, &ids)?;
    let candidate = read_capture(candidate, &ids)?;
    compare(&reference, &candidate, profile.tolerance.unwrap_or(0.0))
}

pub(super) fn run(
    path: &Path,
    capacity: usize,
    first: Profile,
    second: Profile,
    output: Option<&Path>,
) -> VerifyResult<()> {
    require(valid_capacity(capacity), "unsupported long probe capacity")?;
    let tokenizer = Tokenizer::from_gguf(path)?;
    let ids = ids(&tokenizer, capacity)?;
    println!(
        "populated_tokens={} input_fingerprint={:016x} first_profile={} second_profile={}",
        ids.len(),
        fingerprint(&ids),
        first.name,
        second.name
    );
    let reference = run_profile(path, &first, &ids, output)?;
    let observed = run_profile(path, &second, &ids, output)?;
    compare(&reference, &observed, second.tolerance.unwrap_or(0.0))
}

fn valid_capacity(capacity: usize) -> bool {
    matches!(capacity, 4096 | 8192 | 16_384 | 32_768 | 65_536)
}

/// Save one trained backend's full-vector anchors, or export the same input
/// IDs for the separate fixed-budget greedy comparison on both engines.
pub(super) fn capture(
    path: &Path,
    capacity: usize,
    profile: Option<Profile>,
    output: &Path,
) -> VerifyResult<()> {
    require(valid_capacity(capacity), "unsupported long probe capacity")?;
    let tokens = ids(&Tokenizer::from_gguf(path)?, capacity)?;
    println!(
        "populated_tokens={} input_fingerprint={:016x}",
        capacity,
        fingerprint(&tokens)
    );
    if let Some(profile) = profile {
        run_profile(path, &profile, &tokens, Some(output))?;
    } else {
        let mut file = std::io::BufWriter::new(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)?,
        );
        write!(&mut file, "raw-{}\t64\t", capacity - 64)?;
        for (i, id) in tokens[..capacity - 64].iter().enumerate() {
            if i != 0 {
                write!(&mut file, " ")?;
            }
            write!(&mut file, "{id}")?;
        }
        writeln!(&mut file)?;
        file.flush()?;
    }
    Ok(())
}

pub(super) fn replay(
    path: &Path,
    capacity: usize,
    anchor: &Path,
    profile: Profile,
    output: Option<&Path>,
) -> VerifyResult<()> {
    require(valid_capacity(capacity), "invalid long replay capacity")?;
    let tokenizer = Tokenizer::from_gguf(path)?;
    let ids = ids(&tokenizer, capacity)?;
    let reference = read_capture(anchor, &ids)?;
    println!(
        "replay_anchor={} populated_tokens={} input_fingerprint={:016x}",
        anchor.display(),
        ids.len(),
        fingerprint(&ids)
    );
    let observed = run_profile(path, &profile, &ids, output)?;
    compare(&reference, &observed, profile.tolerance.unwrap_or(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_core::{CpuKernel, Device};

    #[test]
    fn anchor_roundtrip_checks_full_input_identity() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tmp/m04-long-test");
        let profile = Profile {
            name: "synthetic".into(),
            device: Device::Cpu(CpuKernel::Scalar),
            tolerance: None,
            threads: 1,
            affinity: None,
            gpu_layers: None,
        };
        let ids = [12, 34, 56, 78];
        let capture = Capture {
            first: vec![1.0, -2.0],
            last: vec![3.0, 4.0],
            winners: vec![7; 65],
            peak_device_bytes: None,
        };
        write_capture(&dir, &profile, &ids, &capture).unwrap();
        let file = dir.join(format!("4-synthetic-{:016x}.bin", fingerprint(&ids)));
        let restored = read_capture(&file, &ids).unwrap();
        assert_eq!(restored.first, capture.first);
        assert_eq!(restored.last, capture.last);
        assert_eq!(restored.winners, capture.winners);
        assert!(read_capture(&file, &[12, 34, 56, 79]).is_err());
        std::fs::remove_file(file).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
