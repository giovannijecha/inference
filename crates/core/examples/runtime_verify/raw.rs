//! Fixed-ID generation through the same runtime as terminal and API clients.

use std::{fs, path::Path, time::Instant};

use inference_core::{GenerationEvent, StopReason};

use super::{Profile, VerifyResult, require};

fn parse_case(text: &str) -> VerifyResult<(&str, usize, Vec<u32>)> {
    let text = text.trim_end_matches(['\r', '\n']);
    let mut fields = text.split('\t');
    let name = fields.next().ok_or("missing raw case name")?;
    let budget = fields.next().ok_or("missing raw output budget")?.parse()?;
    let ids = fields
        .next()
        .ok_or("missing raw token IDs")?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    require(
        !name.is_empty()
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && budget == 64
            && !ids.is_empty()
            && !text.contains(['\r', '\n'])
            && fields.next().is_none(),
        "invalid frozen raw case",
    )?;
    Ok((name, budget, ids))
}

pub(super) fn run(
    model_path: &Path,
    profile: Profile,
    capacity: usize,
    manifest: &Path,
    output: &Path,
) -> VerifyResult<()> {
    let source = fs::read_to_string(manifest)?;
    let (name, budget, ids) = parse_case(&source)?;
    require(
        ids.len().checked_add(budget).is_some_and(|n| n <= capacity),
        "raw input and output do not fit capacity",
    )?;
    fs::create_dir(output)?;
    let load = Instant::now();
    let model = profile.load(model_path)?;
    let load_us = load.elapsed().as_micros();
    let mut observed = Vec::with_capacity(budget);
    let mut prefill = None;
    let start = Instant::now();
    let generated = model.generate_ids(&ids, budget, capacity, |event| match event {
        GenerationEvent::PrefillStarted => {}
        GenerationEvent::PrefillFinished => prefill = Some(start.elapsed().as_micros()),
        GenerationEvent::Token(id) => observed.push((id, start.elapsed().as_micros())),
    })?;
    let request_us = start.elapsed().as_micros();
    require(
        generated.input_tokens == ids.len(),
        "raw input count changed",
    )?;
    require(
        observed
            .iter()
            .map(|row| row.0)
            .eq(generated.tokens.iter().copied()),
        "streamed raw IDs differ from returned IDs",
    )?;
    let stop = match generated.stop_reason {
        StopReason::EndOfSequence => "eos",
        StopReason::TokenLimit => "limit",
    };
    let first = observed.first().map(|row| row.1);
    let interval = (observed.len() >= 2).then(|| observed.last().unwrap().1 - observed[0].1);
    let micros = |value: Option<u128>| value.map_or_else(|| "null".into(), |v| v.to_string());
    let fingerprint = ids
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    fs::write(output.join("TEXT.utf8"), generated.text.as_bytes())?;
    fs::write(
        output.join("IDS.txt"),
        generated
            .tokens
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    )?;
    let timing = format!(
        "case\tprofile\tinput\tcapacity\toutput\tstop\tload_us\tprefill_us\tfirst_id_us\tsteady_interval_us\trequest_us\tinput_fingerprint\n{name}\t{}\t{}\t{capacity}\t{}\t{stop}\t{load_us}\t{}\t{}\t{}\t{request_us}\t{fingerprint:016x}\n",
        profile.name,
        ids.len(),
        generated.tokens.len(),
        prefill.ok_or("missing prefill event")?,
        micros(first),
        micros(interval)
    );
    fs::write(output.join("RESULT.tsv"), &timing)?;
    print!("{timing}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_manifest_requires_one_fixed_budget_case() {
        let (name, budget, ids) = parse_case("raw-4032\t64\t1 2 3\r\n").unwrap();
        assert_eq!((name, budget, ids), ("raw-4032", 64, vec![1, 2, 3]));
        for invalid in ["raw\t63\t1", "raw\t64\t", "raw\t64\t1\t2", "raw\t64\t1\n2"] {
            assert!(parse_case(invalid).is_err());
        }
    }
}
