use std::{collections::BTreeMap, fs, path::Path, time::Duration};

use inference_tools::bench::{BenchError, Result, hash};

use super::{
    Lane,
    manifest::{Cache, Wire, Work, prefix_len},
};

pub fn order() -> Vec<(usize, usize, char)> {
    (1..=5)
        .flat_map(|cycle| {
            ['A', 'B', 'B', 'A']
                .into_iter()
                .enumerate()
                .map(move |(slot, arm)| (cycle, slot + 1, arm))
        })
        .collect()
}

pub struct ArmTiming {
    pub disk_hits: u64,
    pub load: Duration,
    pub burst: Duration,
    pub start_epoch: u128,
    pub end_epoch: u128,
}

pub fn write_arm(
    output: &Path,
    work: &Work,
    arm: &str,
    lanes: &[Lane],
    timing: ArmTiming,
) -> Result<()> {
    let ArmTiming {
        disk_hits,
        load,
        burst,
        start_epoch,
        end_epoch,
    } = timing;
    if lanes.len() != work.parallel {
        return Err(invalid("wrong lane count"));
    }
    let mut text = format!(
        "inference-paired-arm-v1\narm\t{arm}\nmanifest-sha256\t{}\ninput-sha256\t{}\nexpected-sha256\t{}\nparallel\t{}\nclock-class\t{}\nwire\t{}\nload-us\t{}\nburst-us\t{}\nburst-start-unix-ms\t{start_epoch}\nburst-end-unix-ms\t{end_epoch}\ncompleted\t{}\ngenerated-ids\t{}\ndisk-hits\t{disk_hits}\n",
        work.manifest_hash,
        work.prompt_hash,
        if arm == "A" {
            &work.expected_a_hash
        } else {
            &work.expected_b_hash
        },
        work.parallel,
        work.clock_class,
        if work.wire == Wire::Stream {
            "stream"
        } else {
            "aggregate"
        },
        load.as_micros(),
        burst.as_micros(),
        lanes.len(),
        lanes.iter().map(|lane| lane.ids.len()).sum::<usize>()
    );
    for (index, lane) in lanes.iter().enumerate() {
        // Keep the entire wire receipt on a nondeterministic external run.
        // Verification still rejects any changed IDs at the end of the series.
        if arm == "A" {
            work.verify_output('A', index, &lane.ids)?;
        }
        if lane.ids.len() != work.output_tokens
            || (!lane.token_times.is_empty() && lane.token_times.len() != lane.ids.len())
            || (arm == "A" && lane.token_times.is_empty())
            || (arm == "B" && work.wire == Wire::Stream && lane.token_times.is_empty())
            || lane.stop != "limit"
            || lane.prompt_tokens != work.prompts[index].len()
        {
            return Err(invalid(format!(
                "lane {index} failed exact output or usage gate"
            )));
        }
        if work.cache == Cache::Restored && lane.cached_tokens < prefix_len(&work.prompts[index]) {
            return Err(invalid(format!("lane {index} missed restored prefix")));
        }
        let times = lane
            .token_times
            .iter()
            .map(|d| d.as_micros().to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let times_path = output.join(format!("lane-{index}.times-us"));
        fs::write(
            &times_path,
            if times.is_empty() {
                String::new()
            } else {
                format!("{times}\n")
            },
        )?;
        let ids_hash = hash::file(&output.join(format!("lane-{index}.ids")))?;
        let times_hash = hash::file(&times_path)?;
        let http_hash = if arm == "B" {
            hash::file(&output.join(format!("lane-{index}.http")))?
        } else {
            "-".into()
        };
        text.push_str(&format!(
            "lane\t{index}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            lane.prompt_tokens,
            lane.cached_tokens,
            lane.prefill.as_micros(),
            lane.first.as_micros(),
            lane.decode.as_micros(),
            lane.elapsed.as_micros(),
            lane.stop,
            ids_hash,
            times_hash,
            http_hash,
            if lane.token_times.is_empty() {
                "aggregate"
            } else if lane.token_times.windows(2).all(|pair| pair[1] > pair[0]) {
                "individual"
            } else {
                "coalesced"
            }
        ));
    }
    let path = output.join("ARM.tsv");
    fs::write(&path, text)?;
    fs::write(output.join("ARM.sha256"), hash::file(&path)?)?;
    Ok(())
}

pub fn verify(manifest: &Path, root: &Path) -> Result<()> {
    let work = Work::read(manifest)?;
    work.verify_hashes()?;
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut rows = String::from(
        "inference-paired-summary-v1\ncycle\tslot\tarm\tburst_us\tcompleted\tgenerated_ids\tagg_tok_s\tload_us\tclock_class\n",
    );
    for (cycle, slot, arm) in order() {
        let dir = root.join(format!("{cycle:02}-{slot}-{arm}"));
        let record = read_arm(&dir, &work, arm)?;
        verify_clock(&dir, &work.clock_class)?;
        let rate =
            (work.parallel * work.output_tokens) as f64 * 1_000_000.0 / record.burst_us as f64;
        rows.push_str(&format!(
            "{cycle}\t{slot}\t{arm}\t{}\t{}\t{}\t{rate:.6}\t{}\t{}\n",
            record.burst_us,
            work.parallel,
            work.parallel * work.output_tokens,
            record.load_us,
            work.clock_class
        ));
        if arm == 'A' {
            a.push(rate);
        } else {
            b.push(rate);
        }
    }
    let (a_med, a_min, a_max) = summary(&mut a);
    let (b_med, b_min, b_max) = summary(&mut b);
    rows.push_str(&format!("A\tmedian={a_med:.6}\tmin={a_min:.6}\tmax={a_max:.6}\nB\tmedian={b_med:.6}\tmin={b_min:.6}\tmax={b_max:.6}\nratio-A-over-B\t{:.6}\n", a_med / b_med));
    fs::write(root.join("SUMMARY.tsv"), rows)?;
    println!(
        "5x ABBA exact/clock gate passed: A {:.3} [{:.3}..{:.3}], B {:.3} [{:.3}..{:.3}] tok/s, A/B {:.3}",
        a_med,
        a_min,
        a_max,
        b_med,
        b_min,
        b_max,
        a_med / b_med
    );
    Ok(())
}

struct ArmRecord {
    burst_us: u128,
    load_us: u128,
}

fn read_arm(dir: &Path, work: &Work, arm: char) -> Result<ArmRecord> {
    let path = dir.join("ARM.tsv");
    if fs::read_to_string(dir.join("ARM.sha256"))? != hash::file(&path)? {
        return Err(invalid("arm result SHA-256 mismatch"));
    }
    if fs::metadata(&path)?.len() > 64 * 1024 {
        return Err(invalid("arm receipt exceeds 64 KiB"));
    }
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    if lines.next() != Some("inference-paired-arm-v1") {
        return Err(invalid("unknown arm receipt"));
    }
    let mut fields = BTreeMap::new();
    let mut lane_rows = Vec::new();
    for line in lines {
        if line.starts_with("lane\t") {
            lane_rows.push(line);
        } else if let Some((key, value)) = line.split_once('\t') {
            if fields.insert(key, value).is_some() {
                return Err(invalid("duplicate arm field"));
            }
        } else {
            return Err(invalid("malformed arm field"));
        }
    }
    let expected_hash = if arm == 'A' {
        &work.expected_a_hash
    } else {
        &work.expected_b_hash
    };
    if fields.get("arm").copied() != Some(if arm == 'A' { "A" } else { "B" })
        || fields.get("manifest-sha256") != Some(&work.manifest_hash.as_str())
        || fields.get("input-sha256") != Some(&work.prompt_hash.as_str())
        || fields.get("expected-sha256").copied() != Some(expected_hash.as_str())
        || fields.get("clock-class") != Some(&work.clock_class.as_str())
        || fields.get("parallel").and_then(|s| s.parse::<usize>().ok()) != Some(work.parallel)
        || fields
            .get("completed")
            .and_then(|s| s.parse::<usize>().ok())
            != Some(work.parallel)
        || fields
            .get("generated-ids")
            .and_then(|s| s.parse::<usize>().ok())
            != Some(work.parallel * work.output_tokens)
        || fields.get("wire").copied()
            != Some(if work.wire == Wire::Stream {
                "stream"
            } else {
                "aggregate"
            })
        || lane_rows.len() != work.parallel
    {
        return Err(invalid("arm provenance or lane count mismatch"));
    }
    let burst_us = fields
        .get("burst-us")
        .ok_or_else(|| invalid("missing burst"))?
        .parse::<u128>()
        .map_err(|_| invalid("invalid burst"))?;
    let load_us = fields
        .get("load-us")
        .ok_or_else(|| invalid("missing load"))?
        .parse::<u128>()
        .map_err(|_| invalid("invalid load"))?;
    if burst_us < (work.min_burst_ms as u128) * 1000 {
        return Err(invalid(
            "arm burst shorter than sealed steady-state minimum",
        ));
    }
    let start_epoch = fields
        .get("burst-start-unix-ms")
        .and_then(|s| s.parse::<u128>().ok())
        .ok_or_else(|| invalid("missing burst start timestamp"))?;
    let end_epoch = fields
        .get("burst-end-unix-ms")
        .and_then(|s| s.parse::<u128>().ok())
        .ok_or_else(|| invalid("missing burst end timestamp"))?;
    if end_epoch <= start_epoch || end_epoch - start_epoch > burst_us / 1000 + 1000 {
        return Err(invalid(
            "burst epoch timestamps disagree with elapsed interval",
        ));
    }
    if arm == 'A'
        && work.cache == Cache::Restored
        && fields
            .get("disk-hits")
            .and_then(|s| s.parse::<usize>().ok())
            .is_none_or(|n| n < work.parallel)
    {
        return Err(invalid("native arm lacks SSD hits"));
    }
    for (index, row) in lane_rows.into_iter().enumerate() {
        let parts: Vec<_> = row.split('\t').collect();
        if parts.len() != 13
            || parts[1].parse::<usize>().ok() != Some(index)
            || parts[2].parse::<usize>().ok() != Some(work.prompts[index].len())
            || parts[8] != "limit"
        {
            return Err(invalid(format!("invalid lane receipt {index}")));
        }
        let ids_path = dir.join(format!("lane-{index}.ids"));
        let times_path = dir.join(format!("lane-{index}.times-us"));
        if hash::file(&ids_path)? != parts[9] || hash::file(&times_path)? != parts[10] {
            return Err(invalid(format!("lane {index} receipt hash mismatch")));
        }
        if arm == 'B' && hash::file(&dir.join(format!("lane-{index}.http")))? != parts[11] {
            return Err(invalid(format!("lane {index} HTTP payload hash mismatch")));
        }
        let ids = fs::read_to_string(ids_path)?
            .split_whitespace()
            .map(|s| s.parse::<u32>().map_err(|_| invalid("invalid saved ID")))
            .collect::<Result<Vec<_>>>()?;
        work.verify_output(arm, index, &ids)?;
        let times = fs::read_to_string(times_path)?
            .lines()
            .map(|s| s.parse::<u128>().map_err(|_| invalid("invalid token time")))
            .collect::<Result<Vec<_>>>()?;
        if times.len() != work.output_tokens
            && !(arm == 'B' && work.wire == Wire::Aggregate && times.is_empty())
        {
            return Err(invalid(format!("lane {index} token time count mismatch")));
        }
    }
    Ok(ArmRecord { burst_us, load_us })
}

fn verify_clock(dir: &Path, class: &str) -> Result<()> {
    // The host monitor writes this only after checking the raw 100 ms trace.
    let path = dir.join("CLOCK.tsv");
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    if lines.next() != Some("inference-paired-clock-v1") {
        return Err(invalid("missing clock receipt version"));
    }
    let fields = lines
        .filter_map(|line| line.split_once('\t'))
        .collect::<BTreeMap<_, _>>();
    let trace_hash = hash::file(&dir.join("CLOCK.csv"))?;
    if fields.get("class") != Some(&class)
        || fields.get("matched") != Some(&"true")
        || fields.get("trace-sha256") != Some(&trace_hash.as_str())
        || fields
            .get("samples")
            .and_then(|s| s.parse::<usize>().ok())
            .is_none_or(|n| n < 2)
        || fields
            .get("max-gap-ms")
            .and_then(|s| s.parse::<usize>().ok())
            .is_none_or(|n| n > 300)
    {
        return Err(invalid("unmatched or insufficient GPU clock trace"));
    }
    Ok(())
}

fn summary(values: &mut [f64]) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    let len = values.len();
    (
        (values[(len - 1) / 2] + values[len / 2]) / 2.0,
        values[0],
        values[len - 1],
    )
}
fn invalid(message: impl Into<String>) -> BenchError {
    BenchError::invalid(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn five_cycles_have_exact_abba_order() {
        let order = order();
        assert_eq!(order.len(), 20);
        for cycle in 1..=5 {
            assert_eq!(
                order[(cycle - 1) * 4..cycle * 4]
                    .iter()
                    .map(|v| v.2)
                    .collect::<Vec<_>>(),
                ['A', 'B', 'B', 'A']
            );
        }
    }
}
