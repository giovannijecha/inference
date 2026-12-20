//! Deterministic paired A/B campaign over isolated local tool processes.

mod clocks;
mod report;

use crate::bench::{BenchError, Result, hash, manifest::Manifest};
use report::{Row, Summary};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

const VERSION: &str = "inference-campaign-v1";

pub struct Arm {
    binary: PathBuf,
    manifest_path: PathBuf,
    manifest_hash: String,
    work: Manifest,
}

pub struct Campaign {
    a: Arm,
    b: Arm,
    cycles: usize,
}

impl Campaign {
    pub fn read(path: &Path) -> Result<Self> {
        if fs::metadata(path)?.len() > 1024 * 1024 {
            return Err(BenchError::invalid("campaign manifest exceeds 1 MiB"));
        }
        let source = fs::read_to_string(path)?;
        let mut lines = source.lines();
        if lines.next() != Some(VERSION) {
            return Err(BenchError::invalid("unknown campaign version"));
        }
        let mut a = None;
        let mut b = None;
        let mut cycles = None;
        for line in lines {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<_> = line.split('\t').collect();
            match fields.as_slice() {
                ["arm-a", binary, manifest, sha] if a.is_none() => {
                    a = Some(arm(binary, manifest, sha)?)
                }
                ["arm-b", binary, manifest, sha] if b.is_none() => {
                    b = Some(arm(binary, manifest, sha)?)
                }
                ["cycles", count] if cycles.is_none() => {
                    cycles = Some(
                        count
                            .parse::<usize>()
                            .map_err(|_| BenchError::invalid("invalid cycle count"))?,
                    )
                }
                _ => return Err(BenchError::invalid("invalid campaign field")),
            }
        }
        let a = a.ok_or_else(|| BenchError::invalid("missing arm A"))?;
        let b = b.ok_or_else(|| BenchError::invalid("missing arm B"))?;
        let cycles = cycles.ok_or_else(|| BenchError::invalid("missing cycles"))?;
        if !(3..=15).contains(&cycles) {
            return Err(BenchError::invalid("campaign requires 3..=15 ABBA cycles"));
        }
        compare(&a.work, &b.work)?;
        if a.work.repetitions != 1 || a.work.output_tokens < 2 {
            return Err(BenchError::invalid(
                "campaign arm must contain one measured repetition and at least two output tokens",
            ));
        }
        Ok(Self { a, b, cycles })
    }

    pub fn plan(&self) -> String {
        order(self.cycles)
            .into_iter()
            .map(|(cycle, slot, arm)| format!("cycle={cycle} slot={slot} arm={arm}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn run(&self, root: &Path) -> Result<()> {
        fs::create_dir(root)?;
        let mut summary = Summary::new(root)?;
        let mut failed = 0;
        let mut reference = None;
        let mut placement = None;
        for (cycle, slot, name) in order(self.cycles) {
            let arm = if name == 'A' { &self.a } else { &self.b };
            let directory = root.join(format!("{cycle:02}-{slot}-{name}"));
            if hash::file(&arm.manifest_path)? != arm.manifest_hash
                || hash::file(&arm.binary)? != arm.work.executable_hash
            {
                return Err(BenchError::invalid(
                    "campaign inputs changed after planning",
                ));
            }
            let trace = root.join(format!("{cycle:02}-{slot}-{name}.csv"));
            let monitor = clocks::Monitor::start(arm.work.device, &arm.work.clock_class, &trace)?;
            let started = Instant::now();
            let mut command = Command::new(&arm.binary);
            if let Some(reference) = reference.as_ref() {
                command
                    .arg("replay")
                    .arg(&arm.manifest_path)
                    .arg(reference)
                    .arg(&directory);
            } else {
                command
                    .arg("capture")
                    .arg(&arm.manifest_path)
                    .arg(&directory);
            }
            let output = command.output()?;
            if reference.is_none() && output.status.success() {
                reference = Some(directory.clone());
            }
            fs::write(
                root.join(format!("{cycle:02}-{slot}-{name}.stdout")),
                &output.stdout,
            )?;
            fs::write(
                root.join(format!("{cycle:02}-{slot}-{name}.stderr")),
                &output.stderr,
            )?;
            let mut row = Row::read(
                &directory,
                cycle,
                slot,
                name,
                started.elapsed(),
                output.status.code(),
            )?;
            if let Some(monitor) = monitor {
                let matched = monitor.verify(&trace, row.interval)?;
                row.clock_matched = Some(matched);
                row.passed &= matched;
            }
            if placement.is_none() {
                placement.clone_from(&row.placement);
            }
            row.passed &= placement.is_some() && placement == row.placement;
            if !row.passed {
                failed += 1;
            }
            summary.push(row)?;
            if reference.is_none() {
                return Err(BenchError::invalid(
                    "baseline capture failed; see campaign receipts",
                ));
            }
        }
        summary.finish()?;
        if failed > 0 {
            return Err(BenchError::invalid(format!(
                "{failed} campaign arms failed; see receipts"
            )));
        }
        Ok(())
    }
}

fn arm(binary: &str, manifest: &str, sha: &str) -> Result<Arm> {
    if sha.len() != 64 || !sha.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(BenchError::invalid("invalid arm SHA-256"));
    }
    let binary = PathBuf::from(binary);
    let manifest_path = PathBuf::from(manifest);
    let work = Manifest::read(&manifest_path)?;
    if hash::file(&binary)? != sha || work.executable_hash != sha {
        return Err(BenchError::invalid("arm executable hash mismatch"));
    }
    work.verify_artifacts()?;
    Ok(Arm {
        binary,
        manifest_hash: hash::file(&manifest_path)?,
        manifest_path,
        work,
    })
}

fn compare(a: &Manifest, b: &Manifest) -> Result<()> {
    if a.model != b.model
        || a.artifacts != b.artifacts
        || a.profile != b.profile
        || a.clock_class != b.clock_class
        || a.context != b.context
        || a.prompt != b.prompt
        || a.output_tokens != b.output_tokens
        || a.warmups != b.warmups
        || a.repetitions != b.repetitions
        || a.cache != b.cache
        || a.load != b.load
    {
        return Err(BenchError::invalid(
            "campaign arms do not describe the same workload",
        ));
    }
    Ok(())
}

fn order(cycles: usize) -> Vec<(usize, usize, char)> {
    (1..=cycles)
        .flat_map(|cycle| {
            ['A', 'B', 'B', 'A']
                .into_iter()
                .enumerate()
                .map(move |(slot, arm)| (cycle, slot + 1, arm))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn abba_order_is_stable() {
        assert_eq!(
            order(2),
            vec![
                (1, 1, 'A'),
                (1, 2, 'B'),
                (1, 3, 'B'),
                (1, 4, 'A'),
                (2, 1, 'A'),
                (2, 2, 'B'),
                (2, 3, 'B'),
                (2, 4, 'A'),
            ]
        );
    }
}
