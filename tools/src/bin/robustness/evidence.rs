use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

use inference_engine::{
    Sha256,
    json::{self, Value},
};

use super::{
    args::Result,
    monitor::{self, Sample},
    plan::Api,
};

#[derive(Default)]
pub struct Counts {
    pub complete: [u32; 3],
    pub cut: [u32; 3],
    pub loads: u32,
    pub unloads: u32,
    pub probes: u32,
    pub busy_rejected: u32,
    pub restarts: u32,
}

impl Counts {
    pub fn record(&mut self, api: Api, cut: bool) {
        let index = match api {
            Api::Chat => 0,
            Api::Responses => 1,
            Api::Messages => 2,
        };
        if cut {
            self.cut[index] += 1;
        } else {
            self.complete[index] += 1;
        }
    }

    pub fn verify(&self, block: u8) -> Result<()> {
        if self.complete != [180; 3]
            || self.cut != [20; 3]
            || self.loads != 8
            || self.unloads != 8
            || self.probes != 6
            || self.busy_rejected != 4
            || self.restarts != if block.is_multiple_of(3) { 3 } else { 0 }
        {
            return Err(format!(
                "block {block} incomplete: complete={:?}, cut={:?}, load/unload={}/{}, probes={}, busy={}, restarts={}",
                self.complete,
                self.cut,
                self.loads,
                self.unloads,
                self.probes,
                self.busy_rejected,
                self.restarts
            ));
        }
        Ok(())
    }
}

pub struct Evidence {
    dir: PathBuf,
    events: File,
    snapshots: File,
}

pub struct Summary<'a> {
    pub block: u8,
    pub fingerprints: &'a Fingerprints,
    pub counts: &'a Counts,
    pub baseline: Sample,
    pub fifth: Sample,
    pub settled: Sample,
    pub idle: &'a [Sample],
    pub samples: &'a [Sample],
    pub cache_entries: u64,
    pub cache_bytes: u64,
    pub cache_limit_mib: u64,
}

impl Evidence {
    pub fn open(root: &Path, block: u8) -> Result<Self> {
        let dir = root.join(format!("block-{block:02}"));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let events = File::create(dir.join("events.jsonl")).map_err(|e| e.to_string())?;
        let snapshots = File::create(dir.join("snapshots.jsonl")).map_err(|e| e.to_string())?;
        Ok(Self {
            dir,
            events,
            snapshots,
        })
    }

    pub fn event(
        &mut self,
        cycle: usize,
        api: Api,
        kind: &str,
        status: u16,
        deltas: usize,
    ) -> Result<()> {
        writeln!(
            self.events,
            r#"{{"cycle":{},"model":{},"api":{},"kind":{},"status":{},"deltas":{}}}"#,
            cycle + 1,
            json::quote(super::plan::CYCLES[cycle]),
            json::quote(api.name()),
            json::quote(kind),
            status,
            deltas
        )
        .map_err(|e| e.to_string())?;
        self.events.flush().map_err(|e| e.to_string())
    }

    pub fn snapshot(&mut self, label: &str, model: &str, data: &str) -> Result<()> {
        json::parse(data).map_err(|e| e.to_string())?;
        writeln!(
            self.snapshots,
            r#"{{"label":{},"model":{},"status":{}}}"#,
            json::quote(label),
            json::quote(model),
            data
        )
        .map_err(|e| e.to_string())?;
        self.snapshots.flush().map_err(|e| e.to_string())
    }

    pub fn samples(&self, samples: &[Sample]) -> Result<()> {
        let mut file = File::create(self.dir.join("samples.csv")).map_err(|e| e.to_string())?;
        writeln!(file, "index,rss_mib,vram_mib,fds").map_err(|e| e.to_string())?;
        for (index, sample) in samples.iter().enumerate() {
            writeln!(
                file,
                "{index},{},{},{}",
                sample.rss_mib, sample.vram_mib, sample.fds
            )
            .map_err(|e| e.to_string())?;
        }
        file.sync_all().map_err(|e| e.to_string())
    }

    pub fn complete(self, summary: Summary<'_>) -> Result<()> {
        let Summary {
            block,
            fingerprints,
            counts,
            baseline,
            fifth,
            settled,
            idle,
            samples,
            cache_entries,
            cache_bytes,
            cache_limit_mib,
        } = summary;
        counts.verify(block)?;
        if idle.len() != 5 {
            return Err("five idle calibration samples required".into());
        }
        if cache_bytes > cache_limit_mib.saturating_mul(1024 * 1024) {
            return Err("SSD cache exceeds configured limit".into());
        }
        self.samples(samples)?;
        let peak = monitor::peak(samples)?;
        self.events.sync_all().map_err(|e| e.to_string())?;
        self.snapshots.sync_all().map_err(|e| e.to_string())?;
        let idle_json = idle.iter().map(|s| s.json()).collect::<Vec<_>>().join(",");
        let body = format!(
            r#"{{"block":{block},"config_sha256":{},"executable_sha256":{},"complete":{:?},"cut":{:?},"loads":{},"unloads":{},"probes":{},"busy_rejected":{},"restarts":{},"baseline":{},"peak":{},"fifth":{},"settled":{},"idle":[{}],"cache_entries":{cache_entries},"cache_bytes":{cache_bytes},"cache_limit_mib":{cache_limit_mib}}}"#,
            json::quote(&fingerprints.config),
            json::quote(&fingerprints.executable),
            counts.complete,
            counts.cut,
            counts.loads,
            counts.unloads,
            counts.probes,
            counts.busy_rejected,
            counts.restarts,
            baseline.json(),
            peak.json(),
            fifth.json(),
            settled.json(),
            idle_json,
        );
        let temporary = self.dir.join("receipt.tmp");
        let final_path = self.dir.join("receipt.json");
        let mut file = File::create(&temporary).map_err(|e| e.to_string())?;
        file.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        fs::rename(temporary, final_path).map_err(|e| e.to_string())
    }
}

pub struct Fingerprints {
    pub config: String,
    pub executable: String,
}

impl Fingerprints {
    pub fn read(config: &Path, executable: &Path) -> Result<Self> {
        Ok(Self {
            config: sha256_file(config)?,
            executable: sha256_file(executable)?,
        })
    }

    pub fn verified(&self, root: &Path, block: u8) -> Result<bool> {
        let path = root.join(format!("block-{block:02}/receipt.json"));
        if !path.exists() {
            return Ok(false);
        }
        let data = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let doc = json::parse(&data).map_err(|e| e.to_string())?;
        if doc.get("config_sha256").and_then(Value::as_str) != Some(&self.config)
            || doc.get("executable_sha256").and_then(Value::as_str) != Some(&self.executable)
        {
            return Err(format!(
                "block {block} receipt uses a different config or executable"
            ));
        }
        let array = |key| -> Result<Vec<u64>> {
            doc.get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| format!("missing {key}"))?
                .iter()
                .map(|value| value.as_u64().ok_or_else(|| format!("invalid {key}")))
                .collect()
        };
        if doc.get("block").and_then(Value::as_u64) != Some(block as u64)
            || array("complete")? != [180, 180, 180]
            || array("cut")? != [20, 20, 20]
            || doc.get("loads").and_then(Value::as_u64) != Some(8)
            || doc.get("unloads").and_then(Value::as_u64) != Some(8)
            || doc.get("probes").and_then(Value::as_u64) != Some(6)
            || doc.get("busy_rejected").and_then(Value::as_u64) != Some(4)
            || doc.get("restarts").and_then(Value::as_u64)
                != Some(if block.is_multiple_of(3) { 3 } else { 0 })
        {
            return Err(format!("block {block} receipt has invalid counts"));
        }
        Ok(true)
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let read = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

pub fn check_trend(root: &Path, block: u8) -> Result<()> {
    if !block.is_multiple_of(3) {
        return Ok(());
    }
    let first = block - 2;
    let mut fifth = Vec::new();
    let mut settled = Vec::new();
    let mut idle = Vec::new();
    for n in first..=block {
        let path = root.join(format!("block-{n:02}/receipt.json"));
        if !path.exists() {
            return Ok(());
        }
        let data = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let doc = json::parse(&data).map_err(|e| e.to_string())?;
        fifth.push(sample_field(&doc, "fifth")?);
        settled.push(sample_field(&doc, "settled")?);
        for sample in doc
            .get("idle")
            .and_then(Value::as_array)
            .ok_or("missing idle samples")?
        {
            idle.push(sample_value(sample)?);
        }
    }
    for (name, points) in [("fifth unload", fifth), ("end of block", settled)] {
        if trend(&points, &idle) {
            return Err(format!(
                "monotonic resource growth at {name} in blocks {first}..={block}"
            ));
        }
    }
    Ok(())
}

fn sample_field(doc: &Value<'_>, key: &str) -> Result<Sample> {
    sample_value(doc.get(key).ok_or_else(|| format!("missing {key}"))?)
}

fn sample_value(value: &Value<'_>) -> Result<Sample> {
    let number = |key| {
        value
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("missing {key}"))
    };
    Ok(Sample {
        rss_mib: number("rss_mib")?,
        vram_mib: number("vram_mib")?,
        fds: number("fds")?,
    })
}

fn trend(points: &[Sample], idle: &[Sample]) -> bool {
    fn rising(values: [u64; 3], noise: u64, floor: u64) -> bool {
        values[0] < values[1]
            && values[1] < values[2]
            && values[2] - values[0] > floor.max(noise.saturating_mul(2))
    }
    let range = |f: fn(&Sample) -> u64| {
        // Between-block changes are the signal. Calibrate only within each
        // five-reading idle sample, then use the largest observed range.
        idle.chunks_exact(5)
            .map(|window| window.iter().map(f).max().unwrap() - window.iter().map(f).min().unwrap())
            .max()
            .unwrap_or(0)
    };
    let rss = |s: &Sample| s.rss_mib;
    let vram = |s: &Sample| s.vram_mib;
    let fds = |s: &Sample| s.fds;
    rising(
        [rss(&points[0]), rss(&points[1]), rss(&points[2])],
        range(rss),
        32,
    ) || rising(
        [vram(&points[0]), vram(&points[1]), vram(&points[2])],
        range(vram),
        32,
    ) || rising(
        [fds(&points[0]), fds(&points[1]), fds(&points[2])],
        range(fds),
        3,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_baseline_drift_cannot_mask_a_leak() {
        let points = [100, 160, 210].map(|rss_mib| Sample {
            rss_mib,
            ..Default::default()
        });
        let idle: Vec<_> = points.into_iter().flat_map(|point| [point; 5]).collect();
        assert!(trend(&points, &idle));
    }

    #[test]
    fn exact_counts_gate_and_noise_floor() {
        let mut counts = Counts {
            complete: [180; 3],
            cut: [20; 3],
            loads: 8,
            unloads: 8,
            probes: 6,
            busy_rejected: 4,
            restarts: 3,
        };
        counts.verify(3).unwrap();
        counts.cut[0] -= 1;
        assert!(counts.verify(3).is_err());
        let idle = [Sample {
            rss_mib: 100,
            vram_mib: 200,
            fds: 10,
        }; 5];
        assert!(!trend(
            &[
                Sample {
                    rss_mib: 100,
                    vram_mib: 200,
                    fds: 10
                },
                Sample {
                    rss_mib: 115,
                    vram_mib: 210,
                    fds: 11
                },
                Sample {
                    rss_mib: 131,
                    vram_mib: 231,
                    fds: 13
                }
            ],
            &idle
        ));
        assert!(trend(
            &[
                Sample {
                    rss_mib: 100,
                    vram_mib: 200,
                    fds: 10
                },
                Sample {
                    rss_mib: 117,
                    vram_mib: 220,
                    fds: 12
                },
                Sample {
                    rss_mib: 134,
                    vram_mib: 240,
                    fds: 14
                }
            ],
            &idle
        ));
    }
}
