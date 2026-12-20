//! Raw process rows and an explicitly gated matched-clock summary.

use crate::bench::{BenchError, Result};
use std::{fs, io::Write, path::Path, time::Duration};

pub(super) struct Row {
    cycle: usize,
    slot: usize,
    arm: char,
    wall_us: u128,
    status: Option<i32>,
    first_id_us: Option<u128>,
    decode_us: Option<u128>,
    peak_resident_bytes: Option<u64>,
    cuda_peak_bytes: Option<u64>,
    disk_hits: Option<u64>,
    replay: String,
    pub placement: Option<String>,
    pub interval: Option<(u128, u128)>,
    pub clock_matched: Option<bool>,
    pub passed: bool,
}

impl Row {
    pub fn read(
        root: &Path,
        cycle: usize,
        slot: usize,
        arm: char,
        wall: Duration,
        status: Option<i32>,
    ) -> Result<Self> {
        let mut row = Self {
            cycle,
            slot,
            arm,
            wall_us: wall.as_micros(),
            status,
            first_id_us: None,
            decode_us: None,
            peak_resident_bytes: None,
            cuda_peak_bytes: None,
            disk_hits: None,
            replay: "missing".into(),
            placement: None,
            interval: None,
            clock_matched: None,
            passed: false,
        };
        let source = match fs::read_to_string(root.join("RESULTS.tsv")) {
            Ok(source) => source,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(row),
            Err(error) => return Err(error.into()),
        };
        let mut lines = source.lines();
        let header = lines
            .next()
            .ok_or_else(|| BenchError::invalid("empty process receipt"))?;
        let names: Vec<_> = header.split('\t').collect();
        let line = lines.find(|line| line.starts_with("measure\t"));
        let Some(line) = line else { return Ok(row) };
        let values: Vec<_> = line.split('\t').collect();
        let field = |name| -> Result<&str> {
            let index = names
                .iter()
                .position(|key| *key == name)
                .ok_or_else(|| BenchError::invalid(format!("missing receipt column {name}")))?;
            values
                .get(index)
                .copied()
                .ok_or_else(|| BenchError::invalid("short receipt row"))
        };
        row.placement = field("placement")
            .ok()
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        row.interval = field("start_us")
            .ok()
            .and_then(|v| v.parse::<u128>().ok())
            .and_then(|start| {
                let elapsed = field("elapsed_us").ok()?.parse::<u128>().ok()?;
                Some((start, start.checked_add(elapsed)?))
            });
        row.first_id_us = field("first_id_us")?.parse().ok();
        row.decode_us = field("decode_us")?.parse().ok();
        row.peak_resident_bytes = field("peak_resident_bytes")?.parse().ok();
        row.cuda_peak_bytes = field("cuda_peak_bytes")?.parse().ok();
        row.disk_hits = field("disk_hits")?.parse().ok();
        row.replay = field("replay")?.to_owned();
        row.passed = status == Some(0)
            && row.replay == "exact"
            && row.first_id_us.is_some()
            && row.decode_us.is_some();
        Ok(row)
    }
}

pub(super) struct Summary {
    root: std::path::PathBuf,
    output: fs::File,
    rows: Vec<Row>,
}

impl Summary {
    pub fn new(root: &Path) -> Result<Self> {
        let mut output = fs::File::create(root.join("CAMPAIGN.tsv"))?;
        writeln!(
            output,
            "cycle\tslot\tarm\tprocess_exit\twall_us\tfirst_id_us\tdecode_us\tpeak_resident_bytes\tcuda_peak_bytes\tdisk_hits\treplay\tclock_matched\tpassed"
        )?;
        Ok(Self {
            root: root.into(),
            output,
            rows: Vec::new(),
        })
    }

    pub fn push(&mut self, row: Row) -> Result<()> {
        let opt = |value: Option<u128>| value.map_or_else(String::new, |value| value.to_string());
        writeln!(
            self.output,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            row.cycle,
            row.slot,
            row.arm,
            row.status
                .map_or_else(String::new, |status| status.to_string()),
            row.wall_us,
            opt(row.first_id_us),
            opt(row.decode_us),
            row.peak_resident_bytes
                .map_or_else(String::new, |v| v.to_string()),
            row.cuda_peak_bytes
                .map_or_else(String::new, |v| v.to_string()),
            row.disk_hits.map_or_else(String::new, |v| v.to_string()),
            row.replay,
            row.clock_matched
                .map_or_else(|| "cpu".into(), |m| m.to_string()),
            row.passed
        )?;
        self.output.flush()?;
        self.rows.push(row);
        Ok(())
    }

    pub fn finish(&self) -> Result<()> {
        let mut output = fs::File::create(self.root.join("SUMMARY.tsv"))?;
        writeln!(
            output,
            "metric\tarm_a_median\tarm_b_median\tb_over_a\twithin_3_percent\ta_min\ta_max\tb_min\tb_max"
        )?;
        if self.rows.iter().any(|row| !row.passed) {
            writeln!(output, "campaign\t\t\t\tfalse\t\t\t\t")?;
            return Ok(());
        }
        let mut gate = true;
        for name in ["first_id_us", "decode_us"] {
            let value = |row: &Row| match name {
                "first_id_us" => row.first_id_us,
                _ => row.decode_us,
            };
            let mut a = self
                .rows
                .iter()
                .filter(|row| row.arm == 'A')
                .filter_map(value)
                .collect::<Vec<_>>();
            let mut b = self
                .rows
                .iter()
                .filter(|row| row.arm == 'B')
                .filter_map(value)
                .collect::<Vec<_>>();
            let left = median(&mut a).ok_or_else(|| BenchError::invalid("missing A samples"))?;
            let right = median(&mut b).ok_or_else(|| BenchError::invalid("missing B samples"))?;
            let ratio = if left > 0.0 { right / left } else { f64::NAN };
            let within = (0.97..=1.03).contains(&ratio);
            writeln!(
                output,
                "{name}\t{left:.3}\t{right:.3}\t{ratio:.6}\t{within}\t{}\t{}\t{}\t{}",
                a[0],
                a[a.len() - 1],
                b[0],
                b[b.len() - 1]
            )?;
            gate &= within;
        }
        if !gate {
            return Err(BenchError::invalid(
                "median changed by more than 3%; see SUMMARY.tsv",
            ));
        }
        Ok(())
    }
}

fn median(values: &mut [u128]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    let mid = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        (values[mid - 1] as f64 + values[mid] as f64) / 2.0
    } else {
        values[mid] as f64
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn median_is_stable_for_even_and_odd_counts() {
        assert_eq!(median(&mut [3, 1, 2]), Some(2.0));
        assert_eq!(median(&mut [4, 1, 2, 3]), Some(2.5));
    }

    #[test]
    fn campaign_reader_uses_only_measured_exact_row() {
        let root =
            std::env::temp_dir().join(format!("inference-report-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir(&root).unwrap();
        fs::write(root.join("RESULTS.tsv"),
            "phase\tfirst_id_us\tdecode_us\tpeak_resident_bytes\tcuda_peak_bytes\tdisk_hits\treplay\nwarmup\t1\t1\t10\t\t0\tunchecked\nmeasure\t100\t200\t300\t\t1\texact\n").unwrap();
        let row = Row::read(&root, 1, 1, 'A', Duration::from_millis(1), Some(0)).unwrap();
        assert!(row.passed);
        assert_eq!(row.first_id_us, Some(100));
        fs::remove_dir_all(root).unwrap();
    }
}
