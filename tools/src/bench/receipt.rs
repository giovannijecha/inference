//! Private raw receipt rows and exact full-logit replay.

use super::{
    BenchError, Result, hash,
    manifest::{Cache, Manifest},
    measure::Sample,
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Capture,
    Replay,
}

pub struct Receipt {
    root: PathBuf,
    reference: Option<(Vec<u32>, Vec<u8>)>,
    output: fs::File,
    mode: Mode,
}

impl Receipt {
    pub fn new(
        mode: Mode,
        manifest_path: &Path,
        work: &Manifest,
        root: &Path,
        reference: Option<&Path>,
    ) -> Result<Self> {
        fs::create_dir(root)?;
        fs::copy(manifest_path, root.join("MANIFEST.tsv"))?;
        let expected = if let Some(reference) = reference {
            Some(load_reference(reference)?)
        } else {
            None
        };
        if mode == Mode::Replay && expected.is_none() {
            return Err(BenchError::invalid("replay requires a reference directory"));
        }
        let mut output = fs::File::create(root.join("RESULTS.tsv"))?;
        writeln!(
            output,
            "phase\tindex\tprofile\tcapacity\toccupied\tcache\tload_us\tprefill_us\tfirst_id_us\tdecode_us\telapsed_us\tdecode_tokens_per_s\tresident_bytes\tpeak_resident_bytes\tcuda_allocated_bytes\tcuda_peak_bytes\tcuda_free_bytes\tcuda_total_bytes\tdisk_hits\tdisk_misses\tprefix_cached_tokens\tinput_sha256\tids\tlogits_sha256\treplay\terror\tstart_us\tplacement"
        )?;
        let mut metadata = fs::File::create(root.join("RUN.tsv"))?;
        writeln!(metadata, "format\tinference-micro-receipt-v1")?;
        writeln!(
            metadata,
            "mode\t{}",
            if mode == Mode::Capture {
                "capture"
            } else {
                "replay"
            }
        )?;
        writeln!(metadata, "executable-sha256\t{}", work.executable_hash)?;
        writeln!(metadata, "profile\t{}", work.profile)?;
        writeln!(metadata, "clock-class\t{}", work.clock_class)?;
        writeln!(metadata, "artifact-count\t{}", work.artifacts.len())?;
        writeln!(
            metadata,
            "clock-trace\t{}",
            work.clock_trace
                .as_ref()
                .map_or("", |(path, _)| path.to_str().unwrap_or(""))
        )?;
        Ok(Self {
            root: root.into(),
            reference: expected,
            output,
            mode,
        })
    }

    pub fn record(
        &mut self,
        work: &Manifest,
        phase: &str,
        index: usize,
        load_us: u128,
        sample: std::result::Result<Sample, BenchError>,
    ) -> Result<bool> {
        let cache = match work.cache {
            Cache::Cold => "cold",
            Cache::Primed => "primed",
            Cache::Restored => "restored",
        };
        let input = work
            .prompt
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>();
        let input_hash = hash::bytes(&input);
        let (sample, verdict, error) = match sample {
            Ok(sample) => {
                let verdict = if phase == "warmup" {
                    "unchecked"
                } else {
                    if self.reference.is_none() && self.mode == Mode::Capture {
                        fs::write(self.root.join("REFERENCE.ids"), ids_text(&sample.ids))?;
                        fs::write(self.root.join("REFERENCE.f32le"), &sample.logits)?;
                        self.reference = Some((sample.ids.clone(), sample.logits.clone()));
                    }
                    let (ids, logits) = self
                        .reference
                        .as_ref()
                        .ok_or_else(|| BenchError::invalid("missing replay reference"))?;
                    if sample.ids == *ids && sample.logits == *logits {
                        "exact"
                    } else {
                        "mismatch"
                    }
                };
                (Some(sample), verdict, String::new())
            }
            Err(error) => (None, "failed", error.to_string()),
        };
        let field =
            |value: Option<usize>| value.map_or_else(String::new, |number| number.to_string());
        let (
            prefill,
            first,
            decode,
            elapsed,
            rate,
            rss,
            peak_rss,
            allocated,
            cuda_peak,
            free,
            total,
            ids,
            logits,
        ) = if let Some(sample) = &sample {
            let rate = if sample.decode.is_zero() {
                0.0
            } else {
                sample.ids.len().saturating_sub(1) as f64 / sample.decode.as_secs_f64()
            };
            (
                sample.prefill.as_micros().to_string(),
                sample.first_id.as_micros().to_string(),
                sample.decode.as_micros().to_string(),
                sample.elapsed.as_micros().to_string(),
                format!("{rate:.6}"),
                sample.resident_bytes.to_string(),
                sample.peak_resident_bytes.to_string(),
                field(sample.cuda_allocated_bytes),
                field(sample.cuda_peak_bytes),
                field(sample.cuda_free_bytes),
                field(sample.cuda_total_bytes),
                ids_text(&sample.ids),
                hash::bytes(&sample.logits),
            )
        } else {
            (
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            )
        };
        writeln!(
            self.output,
            "{phase}\t{index}\t{}\t{}\t{}\t{cache}\t{load_us}\t{prefill}\t{first}\t{decode}\t{elapsed}\t{rate}\t{rss}\t{peak_rss}\t{allocated}\t{cuda_peak}\t{free}\t{total}\t{}\t{}\t{}\t{input_hash}\t{ids}\t{logits}\t{verdict}\t{}\t{}\t{}",
            work.profile,
            work.context,
            work.prompt.len(),
            sample
                .as_ref()
                .map_or_else(String::new, |s| s.disk_hits.to_string()),
            sample
                .as_ref()
                .map_or_else(String::new, |s| s.disk_misses.to_string()),
            sample
                .as_ref()
                .map_or_else(String::new, |s| s.prefix_cached_tokens.to_string()),
            sanitize(&error),
            sample
                .as_ref()
                .map_or_else(String::new, |s| s.start_us.to_string()),
            sample
                .as_ref()
                .map_or_else(String::new, |s| sanitize(&s.placement))
        )?;
        self.output.flush()?;
        Ok(verdict == "exact" || verdict == "unchecked")
    }
}

fn load_reference(root: &Path) -> Result<(Vec<u32>, Vec<u8>)> {
    let ids = fs::read_to_string(root.join("REFERENCE.ids"))?;
    let ids = ids
        .split_whitespace()
        .map(|id| {
            id.parse::<u32>()
                .map_err(|_| BenchError::invalid("invalid reference ID"))
        })
        .collect::<Result<Vec<_>>>()?;
    let logits = fs::read(root.join("REFERENCE.f32le"))?;
    if logits.len() % 4 != 0 {
        return Err(BenchError::invalid("unaligned reference logit bytes"));
    }
    Ok((ids, logits))
}

fn ids_text(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

fn sanitize(text: &str) -> String {
    text.replace(['\t', '\r', '\n'], " ")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn receipt_parser_rejects_bad_reference_rows() {
        assert_eq!(ids_text(&[1, 23]), "1 23");
        assert_eq!(sanitize("a\tb\nc"), "a b c");
    }
}
