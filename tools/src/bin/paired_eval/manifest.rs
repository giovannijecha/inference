use std::{
    fs,
    net::SocketAddrV4,
    path::{Path, PathBuf},
};

use inference_engine::{CpuKernel, CudaCompute, Device, KvPrecision, LoadOptions};
use inference_tools::bench::{BenchError, Result, hash};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Cache {
    Cold,
    Restored,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    Stream,
    Aggregate,
}

pub struct Work {
    pub sealed: bool,
    pub model: PathBuf,
    pub prompt_hash: String,
    pub expected_a_hash: String,
    pub expected_b_hash: String,
    pub artifacts: Vec<(PathBuf, String)>,
    pub prompts: Vec<Vec<u32>>,
    pub expected_a: Vec<Vec<u32>>,
    pub expected_b: Vec<Vec<u32>>,
    pub needles: Option<Vec<Vec<u32>>>,
    pub context: usize,
    pub output_tokens: usize,
    pub parallel: usize,
    pub warmups: usize,
    pub warmup_ms: usize,
    pub min_burst_ms: usize,
    pub cache: Cache,
    pub wire: Wire,
    pub endpoint: SocketAddrV4,
    pub slot_prefix: String,
    pub device: Device,
    pub load: LoadOptions,
    pub clock_class: String,
    pub reference_binary: PathBuf,
    pub reference_hash: String,
    pub settings: PathBuf,
    pub settings_hash: String,
    pub manifest_hash: String,
}

impl Work {
    pub fn read(path: &Path) -> Result<Self> {
        if fs::metadata(path)?.len() > 1024 * 1024 {
            return Err(invalid("manifest exceeds 1 MiB"));
        }
        let text = fs::read_to_string(path)?;
        let mut lines = text.lines();
        let sealed = match lines.next() {
            Some("inference-paired-v1") => true,
            Some("inference-paired-bootstrap-v1") => false,
            _ => return Err(invalid("unknown paired manifest version")),
        };
        let mut fields = std::collections::BTreeMap::new();
        let mut artifacts = Vec::new();
        for line in lines {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<_> = line.split('\t').collect();
            if parts.first() == Some(&"artifact") && parts.len() == 3 {
                artifacts.push((absolute(parts[1])?, checked_hash(parts[2])?));
            } else if parts.len() == 2 && fields.insert(parts[0], parts[1]).is_none() {
                // Every other field is single-valued.
            } else {
                return Err(invalid("duplicate or malformed paired field"));
            }
        }
        let get = |key| {
            fields
                .get(key)
                .copied()
                .ok_or_else(|| invalid(format!("missing {key}")))
        };
        let model = absolute(get("model")?)?;
        let prompt_path = absolute(get("prompt-ids")?)?;
        let prompt_hash = checked_hash(get("prompt-sha256")?)?;
        let expected_path = if sealed {
            Some(absolute(get("expected-ids")?)?)
        } else {
            None
        };
        let expected_hash = if sealed {
            Some(checked_hash(get("expected-sha256")?)?)
        } else {
            None
        };
        let reference_path = if sealed {
            Some(absolute(get("reference-ids")?)?)
        } else {
            None
        };
        let reference_ids_hash = if sealed {
            Some(checked_hash(get("reference-ids-sha256")?)?)
        } else {
            None
        };
        let context = number(get("context")?)?;
        let output_tokens = number(get("output-tokens")?)?;
        let parallel = number(get("parallel")?)?;
        let warmups = number(get("warmups")?)?;
        let min_burst_ms = if sealed {
            number(get("min-burst-ms")?)?
        } else {
            0
        };
        let cache = match get("cache")? {
            "cold" => Cache::Cold,
            "restored" => Cache::Restored,
            _ => return Err(invalid("cache must be cold or restored")),
        };
        let wire = match get("wire")? {
            "stream" => Wire::Stream,
            "aggregate" => Wire::Aggregate,
            _ => return Err(invalid("wire must be stream or aggregate")),
        };
        let disk_cache_dir = fields
            .get("disk-cache-dir")
            .map(|value| absolute(value))
            .transpose()?;
        let endpoint: SocketAddrV4 = get("endpoint")?
            .parse()
            .map_err(|_| invalid("endpoint must be an IPv4 loopback host:port"))?;
        if !endpoint.ip().is_loopback() {
            return Err(invalid("reference endpoint must use loopback"));
        }
        let slot_prefix = get("slot-prefix")?.to_owned();
        if slot_prefix.is_empty()
            || !slot_prefix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err(invalid("unsafe slot prefix"));
        }
        let profile = get("profile")?;
        let device = match profile {
            "cuda-balanced" => Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::Balanced,
            },
            "cuda-f32" => Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::F32,
            },
            "avx2-packed" => Device::Cpu(CpuKernel::Avx2Packed),
            _ => return Err(invalid("unsupported paired profile")),
        };
        let clock_class = get("clock-class")?.to_owned();
        if clock_class.is_empty() || clock_class.chars().any(|c| matches!(c, '\n' | '\r' | '\t')) {
            return Err(invalid("invalid clock class"));
        }
        let reference_binary = absolute(get("reference-binary")?)?;
        let reference_hash = checked_hash(get("reference-sha256")?)?;
        let settings = absolute(get("settings")?)?;
        let settings_hash = checked_hash(get("settings-sha256")?)?;
        let prompts = read_ids(&prompt_path, &prompt_hash)?;
        let expected_a = if let (Some(path), Some(hash)) = (&expected_path, &expected_hash) {
            read_ids(path, hash)?
        } else {
            Vec::new()
        };
        let expected_b = if let (Some(path), Some(hash)) = (&reference_path, &reference_ids_hash) {
            read_ids(path, hash)?
        } else {
            Vec::new()
        };
        let needles = match (fields.get("needle-ids"), fields.get("needle-sha256")) {
            (Some(path), Some(sha)) => Some(read_ids(&absolute(path)?, &checked_hash(sha)?)?),
            (None, None) => None,
            _ => return Err(invalid("needle file and SHA-256 must be supplied together")),
        };
        if ![1, 4, 16].contains(&parallel)
            || !(2..=4096).contains(&output_tokens)
            || warmups > 4
            || (sealed && min_burst_ms == 0)
            || context == 0
            || prompts.len() != parallel
            || (sealed && (expected_a.len() != parallel || expected_b.len() != parallel))
        {
            return Err(invalid(
                "invalid parallelism, output budget, warmups or lane count",
            ));
        }
        for (index, prompt) in prompts.iter().enumerate() {
            if prompt.len() < 2
                || prompt
                    .len()
                    .checked_add(output_tokens)
                    .is_none_or(|n| n > context)
                || (sealed
                    && (expected_a[index].len() != output_tokens
                        || expected_b[index].len() != output_tokens))
            {
                return Err(invalid("invalid prompt occupancy or expected output count"));
            }
        }
        if needles.as_ref().is_some_and(|rows| rows.len() != parallel) {
            return Err(invalid("needle lane count differs from parallelism"));
        }
        if cache == Cache::Cold {
            let first: std::collections::BTreeSet<_> = prompts.iter().map(|ids| ids[0]).collect();
            if first.len() != parallel {
                return Err(invalid(
                    "cold lanes must start with distinct IDs to avoid shared-prefix reuse",
                ));
            }
        }
        if cache == Cache::Restored
            && (disk_cache_dir.is_none() || prompts.iter().any(|ids| prefix_len(ids) < 1024))
        {
            return Err(invalid(
                "restored mode needs SSD directory and >=1024-token prefix per lane",
            ));
        }
        if sealed && context >= 131_072 && cache == Cache::Cold {
            return Err(invalid(
                "long-context ABBA requires restored mode; cold prefill is a separate 1-2-run capture",
            ));
        }
        let kv_precision = if get("kv-precision")? == "auto" {
            None
        } else {
            Some(
                get("kv-precision")?
                    .parse::<KvPrecision>()
                    .map_err(invalid)?,
            )
        };
        let load = LoadOptions {
            context: Some(context),
            kv_precision,
            disk_cache_dir: disk_cache_dir.clone(),
            disk_cache_mib: Some(if cache == Cache::Restored {
                number(get("disk-cache-mib")?)?
            } else {
                0
            }),
            max_batch: Some(parallel),
            ..Default::default()
        };
        let load = match (fields.get("host-mib"), fields.get("vram-mib")) {
            (Some(host), Some(device)) => {
                let host = number(host)?
                    .checked_mul(1 << 20)
                    .ok_or_else(|| invalid("host budget overflow"))?;
                let device = number(device)?
                    .checked_mul(1 << 20)
                    .ok_or_else(|| invalid("VRAM budget overflow"))?;
                load.with_service_limits(host, device)
            }
            (None, None) => load,
            _ => return Err(invalid("host-mib and vram-mib must be supplied together")),
        };
        let known = [
            "model",
            "prompt-ids",
            "prompt-sha256",
            "expected-ids",
            "expected-sha256",
            "reference-ids",
            "reference-ids-sha256",
            "needle-ids",
            "needle-sha256",
            "context",
            "output-tokens",
            "parallel",
            "warmups",
            "warmup-ms",
            "min-burst-ms",
            "cache",
            "wire",
            "disk-cache-dir",
            "disk-cache-mib",
            "endpoint",
            "slot-prefix",
            "profile",
            "kv-precision",
            "host-mib",
            "vram-mib",
            "clock-class",
            "reference-binary",
            "reference-sha256",
            "settings",
            "settings-sha256",
        ];
        if fields.keys().any(|key| !known.contains(key))
            || artifacts.is_empty()
            || artifacts.len() > 512
        {
            return Err(invalid("unknown field or invalid artifact count"));
        }
        if !artifacts
            .iter()
            .any(|(path, _)| path == &model || path.starts_with(&model))
        {
            return Err(invalid("model path is absent from sealed artifact list"));
        }
        let work = Self {
            sealed,
            model,
            prompt_hash,
            expected_a_hash: expected_hash.unwrap_or_default(),
            expected_b_hash: reference_ids_hash.unwrap_or_default(),
            artifacts,
            prompts,
            expected_a,
            expected_b,
            needles,
            context,
            output_tokens,
            parallel,
            warmups,
            warmup_ms: fields
                .get("warmup-ms")
                .map(|s| number(s))
                .transpose()?
                .unwrap_or(0),
            min_burst_ms,
            cache,
            wire,
            endpoint,
            slot_prefix,
            device,
            load,
            clock_class,
            reference_binary,
            reference_hash,
            settings,
            settings_hash,
            manifest_hash: hash::file(path)?,
        };
        Ok(work)
    }

    pub fn verify_hashes(&self) -> Result<()> {
        for (path, expected) in &self.artifacts {
            if hash::artifact(path)? != *expected {
                return Err(invalid(format!("artifact changed: {}", path.display())));
            }
        }
        if hash::file(&self.reference_binary)? != self.reference_hash {
            return Err(invalid("reference binary hash changed"));
        }
        if hash::file(&self.settings)? != self.settings_hash {
            return Err(invalid("settings hash changed"));
        }
        Ok(())
    }

    pub fn verify_output(&self, arm: char, index: usize, ids: &[u32]) -> Result<()> {
        if self.sealed {
            let expected = if arm == 'A' {
                &self.expected_a[index]
            } else {
                &self.expected_b[index]
            };
            if ids != expected {
                return Err(invalid(format!(
                    "arm {arm} lane {index} differs from its sealed expected IDs"
                )));
            }
        }
        if let Some(needles) = &self.needles {
            let needle = &needles[index];
            if !ids.windows(needle.len()).any(|window| window == needle) {
                return Err(invalid(format!(
                    "lane {index} missed its sealed needle answer"
                )));
            }
        }
        Ok(())
    }
}

pub fn prefix_len(ids: &[u32]) -> usize {
    ((ids.len() - 1) / 16) * 16
}

fn read_ids(path: &Path, expected_hash: &str) -> Result<Vec<Vec<u32>>> {
    if fs::metadata(path)?.len() > 32 * 1024 * 1024 || hash::file(path)? != expected_hash {
        return Err(invalid(format!(
            "ID file oversized or hash mismatch: {}",
            path.display()
        )));
    }
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    if lines.next() != Some("inference-ids-v1") {
        return Err(invalid("unknown ID file version"));
    }
    let mut result = Vec::new();
    for (index, line) in lines.enumerate() {
        let (lane, ids) = line
            .split_once('\t')
            .ok_or_else(|| invalid("malformed ID lane"))?;
        if lane.parse::<usize>().ok() != Some(index) {
            return Err(invalid("ID lanes must be consecutive from zero"));
        }
        let ids = ids
            .split_whitespace()
            .map(|id| id.parse::<u32>().map_err(|_| invalid("invalid token ID")))
            .collect::<Result<Vec<_>>>()?;
        if ids.is_empty() {
            return Err(invalid("empty ID lane"));
        }
        result.push(ids);
    }
    Ok(result)
}

fn absolute(value: &str) -> Result<PathBuf> {
    let path = PathBuf::from(value);
    if !path.is_absolute() {
        return Err(invalid("paired paths must be absolute"));
    }
    Ok(path)
}
fn checked_hash(value: &str) -> Result<String> {
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("invalid SHA-256"));
    }
    Ok(value.to_ascii_lowercase())
}
fn number(value: &str) -> Result<usize> {
    value.parse().map_err(|_| invalid("invalid integer"))
}
fn invalid(message: impl Into<String>) -> BenchError {
    BenchError::invalid(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sealed_manifest_keeps_arm_fixtures_separate_and_accepts_auto_kv() {
        let dir = std::env::temp_dir().join(format!("paired-manifest-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.gguf");
        let reference = dir.join("llama-server");
        let settings = dir.join("settings.jsonc");
        let prompt = dir.join("prompt.ids");
        let a = dir.join("a.ids");
        let b = dir.join("b.ids");
        for path in [&model, &reference, &settings] {
            fs::write(path, b"fixture").unwrap();
        }
        fs::write(&prompt, "inference-ids-v1\n0\t1 2\n").unwrap();
        fs::write(&a, "inference-ids-v1\n0\t3 4\n").unwrap();
        fs::write(&b, "inference-ids-v1\n0\t5 6\n").unwrap();
        let manifest = dir.join("work.tsv");
        let source = format!(
            "inference-paired-v1\nmodel\t{}\nartifact\t{}\t{}\nprompt-ids\t{}\nprompt-sha256\t{}\nexpected-ids\t{}\nexpected-sha256\t{}\nreference-ids\t{}\nreference-ids-sha256\t{}\ncontext\t4608\noutput-tokens\t2\nparallel\t1\nwarmups\t0\nmin-burst-ms\t1\ncache\tcold\nwire\taggregate\nendpoint\t127.0.0.1:18096\nslot-prefix\tfixture\nprofile\tcuda-balanced\nkv-precision\tauto\nclock-class\t14001\nreference-binary\t{}\nreference-sha256\t{}\nsettings\t{}\nsettings-sha256\t{}\n",
            model.display(),
            model.display(),
            hash::file(&model).unwrap(),
            prompt.display(),
            hash::file(&prompt).unwrap(),
            a.display(),
            hash::file(&a).unwrap(),
            b.display(),
            hash::file(&b).unwrap(),
            reference.display(),
            hash::file(&reference).unwrap(),
            settings.display(),
            hash::file(&settings).unwrap()
        );
        fs::write(&manifest, source).unwrap();
        let work = Work::read(&manifest).unwrap();
        assert_eq!(work.load.kv_precision, None);
        work.verify_output('A', 0, &[3, 4]).unwrap();
        work.verify_output('B', 0, &[5, 6]).unwrap();
        assert!(work.verify_output('B', 0, &[3, 4]).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
