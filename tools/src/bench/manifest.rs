//! Strict, versioned workload and provenance input.

use super::{BenchError, Result, hash};
use inference_engine::{CpuKernel, CudaCompute, Device, KvPrecision, LoadOptions, SpeculationMode};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

pub const VERSION: &str = "inference-micro-v1";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Cache {
    Cold,
    Primed,
    Restored,
}

pub struct Manifest {
    pub model: PathBuf,
    pub artifacts: Vec<(PathBuf, String)>,
    pub executable_hash: String,
    pub clock_trace: Option<(PathBuf, String)>,
    pub clock_class: String,
    pub device: Device,
    pub profile: String,
    pub context: usize,
    pub prompt: Vec<u32>,
    pub output_tokens: usize,
    pub warmups: usize,
    pub repetitions: usize,
    pub cache: Cache,
    pub load: LoadOptions,
}

impl Manifest {
    pub fn read(path: &Path) -> Result<Self> {
        if fs::metadata(path)?.len() > 16 * 1024 * 1024 {
            return Err(BenchError::invalid("manifest exceeds 16 MiB"));
        }
        Self::parse(&fs::read_to_string(path)?)
    }

    fn parse(source: &str) -> Result<Self> {
        let mut lines = source.lines();
        if lines.next() != Some(VERSION) {
            return Err(BenchError::invalid("unknown manifest version"));
        }
        let mut seen = HashSet::new();
        let mut model = None;
        let mut artifacts = Vec::new();
        let mut executable_hash = None;
        let mut clock_trace = None;
        let mut clock_class = None;
        let mut profile = None;
        let mut context = None;
        let mut prompt = None;
        let mut output_tokens = None;
        let mut warmups: Option<usize> = None;
        let mut repetitions = None;
        let mut cache = None;
        let mut load = LoadOptions {
            disk_cache_mib: Some(0),
            ..Default::default()
        };
        for line in lines {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<_> = line.split('\t').collect();
            let key = fields[0];
            if key != "artifact" && !seen.insert(key.to_owned()) {
                return Err(BenchError::invalid(format!(
                    "duplicate manifest field {key}"
                )));
            }
            let value = || -> Result<&str> {
                if fields.len() != 2 || fields[1].is_empty() {
                    return Err(BenchError::invalid(format!("invalid manifest field {key}")));
                }
                Ok(fields[1])
            };
            match key {
                "model" => model = Some(PathBuf::from(value()?)),
                "artifact" if fields.len() == 3 && valid_hash(fields[2]) => {
                    artifacts.push((PathBuf::from(fields[1]), fields[2].to_owned()));
                }
                "executable-sha256" => executable_hash = Some(checked_hash(value()?)?),
                "clock-trace" if fields.len() == 3 && valid_hash(fields[2]) => {
                    clock_trace = Some((PathBuf::from(fields[1]), fields[2].to_owned()));
                }
                "clock-class" => clock_class = Some(value()?.to_owned()),
                "profile" => profile = Some(value()?.to_owned()),
                "context" => context = Some(integer(value()?, key)?),
                "prompt-ids" => {
                    prompt = Some(
                        value()?
                            .split_whitespace()
                            .map(|id| integer(id, "prompt ID"))
                            .collect::<Result<Vec<u32>>>()?,
                    )
                }
                "output-tokens" => output_tokens = Some(integer(value()?, key)?),
                "warmups" => warmups = Some(integer(value()?, key)?),
                "repetitions" => repetitions = Some(integer(value()?, key)?),
                "cache" => {
                    cache = Some(match value()? {
                        "cold" => Cache::Cold,
                        "primed" => Cache::Primed,
                        "restored" => Cache::Restored,
                        _ => {
                            return Err(BenchError::invalid(
                                "cache must be cold, primed or restored",
                            ));
                        }
                    })
                }
                "seed" if value()? == "0" => {}
                "kv-precision" => {
                    load.kv_precision = Some(
                        value()?
                            .parse::<KvPrecision>()
                            .map_err(BenchError::invalid)?,
                    )
                }
                "vram-budget-mib" => {
                    load.vram_budget_bytes =
                        Some(integer::<usize>(value()?, key)?.saturating_mul(1 << 20))
                }
                "host-cache-mib" => {
                    load.host_cache_bytes =
                        Some(integer::<usize>(value()?, key)?.saturating_mul(1 << 20))
                }
                "speculation" => {
                    load.speculation = Some(
                        value()?
                            .parse::<SpeculationMode>()
                            .map_err(BenchError::invalid)?,
                    )
                }
                "max-batch" => load.max_batch = Some(integer(value()?, key)?),
                "mtp-depth" => load.mtp_depth = Some(integer(value()?, key)?),
                "disk-cache-dir" => load.disk_cache_dir = Some(PathBuf::from(value()?)),
                "disk-cache-mib" => load.disk_cache_mib = Some(integer(value()?, key)?),
                _ => {
                    return Err(BenchError::invalid(format!(
                        "unknown or malformed field {key}"
                    )));
                }
            }
        }
        let model = model.ok_or_else(|| BenchError::invalid("missing model"))?;
        let executable_hash =
            executable_hash.ok_or_else(|| BenchError::invalid("missing executable hash"))?;
        let profile = profile.ok_or_else(|| BenchError::invalid("missing profile"))?;
        let clock_class = clock_class.ok_or_else(|| BenchError::invalid("missing clock class"))?;
        let device = device(&profile)?;
        let context = context.ok_or_else(|| BenchError::invalid("missing context"))?;
        let prompt = prompt.ok_or_else(|| BenchError::invalid("missing prompt IDs"))?;
        let output_tokens =
            output_tokens.ok_or_else(|| BenchError::invalid("missing output budget"))?;
        let warmups = warmups.ok_or_else(|| BenchError::invalid("missing warmups"))?;
        let repetitions = repetitions.ok_or_else(|| BenchError::invalid("missing repetitions"))?;
        let cache = cache.ok_or_else(|| BenchError::invalid("missing cache state"))?;
        if !seen.contains("seed") {
            return Err(BenchError::invalid("missing fixed seed"));
        }
        if artifacts.is_empty() {
            return Err(BenchError::invalid("missing artifact hashes"));
        }
        if context == 0
            || prompt.is_empty()
            || output_tokens == 0
            || repetitions == 0
            || prompt
                .len()
                .checked_add(output_tokens)
                .is_none_or(|count| count > context)
        {
            return Err(BenchError::invalid(
                "invalid context, occupancy or repetition count",
            ));
        }
        if load.mtp_depth.is_some_and(|depth| depth > 3) {
            return Err(BenchError::invalid("MTP depth exceeds 3"));
        }
        if load.disk_cache_mib != Some(0) && load.disk_cache_dir.is_none() {
            return Err(BenchError::invalid(
                "disk cache budget requires an explicit directory",
            ));
        }
        if cache == Cache::Cold && load.disk_cache_mib != Some(0) {
            return Err(BenchError::invalid(
                "cold measurements require disk cache disabled",
            ));
        }
        if cache == Cache::Restored && load.disk_cache_mib == Some(0) {
            return Err(BenchError::invalid(
                "restored measurements require an explicit disk cache",
            ));
        }
        load.context = Some(context);
        let capacity = load.max_batch.get_or_insert(1);
        if !(1..=16).contains(capacity) || warmups.checked_add(repetitions).is_none() {
            return Err(BenchError::invalid("invalid batch or sample count"));
        }
        Ok(Self {
            model,
            artifacts,
            executable_hash,
            clock_trace,
            clock_class,
            device,
            profile,
            context,
            prompt,
            output_tokens,
            warmups,
            repetitions,
            cache,
            load,
        })
    }

    pub fn verify_hashes(&self) -> Result<()> {
        let actual = hash::file(&std::env::current_exe()?)?;
        if actual != self.executable_hash {
            return Err(BenchError::invalid("executable hash mismatch"));
        }
        self.verify_artifacts()
    }

    pub fn verify_artifacts(&self) -> Result<()> {
        let listed = self
            .artifacts
            .iter()
            .map(|(path, _)| fs::canonicalize(path))
            .collect::<std::result::Result<HashSet<_>, _>>()?;
        if listed.len() != self.artifacts.len() {
            return Err(BenchError::invalid("duplicate artifact path"));
        }
        let mut files = Vec::new();
        if self.model.is_dir() {
            enumerate(&self.model, &mut files)?;
        } else {
            files.push(self.model.clone());
            // GGUF split paths are numbered from one. Hash every part before loading.
            if let Some(name) = self.model.file_name().and_then(|n| n.to_str())
                && let Some((base, count)) = name
                    .strip_suffix(".gguf")
                    .and_then(|n| n.rsplit_once("-00001-of-"))
                && count.len() == 5
                && count.bytes().all(|b| b.is_ascii_digit())
            {
                let total = integer::<usize>(count, "shard count")?;
                if total > self.artifacts.len() {
                    return Err(BenchError::invalid("missing split artifact"));
                }
                for part in 2..=total {
                    files.push(
                        self.model
                            .with_file_name(format!("{base}-{part:05}-of-{count}.gguf")),
                    );
                }
            }
        }
        if files.is_empty()
            || files
                .iter()
                .any(|path| !fs::canonicalize(path).is_ok_and(|path| listed.contains(&path)))
        {
            return Err(BenchError::invalid("artifact list omits a model file"));
        }
        for (path, expected) in &self.artifacts {
            if hash::artifact(path)? != *expected {
                return Err(BenchError::invalid(format!(
                    "artifact hash mismatch: {}",
                    path.display()
                )));
            }
        }
        if let Some((path, expected)) = &self.clock_trace
            && hash::file(path)? != *expected
        {
            return Err(BenchError::invalid("clock trace hash mismatch"));
        }
        Ok(())
    }
}

fn enumerate(root: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            return Err(BenchError::invalid("model directory contains a symlink"));
        }
        if kind.is_dir() {
            enumerate(&path, files)?;
        } else if kind.is_file() {
            files.push(path);
        }
        if files.len() > 1_024 {
            return Err(BenchError::invalid("model directory has too many files"));
        }
    }
    Ok(())
}

fn valid_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn checked_hash(value: &str) -> Result<String> {
    if valid_hash(value) {
        Ok(value.to_owned())
    } else {
        Err(BenchError::invalid("invalid SHA-256"))
    }
}

fn integer<T: std::str::FromStr>(value: &str, name: &str) -> Result<T> {
    value
        .parse()
        .map_err(|_| BenchError::invalid(format!("invalid {name}")))
}

fn device(profile: &str) -> Result<Device> {
    match profile {
        "scalar" => Ok(Device::Cpu(CpuKernel::Scalar)),
        "avx2-packed" => Ok(Device::Cpu(CpuKernel::Avx2Packed)),
        "avx-vnni" => Ok(Device::Cpu(CpuKernel::AvxVnni)),
        "cuda-f32" => Ok(Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::F32,
        }),
        "cuda-balanced" => Ok(Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::Balanced,
        }),
        _ => Err(BenchError::invalid("unsupported profile")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
    #[test]
    fn manifest_requires_all_pins_and_version() {
        let source = format!(
            "{VERSION}\nmodel\tm.gguf\nartifact\tm.gguf\t{HASH}\nexecutable-sha256\t{HASH}\nprofile\tscalar\nclock-class\tfixed\ncontext\t8\nprompt-ids\t1 2\noutput-tokens\t2\nwarmups\t1\nrepetitions\t3\ncache\tcold\nseed\t0"
        );
        assert!(Manifest::parse(&source).is_ok());
        for extra in [
            "max-batch\t0",
            "context\t8",
            "max-batch\t17",
            "disk-cache-mib\t128",
        ] {
            assert!(Manifest::parse(&format!("{source}\n{extra}")).is_err());
        }
        assert!(Manifest::parse(&source.replace(VERSION, "unknown")).is_err());
        assert!(
            Manifest::parse(&source.replace("prompt-ids\t1 2", "prompt-ids\t1 2 3 4 5 6 7"))
                .is_err()
        );
    }
}
