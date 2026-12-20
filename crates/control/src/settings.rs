//! Bounded JSONC settings for the native service.

use std::{
    collections::HashSet,
    fs, io,
    net::SocketAddrV4,
    path::{Path, PathBuf},
};

use crate::artifacts::ArtifactFile;
use inference_engine::{
    CpuConfig, CpuKernel, CudaCompute, Device, GenerationOptions,
    json::{self, Value},
};
use inference_server::SchedulingConfig;

#[derive(Clone, Debug)]
pub(crate) struct ModelEntry {
    pub id: String,
    pub path: PathBuf,
    pub context: Option<usize>,
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub files: Vec<ArtifactFile>,
    pub generation: GenerationOptions,
}

#[derive(Clone, Debug)]
pub(crate) struct Settings {
    pub path: PathBuf,
    pub source: String,
    pub listen: SocketAddrV4,
    pub allow_lan: bool,
    pub allow_remote_admin: bool,
    pub admin_token_file: PathBuf,
    pub inference_token_file: Option<PathBuf>,
    pub model_root: PathBuf,
    pub device: Device,
    pub cpu_config: Option<CpuConfig>,
    pub scheduling: SchedulingConfig,
    pub specified_limits: HashSet<String>,
    pub max_host_mib: Option<usize>,
    pub max_vram_mib: Option<usize>,
    pub disk_mib: Option<usize>,
    pub cache_path: Option<PathBuf>,
    pub cache_limit_mib: Option<usize>,
    pub models: Vec<ModelEntry>,
    pub generation: GenerationOptions,
}

impl Settings {
    pub(crate) fn load(path: &Path) -> io::Result<Self> {
        let metadata = fs::symlink_metadata(path)?;
        if !metadata.file_type().is_file() {
            return Err(invalid("settings must be a regular file"));
        }
        if metadata.len() > 1024 * 1024 {
            return Err(invalid("settings exceed 1 MiB"));
        }
        let raw = fs::read_to_string(path)?;
        Self::parse(path, &raw)
    }

    pub(crate) fn parse(path: &Path, raw: &str) -> io::Result<Self> {
        if raw.len() > 1024 * 1024 {
            return Err(invalid("settings exceed 1 MiB"));
        }
        let clean = crate::jsonc::strip_comments(raw)?;
        let value = json::parse_with_limits(&clean, 16, 20_000)?;
        let obj = object(&value, "settings")?;
        keys(
            obj,
            &[
                "version",
                "listen",
                "allow_lan",
                "allow_remote_admin",
                "admin_token_file",
                "inference_token_file",
                "model_root",
                "device",
                "kernel",
                "threads",
                "profile",
                "limits",
                "cache",
                "models",
                "defaults",
            ],
        )?;
        if obj.get("version").is_none() {
            return Err(invalid("settings version is required"));
        }
        if number(obj.get("version"), 1, 1, 1, "version")? != 1 {
            unreachable!()
        }
        let dir = crate::settings_path::parent_dir(path);
        let listen = string(obj.get("listen"), "127.0.0.1:8080", "listen")?
            .parse::<SocketAddrV4>()
            .map_err(|_| invalid("listen must be an IPv4 address and port"))?;
        let allow_lan = boolean(obj.get("allow_lan"), false, "allow_lan")?;
        let allow_remote_admin =
            boolean(obj.get("allow_remote_admin"), false, "allow_remote_admin")?;
        if !listen.ip().is_loopback() && !allow_lan {
            return Err(invalid("non-loopback listen requires allow_lan"));
        }
        if allow_remote_admin && !allow_lan {
            return Err(invalid("allow_remote_admin requires allow_lan"));
        }
        let admin_token_file = resolve(
            dir,
            string(
                obj.get("admin_token_file"),
                "private/admin.token",
                "admin_token_file",
            )?,
        )?;
        let inference_token_file = obj
            .get("inference_token_file")
            .map(|v| string(Some(v), "", "inference_token_file").and_then(|s| resolve(dir, s)))
            .transpose()?;
        if allow_lan && inference_token_file.is_none() {
            return Err(invalid("LAN requires inference_token_file"));
        }
        if inference_token_file.as_ref() == Some(&admin_token_file) {
            return Err(invalid("admin and inference tokens must be distinct files"));
        }
        let model_root = resolve(dir, string(obj.get("model_root"), "weights", "model_root")?)?;
        let device_name = string(obj.get("device"), "cpu", "device")?;
        let profile = string(obj.get("profile"), "balanced", "profile")?;
        if !matches!(profile, "strict" | "balanced") {
            return Err(invalid("profile must be strict or balanced"));
        }
        let cpu_kernel = if device_name == "cpu" {
            let kernel = obj
                .get("kernel")
                .map(|v| {
                    string(Some(v), "", "kernel")
                        .and_then(|s| s.parse::<CpuKernel>().map_err(invalid))
                })
                .transpose()?;
            Some(kernel.unwrap_or(if profile == "strict" {
                CpuKernel::Scalar
            } else if CpuKernel::AvxVnni.is_available() {
                CpuKernel::AvxVnni
            } else {
                CpuKernel::Scalar
            }))
        } else {
            if obj.get("kernel").is_some() || obj.get("threads").is_some() {
                return Err(invalid("kernel and threads require CPU device"));
            }
            None
        };
        let threads = optional_number(obj.get("threads"), 1, "threads")?;
        if threads.is_some_and(|n| n > 256) {
            return Err(invalid("threads must be at most 256"));
        }
        if threads.is_some_and(|n| n > 1)
            && !matches!(cpu_kernel, Some(CpuKernel::Avx2Packed | CpuKernel::AvxVnni))
        {
            return Err(invalid("multicore CPU requires a packed kernel"));
        }
        let cpu_config = cpu_kernel.and_then(|kernel| {
            threads.map(|threads| CpuConfig {
                kernel,
                threads,
                affinity: None,
            })
        });
        let device = if let Some(kernel) = cpu_kernel {
            Device::Cpu(kernel)
        } else {
            let ordinal = device_name
                .strip_prefix("cuda:")
                .ok_or_else(|| invalid("device must be cpu or cuda:N"))?
                .parse::<u32>()
                .map_err(|_| invalid("invalid CUDA device ordinal"))?;
            Device::Cuda {
                ordinal,
                compute: if profile == "strict" {
                    CudaCompute::F32
                } else {
                    CudaCompute::Balanced
                },
            }
        };
        let limits = obj.get("limits").map(|v| object(v, "limits")).transpose()?;
        if let Some(v) = limits {
            keys(
                v,
                &[
                    "host_mib",
                    "vram_mib",
                    "workspace_mib",
                    "disk_mib",
                    "max_active",
                    "max_pending",
                    "max_batch",
                ],
            )?;
        }
        let specified_limits: HashSet<String> = limits
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        let scheduling = SchedulingConfig {
            max_active: number(
                limits.and_then(|m| m.get("max_active")),
                1,
                1,
                16,
                "max_active",
            )?,
            max_pending: number(
                limits.and_then(|m| m.get("max_pending")),
                16,
                0,
                64,
                "max_pending",
            )?,
            max_batch: number(
                limits.and_then(|m| m.get("max_batch")),
                1,
                1,
                16,
                "max_batch",
            )?,
            workspace_mib: number(
                limits.and_then(|m| m.get("workspace_mib")),
                8192,
                1,
                16384,
                "workspace_mib",
            )?,
            ..SchedulingConfig::default()
        };
        if specified_limits.contains("max_batch")
            && specified_limits.contains("max_active")
            && scheduling.max_batch > scheduling.max_active
        {
            return Err(invalid("max_batch exceeds max_active"));
        }
        let max_host_mib = optional_number(limits.and_then(|m| m.get("host_mib")), 1, "host_mib")?;
        let max_vram_mib = optional_number(limits.and_then(|m| m.get("vram_mib")), 1, "vram_mib")?;
        let disk_mib = optional_number(limits.and_then(|m| m.get("disk_mib")), 1, "disk_mib")?;
        let cache = obj.get("cache").map(|v| object(v, "cache")).transpose()?;
        if let Some(v) = cache {
            keys(v, &["path", "limit_mib"])?;
        }
        let cache_path = cache
            .and_then(|c| c.get("path"))
            .map(|v| string(Some(v), "", "cache.path").and_then(|s| resolve(dir, s)))
            .transpose()?;
        let cache_limit_mib =
            optional_number(cache.and_then(|c| c.get("limit_mib")), 0, "cache.limit_mib")?;
        let defaults = obj
            .get("defaults")
            .map(|v| object(v, "defaults"))
            .transpose()?;
        if let Some(v) = defaults {
            keys(
                v,
                &[
                    "context",
                    "max_new_tokens",
                    "temperature",
                    "top_k",
                    "top_p",
                    "seed",
                ],
            )?;
        }
        let default_context = optional_number(
            defaults.and_then(|d| d.get("context")),
            1,
            "defaults.context",
        )?;
        let generation = generation(defaults, GenerationOptions::default())?;
        let mut models = Vec::new();
        let mut seen = HashSet::new();
        if let Some(value) = obj.get("models") {
            let entries = value
                .as_array()
                .ok_or_else(|| invalid("models must be an array"))?;
            if entries.len() > 256 {
                return Err(invalid("too many models"));
            }
            for entry in entries {
                let m = object(entry, "model")?;
                keys(
                    m,
                    &[
                        "id",
                        "path",
                        "context",
                        "repo",
                        "revision",
                        "files",
                        "max_new_tokens",
                        "temperature",
                        "top_k",
                        "top_p",
                        "seed",
                    ],
                )?;
                let id = string(m.get("id"), "", "model.id")?;
                if id.is_empty()
                    || id.len() > 128
                    || !id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
                    || !seen.insert(id.to_owned())
                {
                    return Err(invalid("invalid or duplicate model ID"));
                }
                let model_path = string(m.get("path"), "", "model.path")?;
                let path = resolve(dir, model_path)?;
                if !path.starts_with(&model_root) {
                    return Err(invalid("model path must be inside model_root"));
                }
                if path.exists()
                    && model_root.exists()
                    && !path.canonicalize()?.starts_with(model_root.canonicalize()?)
                {
                    return Err(invalid("model path escapes model_root"));
                }
                let repo = m
                    .get("repo")
                    .map(|v| string(Some(v), "", "model.repo").map(str::to_owned))
                    .transpose()?;
                let revision = m
                    .get("revision")
                    .map(|v| string(Some(v), "", "model.revision").map(str::to_owned))
                    .transpose()?;
                let mut files = Vec::new();
                if let Some(value) = m.get("files") {
                    for file in value
                        .as_array()
                        .ok_or_else(|| invalid("model.files must be an array"))?
                    {
                        let f = object(file, "model file")?;
                        keys(f, &["name", "sha256"])?;
                        files.push(ArtifactFile {
                            name: string(f.get("name"), "", "model.file.name")?.to_owned(),
                            sha256: string(f.get("sha256"), "", "model.file.sha256")?.to_owned(),
                        });
                    }
                }
                if repo.is_some() != revision.is_some()
                    || files.is_empty() && (repo.is_some() || revision.is_some())
                {
                    return Err(invalid("pulled model requires repo, revision and files"));
                }
                models.push(ModelEntry {
                    id: id.into(),
                    path,
                    context: optional_number(m.get("context"), 1, "model.context")?
                        .or(default_context),
                    repo,
                    revision,
                    files,
                    generation: self::generation(Some(m), generation)?,
                });
            }
        }
        Ok(Self {
            path: path.to_owned(),
            source: raw.to_owned(),
            listen,
            allow_lan,
            allow_remote_admin,
            admin_token_file,
            inference_token_file,
            model_root,
            device,
            cpu_config,
            scheduling,
            specified_limits,
            max_host_mib,
            max_vram_mib,
            disk_mib,
            cache_path,
            cache_limit_mib,
            models,
            generation,
        })
    }
}

fn object<'a>(
    v: &'a Value<'_>,
    name: &str,
) -> io::Result<&'a std::collections::BTreeMap<String, Value<'a>>> {
    v.as_object()
        .ok_or_else(|| invalid(format!("{name} must be an object")))
}
fn keys(obj: &std::collections::BTreeMap<String, Value<'_>>, allowed: &[&str]) -> io::Result<()> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid(format!("unknown settings key: {key}")));
        }
    }
    Ok(())
}
fn string<'a>(v: Option<&'a Value<'_>>, default: &'a str, name: &str) -> io::Result<&'a str> {
    v.map(|v| {
        v.as_str()
            .ok_or_else(|| invalid(format!("{name} must be a string")))
    })
    .unwrap_or(Ok(default))
}
fn boolean(v: Option<&Value<'_>>, default: bool, name: &str) -> io::Result<bool> {
    v.map(|v| {
        v.as_bool()
            .ok_or_else(|| invalid(format!("{name} must be a boolean")))
    })
    .unwrap_or(Ok(default))
}
fn number(
    v: Option<&Value<'_>>,
    default: usize,
    min: usize,
    max: usize,
    name: &str,
) -> io::Result<usize> {
    let n = v
        .map(|v| {
            v.as_usize()
                .ok_or_else(|| invalid(format!("{name} must be a nonnegative integer")))
        })
        .unwrap_or(Ok(default))?;
    if !(min..=max).contains(&n) {
        return Err(invalid(format!("{name} must be within {min}..={max}")));
    }
    Ok(n)
}
fn optional_number(v: Option<&Value<'_>>, min: usize, name: &str) -> io::Result<Option<usize>> {
    v.map(|v| number(Some(v), 0, min, usize::MAX, name))
        .transpose()
}
fn generation(
    obj: Option<&std::collections::BTreeMap<String, Value<'_>>>,
    mut options: GenerationOptions,
) -> io::Result<GenerationOptions> {
    let get = |key| obj.and_then(|m| m.get(key));
    options.max_new_tokens = number(
        get("max_new_tokens"),
        options.max_new_tokens,
        1,
        usize::MAX,
        "max_new_tokens",
    )?;
    options.sampling.top_k = number(get("top_k"), options.sampling.top_k, 0, usize::MAX, "top_k")?;
    options.sampling.seed = get("seed")
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| invalid("seed must be an unsigned integer"))
        })
        .transpose()?
        .unwrap_or(options.sampling.seed);
    options.sampling.temperature = get("temperature")
        .map(|v| {
            v.as_f64()
                .filter(|v| *v >= 0.0)
                .ok_or_else(|| invalid("temperature must be finite and nonnegative"))
        })
        .transpose()?
        .unwrap_or(options.sampling.temperature);
    options.sampling.top_p = get("top_p")
        .map(|v| {
            v.as_f64()
                .filter(|v| *v > 0.0 && *v <= 1.0)
                .ok_or_else(|| invalid("top_p must be within (0, 1]"))
        })
        .transpose()?
        .unwrap_or(options.sampling.top_p);
    Ok(options)
}
fn resolve(dir: &Path, raw: &str) -> io::Result<PathBuf> {
    if raw.is_empty() {
        return Err(invalid("path must not be empty"));
    }
    let path = Path::new(raw);
    Ok(if path.is_absolute() {
        path.to_owned()
    } else {
        dir.join(path)
    })
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(test)]
#[path = "settings_tests.rs"]
mod tests;
