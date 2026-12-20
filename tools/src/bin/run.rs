//! Raw model generation for development diagnostics.

use inference_engine::{
    ComputeProfile, CpuConfig, CpuKernel, CudaCompute, Device, GenerationOptions, KvPrecision,
    LoadOptions, Model, SpeculationMode,
};
use std::{
    collections::HashSet,
    env,
    ffi::OsString,
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
};

struct Args {
    model: PathBuf,
    prompt: String,
    generation: GenerationOptions,
    context: Option<usize>,
    device: Device,
    cpu: Option<CpuConfig>,
    load: LoadOptions,
}

fn main() -> ExitCode {
    let words: Vec<_> = env::args_os().skip(1).collect();
    let args = match Args::parse(&words) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message} Run inference-tools run --help.");
            return ExitCode::from(2);
        }
    };
    match execute(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn execute(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let model = if let Some(cpu) = args.cpu {
        Model::load_cpu(&args.model, cpu)?
    } else {
        Model::load_on_configured(&args.model, args.device, args.load)?
    };
    let context = args
        .context
        .unwrap_or_else(|| 256.min(model.context_limit()));
    let result = model.generate_with(&args.prompt, args.generation, context)?;
    io::stdout().lock().write_all(result.text.as_bytes())?;
    Ok(())
}

impl Args {
    fn parse(words: &[OsString]) -> Result<Self, String> {
        if words.len() < 2 {
            return Err("Usage: run MODEL.gguf PROMPT [options]".into());
        }
        let prompt = words[1].to_str().ok_or("Prompt must be UTF-8")?.to_owned();
        let mut generation = GenerationOptions {
            max_new_tokens: 8,
            ..Default::default()
        };
        let mut context = None;
        let mut load = LoadOptions::default();
        let mut placement = None;
        let mut kernel = None;
        let mut profile = None;
        let mut compute = None;
        let mut threads = None;
        let mut affinity = None;
        let mut seen = HashSet::new();
        let mut pairs = words[2..].chunks_exact(2);
        for pair in &mut pairs {
            let key = pair[0].to_str().ok_or("Option names must be UTF-8")?;
            let value = pair[1].to_str().ok_or("Option values must be UTF-8")?;
            if !seen.insert(key) {
                return Err("Duplicate generation option".into());
            }
            match key {
                "--max-new-tokens" => generation.max_new_tokens = positive(value)?,
                "--context" => context = Some(positive(value)?),
                "--temperature" => generation.sampling.temperature = number(value, "temperature")?,
                "--top-k" => generation.sampling.top_k = number(value, "top-k")?,
                "--top-p" => generation.sampling.top_p = number(value, "top-p")?,
                "--seed" => generation.sampling.seed = number(value, "seed")?,
                "--device" => placement = Some(device(value)?),
                "--kernel" => kernel = Some(value.parse::<CpuKernel>().map_err(str::to_owned)?),
                "--cuda-compute" => {
                    compute = Some(value.parse::<CudaCompute>().map_err(str::to_owned)?)
                }
                "--profile" => {
                    profile = Some(value.parse::<ComputeProfile>().map_err(str::to_owned)?)
                }
                "--threads" => threads = Some(positive(value)?),
                "--affinity" => {
                    affinity = Some(
                        value
                            .split(',')
                            .map(|v| number(v, "affinity"))
                            .collect::<Result<Vec<usize>, _>>()?,
                    );
                }
                "--kv-precision" => {
                    load.kv_precision = if value == "auto" {
                        None
                    } else {
                        Some(value.parse::<KvPrecision>().map_err(str::to_owned)?)
                    }
                }
                "--vram-budget-mib" => {
                    load.vram_budget_bytes = Some(positive(value)?.saturating_mul(1 << 20))
                }
                "--host-cache-mib" => {
                    load.host_cache_bytes =
                        Some(number::<usize>(value, "host-cache-mib")?.saturating_mul(1 << 20))
                }
                "--disk-cache-dir" if !value.is_empty() => load.disk_cache_dir = Some(value.into()),
                "--disk-cache-mib" => load.disk_cache_mib = Some(number(value, "disk-cache-mib")?),
                "--speculation" => {
                    load.speculation =
                        Some(value.parse::<SpeculationMode>().map_err(str::to_owned)?)
                }
                "--mtp-depth" => {
                    let depth = number::<usize>(value, "mtp-depth")?;
                    if depth > 3 {
                        return Err("MTP draft depth must be 0..=3".into());
                    }
                    load.mtp_depth = Some(depth);
                }
                _ => return Err(format!("Unknown generation option: {key}")),
            }
        }
        if !pairs.remainder().is_empty() {
            return Err("Missing value for generation option".into());
        }
        if profile.is_some() && compute.is_some() {
            return Err("Use either --profile or --cuda-compute".into());
        }
        if !generation.sampling.temperature.is_finite() || generation.sampling.temperature < 0.0 {
            return Err("Temperature must be finite and nonnegative".into());
        }
        if !generation.sampling.top_p.is_finite()
            || !(0.0..=1.0).contains(&generation.sampling.top_p)
            || generation.sampling.top_p == 0.0
        {
            return Err("Top-p must be finite and within (0, 1]".into());
        }
        let device = match placement {
            Some(Device::Cuda { ordinal, .. }) => {
                if kernel.is_some() || threads.is_some() || affinity.is_some() {
                    return Err("CPU kernel, threads and affinity require CPU placement".into());
                }
                let selected = match (compute, profile) {
                    (Some(compute), _) => compute,
                    (_, Some(ComputeProfile::Strict)) => CudaCompute::F32,
                    _ => CudaCompute::Balanced,
                };
                Device::Cuda {
                    ordinal,
                    compute: selected,
                }
            }
            _ => {
                if compute.is_some() {
                    return Err("--cuda-compute requires CUDA".into());
                }
                let selected = match (kernel, profile) {
                    (Some(kernel), _) => kernel,
                    (_, Some(ComputeProfile::Strict)) => CpuKernel::Scalar,
                    (_, Some(ComputeProfile::Balanced)) => CpuKernel::AvxVnni,
                    _ if CpuKernel::AvxVnni.is_available() => CpuKernel::AvxVnni,
                    _ => CpuKernel::Scalar,
                };
                Device::Cpu(selected)
            }
        };
        if affinity.is_some() && threads.is_none() {
            return Err("--affinity requires --threads".into());
        }
        let cpu = threads.map(|threads| CpuConfig {
            kernel: match device {
                Device::Cpu(kernel) => kernel,
                _ => unreachable!(),
            },
            threads,
            affinity,
        });
        load.context = context;
        load.max_batch = Some(1);
        Ok(Self {
            model: PathBuf::from(&words[0]),
            prompt,
            generation,
            context,
            device,
            cpu,
            load,
        })
    }
}

fn number<T: std::str::FromStr>(value: &str, name: &str) -> Result<T, String> {
    value.parse().map_err(|_| format!("Invalid {name}"))
}

fn positive(value: &str) -> Result<usize, String> {
    let value = number(value, "positive integer")?;
    if value == 0 {
        Err("Generation options require a positive integer".into())
    } else {
        Ok(value)
    }
}

fn device(value: &str) -> Result<Device, String> {
    match value {
        "cpu" => Ok(Device::Cpu(CpuKernel::Scalar)),
        "cuda" => Ok(Device::cuda(0)),
        _ => value
            .strip_prefix("cuda:")
            .and_then(|ordinal| ordinal.parse::<u32>().ok())
            .map(Device::cuda)
            .ok_or_else(|| "Device must be cpu or cuda[:index]".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(flags: &[&str]) -> Result<Args, String> {
        let mut words = vec![OsString::from("model.gguf"), OsString::from("A")];
        words.extend(flags.iter().map(|value| OsString::from(*value)));
        Args::parse(&words)
    }

    #[test]
    fn rejects_invalid_sampling_before_model_open() {
        for flags in [
            &["--temperature", "NaN"][..],
            &["--temperature", "-1"],
            &["--top-p", "0"],
            &["--top-p", "1.1"],
            &["--seed", "-1"],
            &["--seed", "1", "--seed", "2"],
            &["--system", "Guide"],
        ] {
            assert!(parse(flags).is_err(), "{flags:?}");
        }
    }
}
