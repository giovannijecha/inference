//! Shared command-line model placement and generation parameters.

use std::{
    collections::HashSet,
    ffi::{OsStr, OsString},
    str::FromStr,
};

use inference_cli::server::SchedulingConfig;
use inference_core::{CpuConfig, CpuKernel, CudaCompute, Device, GenerationOptions};

use super::CliError;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Run,
    Chat,
    Serve,
}

pub(super) struct Options<'a> {
    pub(super) generation: GenerationOptions,
    pub(super) context: Option<usize>,
    pub(super) device: Device,
    pub(super) cpu_config: Option<CpuConfig>,
    pub(super) gpu_layers: Option<usize>,
    pub(super) draft: Option<&'a OsStr>,
    pub(super) system: Option<&'a str>,
    pub(super) port: u16,
    pub(super) model_id: Option<&'a str>,
    pub(super) scheduling: SchedulingConfig,
}

impl<'a> Options<'a> {
    pub(super) fn parse(args: &'a [OsString], mode: Mode) -> Result<Self, CliError> {
        let mut generation = GenerationOptions::default();
        if mode == Mode::Run {
            generation.max_new_tokens = 8;
        }
        let mut context = None;
        let mut system = None;
        let mut port = 8080;
        let mut model_id = None;
        let mut gpu_layers = None;
        let mut draft = None;
        let mut scheduling = SchedulingConfig::default();
        let mut kernel = None;
        let mut placement = None;
        let mut compute = None;
        let mut threads = None;
        let mut affinity = None;
        let mut seen = HashSet::new();
        let mut pairs = args.chunks_exact(2);
        for pair in &mut pairs {
            let key = pair[0].as_os_str();
            let value = pair[1].as_os_str();
            if !seen.insert(key) {
                return Err(CliError::Usage("Duplicate generation option."));
            }
            match key.to_str() {
                Some("--max-new-tokens") => generation.max_new_tokens = positive(value)?,
                Some("--context") => context = Some(positive(value)?),
                Some("--temperature") => {
                    generation.sampling.temperature = parse(value, "Temperature must be a number.")?
                }
                Some("--top-k") => {
                    generation.sampling.top_k =
                        parse(value, "Top-k must be a nonnegative integer.")?
                }
                Some("--top-p") => {
                    generation.sampling.top_p = parse(value, "Top-p must be a number.")?
                }
                Some("--seed") => {
                    generation.sampling.seed =
                        parse(value, "Seed must be a nonnegative 64-bit integer.")?
                }
                Some("--system") if mode == Mode::Chat => {
                    system = Some(
                        value
                            .to_str()
                            .ok_or(CliError::Usage("System message must be UTF-8."))?,
                    )
                }
                Some("--port") if mode == Mode::Serve => {
                    port = parse(value, "Port must be an integer between 0 and 65535.")?;
                }
                Some("--model-id") if mode == Mode::Serve => {
                    model_id = Some(
                        value
                            .to_str()
                            .ok_or(CliError::Usage("Model ID must be UTF-8."))?,
                    );
                }
                Some("--max-active") if mode == Mode::Serve => {
                    scheduling.max_active = positive(value)?
                }
                Some("--max-batch") if mode == Mode::Serve => {
                    scheduling.max_batch = positive(value)?
                }
                Some("--max-retained") if mode == Mode::Serve => {
                    scheduling.max_retained = positive(value)?
                }
                Some("--max-pending") if mode == Mode::Serve => {
                    scheduling.max_pending =
                        parse(value, "Pending limit must be a nonnegative integer.")?
                }
                Some("--workspace-mib") if mode == Mode::Serve => {
                    scheduling.workspace_mib = positive(value)?
                }
                Some("--prefill-quantum") if mode == Mode::Serve => {
                    scheduling.prefill_quantum = Some(positive(value)?)
                }
                Some("--timing") if mode == Mode::Serve => {
                    scheduling.timing = parse(value, "Timing must be true or false.")?
                }
                Some("--kernel") => {
                    kernel = Some(
                        value
                            .to_str()
                            .unwrap_or("")
                            .parse::<CpuKernel>()
                            .map_err(CliError::Usage)?,
                    )
                }
                Some("--threads") => threads = Some(positive(value)?),
                Some("--gpu-layers") => gpu_layers = Some(positive(value)?),
                Some("--draft") => draft = Some(value),
                Some("--affinity") => {
                    let list = value
                        .to_str()
                        .ok_or(CliError::Usage("CPU affinity must be UTF-8."))?;
                    let parsed = list
                        .split(',')
                        .map(str::parse::<usize>)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| {
                            CliError::Usage(
                                "CPU affinity must be comma-separated logical CPU indices.",
                            )
                        })?;
                    affinity = Some(parsed);
                }
                Some("--cuda-compute") => {
                    compute = Some(
                        value
                            .to_str()
                            .unwrap_or("")
                            .parse::<CudaCompute>()
                            .map_err(CliError::Usage)?,
                    )
                }
                Some("--device") => placement = Some(device(value)?),
                _ => return Err(CliError::Usage("Unknown generation option.")),
            }
        }
        if !pairs.remainder().is_empty() {
            return Err(CliError::Usage("Missing value for generation option."));
        }
        let device = match placement {
            Some(Device::Cuda { ordinal, .. }) => {
                if gpu_layers.is_none() && kernel.is_some() {
                    return Err(CliError::Usage("--kernel is only valid on the CPU."));
                }
                if gpu_layers.is_none() && (threads.is_some() || affinity.is_some()) {
                    return Err(CliError::Usage(
                        "CPU threads and affinity require CPU placement.",
                    ));
                }
                if gpu_layers.is_some() && compute.is_some_and(|mode| mode != CudaCompute::F32) {
                    return Err(CliError::Usage(
                        "Mixed placement requires F32 CUDA compute.",
                    ));
                }
                Device::Cuda {
                    ordinal,
                    compute: compute.unwrap_or_default(),
                }
            }
            _ => {
                if gpu_layers.is_some() {
                    return Err(CliError::Usage("--gpu-layers requires --device cuda."));
                }
                if compute.is_some() {
                    return Err(CliError::Usage("--cuda-compute is only valid on CUDA."));
                }
                Device::Cpu(kernel.unwrap_or_default())
            }
        };
        if affinity.is_some() && threads.is_none() {
            return Err(CliError::Usage("--affinity requires --threads."));
        }
        if threads.is_some_and(|count| count > 1) && kernel != Some(CpuKernel::Avx2Packed) {
            return Err(CliError::Usage(
                "Multicore CPU requires --kernel avx2-packed.",
            ));
        }
        let cpu_batch_limit = match device {
            Device::Cpu(CpuKernel::Avx2Packed) => 2,
            Device::Cpu(_) => 1,
            Device::Cuda { .. } => 8,
        };
        if scheduling.max_batch > scheduling.max_active || scheduling.max_batch > cpu_batch_limit {
            return Err(CliError::Usage(
                "Decode batching exceeds the active or selected backend limit.",
            ));
        }
        if scheduling.max_active == 1 && scheduling.prefill_quantum.is_some() {
            return Err(CliError::Usage(
                "Prefill quantum requires concurrent serving.",
            ));
        }
        let cpu_config = threads.or(gpu_layers.map(|_| 1)).map(|threads| CpuConfig {
            kernel: kernel.unwrap_or_default(),
            threads,
            affinity,
        });
        // Numeric sampling ranges independent of a concrete tokenizer can be
        // rejected before opening a model. The vocabulary check follows load.
        if !generation.sampling.temperature.is_finite() || generation.sampling.temperature < 0.0 {
            return Err(CliError::Usage(
                "Temperature must be finite and nonnegative.",
            ));
        }
        if !generation.sampling.top_p.is_finite()
            || generation.sampling.top_p <= 0.0
            || generation.sampling.top_p > 1.0
        {
            return Err(CliError::Usage("Top-p must be finite and within (0, 1]."));
        }
        Ok(Self {
            generation,
            context,
            device,
            cpu_config,
            gpu_layers,
            draft,
            system,
            port,
            model_id,
            scheduling,
        })
    }
}

fn parse<T: FromStr>(value: &OsStr, message: &'static str) -> Result<T, CliError> {
    value
        .to_str()
        .and_then(|value| value.parse().ok())
        .ok_or(CliError::Usage(message))
}

fn positive(value: &OsStr) -> Result<usize, CliError> {
    let message = "Generation options require a positive integer.";
    let value = parse(value, message)?;
    if value == 0 {
        return Err(CliError::Usage(message));
    }
    Ok(value)
}

fn device(value: &OsStr) -> Result<Device, CliError> {
    let name = value.to_str().unwrap_or("");
    match name {
        "cpu" => Ok(Device::Cpu(CpuKernel::Scalar)),
        "cuda" => Ok(Device::cuda(0)),
        _ => name
            .strip_prefix("cuda:")
            .and_then(|value| value.parse().ok())
            .map(Device::cuda)
            .ok_or(CliError::Usage("Device must be cpu or cuda[:index].")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_team_options_are_explicit_and_reject_cuda() {
        let parse = |values: &[&str]| {
            let args = values.iter().map(OsString::from).collect::<Vec<_>>();
            Options::parse(&args, Mode::Run).map(|options| options.cpu_config)
        };
        let configured = match parse(&[
            "--kernel",
            "avx2-packed",
            "--threads",
            "4",
            "--affinity",
            "2,4,6,8",
        ]) {
            Ok(Some(configured)) => configured,
            _ => panic!("expected a valid CPU configuration"),
        };
        assert_eq!(configured.kernel, CpuKernel::Avx2Packed);
        assert_eq!(configured.threads, 4);
        assert_eq!(configured.affinity, Some(vec![2, 4, 6, 8]));
        assert!(parse(&["--affinity", "0,1"]).is_err());
        assert!(parse(&["--threads", "0"]).is_err());
        assert!(parse(&["--device", "cuda", "--threads", "2"]).is_err());
    }

    #[test]
    fn packed_cpu_serving_accepts_only_two_decode_lanes() {
        let parse = |values: &[&str]| {
            let args = values.iter().map(OsString::from).collect::<Vec<_>>();
            Options::parse(&args, Mode::Serve).map(|_| ())
        };
        assert!(
            parse(&[
                "--kernel",
                "avx2-packed",
                "--max-active",
                "2",
                "--max-batch",
                "2"
            ])
            .is_ok()
        );
        assert!(
            parse(&[
                "--kernel",
                "avx2-packed",
                "--max-active",
                "3",
                "--max-batch",
                "3"
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--kernel",
                "scalar",
                "--max-active",
                "2",
                "--max-batch",
                "2"
            ])
            .is_err()
        );
        assert!(parse(&["--kernel", "avx2-packed", "--max-batch", "2"]).is_err());
    }
}
