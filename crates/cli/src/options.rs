//! Shared command-line model placement and generation parameters.

use std::{
    collections::HashSet,
    ffi::{OsStr, OsString},
    str::FromStr,
};

use inference_core::{CpuKernel, CudaCompute, Device, GenerationOptions};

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
    pub(super) system: Option<&'a str>,
    pub(super) port: u16,
    pub(super) model_id: &'a str,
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
        let mut model_id = "lfm3-1.7b-q8_0";
        let mut kernel = None;
        let mut placement = None;
        let mut compute = None;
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
                    model_id = value
                        .to_str()
                        .ok_or(CliError::Usage("Model ID must be UTF-8."))?;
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
                if kernel.is_some() {
                    return Err(CliError::Usage("--kernel is only valid on the CPU."));
                }
                Device::Cuda {
                    ordinal,
                    compute: compute.unwrap_or_default(),
                }
            }
            _ => {
                if compute.is_some() {
                    return Err(CliError::Usage("--cuda-compute is only valid on CUDA."));
                }
                Device::Cpu(kernel.unwrap_or_default())
            }
        };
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
            system,
            port,
            model_id,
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
