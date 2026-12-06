//! Real loopback API verification against the pinned verified text checkpoint.
//!
//! Build the CLI binary and this example, then run:
//! api_verify <model.gguf> cpu-packed|cuda-f32|cuda-q16 <inference-bin> [long|concurrent]
//! This program loads the model once for library/API comparisons. It drops that
//! load before starting the CLI process for its separate readiness check.
//! The explicit long mode checks the 4096-token session without a CLI reload.
//! Concurrent mode compares one real CLI server with direct isolated oracle
//! results, then checks admission, delivery and workspace limits.

#[path = "api_verify/checks.rs"]
mod checks;
#[path = "api_verify/cli.rs"]
mod cli;
#[path = "api_verify/concurrent.rs"]
mod concurrent;
#[path = "api_verify/http.rs"]
mod http;
#[path = "api_verify/long.rs"]
mod long;
#[path = "api_verify/output_failure.rs"]
mod output_failure;

use std::{env, error::Error, io, path::PathBuf};

use inference_cli::server::{Server, ServerConfig, bind};
use inference_core::{CpuKernel, CudaCompute, Device, GenerationOptions, Model};

type VerifyResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
enum Profile {
    CpuPacked,
    CudaF32,
    CudaQ16,
}

impl Profile {
    fn parse(name: &str) -> VerifyResult<Self> {
        match name {
            "cpu-packed" => Ok(Self::CpuPacked),
            "cuda-f32" => Ok(Self::CudaF32),
            "cuda-q16" => Ok(Self::CudaQ16),
            _ => Err(io::Error::other("expected cpu-packed, cuda-f32 or cuda-q16").into()),
        }
    }

    fn device(self) -> Device {
        match self {
            Self::CpuPacked => Device::Cpu(CpuKernel::Avx2Packed),
            Self::CudaF32 => Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::F32,
            },
            Self::CudaQ16 => Device::Cuda {
                ordinal: 0,
                compute: CudaCompute::Q16,
            },
        }
    }
}

fn require(ok: bool, message: impl Into<String>) -> VerifyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::other(message.into()).into())
    }
}

fn options(max_new_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        max_new_tokens,
        ..Default::default()
    }
}

fn main() -> VerifyResult<()> {
    let mut args = env::args_os().skip(1);
    let model_path = PathBuf::from(args.next().ok_or("missing model path")?);
    let profile = Profile::parse(&args.next().ok_or("missing profile")?.to_string_lossy())?;
    let cli_path = PathBuf::from(args.next().ok_or("missing inference binary path")?);
    let mode = match args.next() {
        None => "default",
        Some(value) if value == "long" => "long",
        Some(value) if value == "concurrent" => "concurrent",
        Some(_) => {
            return Err(io::Error::other("expected optional long or concurrent mode").into());
        }
    };
    require(
        args.next().is_none(),
        "usage: api_verify <model.gguf> <profile> <inference-bin> [long|concurrent]",
    )?;
    if mode == "concurrent" {
        concurrent::run(&model_path, &cli_path, profile)?;
        println!("Concurrent API verification passed");
        return Ok(());
    }
    let long = mode == "long";
    {
        let model = Model::load_on(&model_path, profile.device())?;
        require(
            model.supports_chat(),
            "model has no verified text chat profile",
        )?;
        let context = if long { 4096 } else { 256 };
        require(
            model.context_limit() >= context,
            "model context is too small",
        )?;
        let listener = bind(0)?;
        let mut server = Server::new(
            &model,
            ServerConfig {
                model_id: if long { "api-long" } else { "api-verify" }.into(),
                context,
                generation: options(if long { 12 } else { 4 }),
            },
        )?;
        if long {
            long::run(&model, &mut server, &listener)?;
        } else {
            checks::run(&model, &mut server, &listener)?;
            output_failure::run(&model, &mut server, &listener)?;
        }
    }
    if !long {
        cli::readiness(&cli_path, &model_path, profile)?;
    }
    println!("API verification passed");
    Ok(())
}
