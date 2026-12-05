//! Trained-checkpoint verification of incremental LFM3 chat and long context.
//!
//! Run from the repository root with the pinned LFM3-1.7B Q8_0 GGUF:
//! cargo run --release --locked --offline -p inference-core --example runtime_verify -- <model.gguf> chat scalar
//! cargo run --release --locked --offline -p inference-core --example runtime_verify -- <model.gguf> context avx2-packed
//! Add `--features cuda` and explicit `cuda-f32 cuda-q16` profiles for CUDA.
//! Context mode always computes a fresh scalar 4096-token oracle first.
//! Context-fingerprints mode emits the same checkpoints for comparison with
//! a sealed platform-specific receipt without rebuilding that oracle.

#[path = "runtime_verify/chat.rs"]
mod chat;
#[path = "runtime_verify/context.rs"]
mod context;
#[path = "runtime_verify/long_chat.rs"]
mod long_chat;

use std::{env, error::Error, io, path::PathBuf, time::Duration};

use inference_core::{CpuKernel, CudaCompute, Device};

type VerifyResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
struct Profile {
    name: &'static str,
    device: Device,
    tolerance: Option<f32>,
}

impl Profile {
    fn parse(name: &str) -> VerifyResult<Self> {
        let (name, device, tolerance) = match name {
            "scalar" => ("scalar", Device::Cpu(CpuKernel::Scalar), None),
            "avx2-packed" => ("avx2-packed", Device::Cpu(CpuKernel::Avx2Packed), None),
            "cuda-f32" => (
                "cuda-f32",
                Device::Cuda {
                    ordinal: 0,
                    compute: CudaCompute::F32,
                },
                Some(1e-4),
            ),
            "cuda-q16" => (
                "cuda-q16",
                Device::Cuda {
                    ordinal: 0,
                    compute: CudaCompute::Q16,
                },
                Some(1e-2),
            ),
            _ => return Err(io::Error::other(format!("unknown profile: {name}")).into()),
        };
        Ok(Self {
            name,
            device,
            tolerance,
        })
    }
}

fn require(ok: bool, message: impl Into<String>) -> VerifyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::other(message.into()).into())
    }
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn main() -> VerifyResult<()> {
    let mut args = env::args().skip(1);
    let path = PathBuf::from(args.next().ok_or_else(|| {
        io::Error::other("usage: runtime_verify <model.gguf> chat <profile> | long-chat <profile> | context [profiles...] | context-fingerprints [profiles...]\nprofiles: scalar, avx2-packed, cuda-f32, cuda-q16; context defaults to avx2-packed")
    })?);
    let mode = args.next().ok_or_else(|| {
        io::Error::other("missing chat, long-chat, context or context-fingerprints mode")
    })?;
    match mode.as_str() {
        "chat" | "long-chat" => {
            let profile = Profile::parse(
                &args
                    .next()
                    .ok_or_else(|| io::Error::other("chat requires one profile"))?,
            )?;
            require(args.next().is_none(), "chat accepts exactly one profile")?;
            if mode == "chat" {
                chat::run(&path, profile)
            } else {
                long_chat::run(&path, profile)
            }
        }
        "context" | "context-fingerprints" => {
            let names: Vec<_> = args.collect();
            let names = if names.is_empty() {
                vec!["avx2-packed".into()]
            } else {
                names
            };
            let mut profiles = Vec::new();
            for name in names {
                let profile = Profile::parse(&name)?;
                require(
                    mode != "context" || profile.name != "scalar",
                    "scalar is already the context oracle",
                )?;
                require(
                    !profiles.iter().any(|p: &Profile| p.name == profile.name),
                    "duplicate comparison profile",
                )?;
                profiles.push(profile);
            }
            if mode == "context" {
                context::run(&path, &profiles)
            } else {
                context::fingerprints(&path, &profiles)
            }
        }
        _ => Err(io::Error::other(
            "expected chat, long-chat, context or context-fingerprints mode",
        )
        .into()),
    }
}
