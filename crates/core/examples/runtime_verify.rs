//! Trained-checkpoint verification of incremental LFM3 chat and long context.
//!
//! Run from the repository root with the pinned LFM3-1.7B Q8_0 GGUF:
//! cargo run --release --locked --offline -p inference-core --example runtime_verify -- <model.gguf> chat scalar
//! cargo run --release --locked --offline -p inference-core --example runtime_verify -- <model.gguf> context avx2-packed
//! Add `--features cuda` and explicit `cuda-f32 cuda-q16` profiles for CUDA.
//! Context mode always computes a fresh scalar 4096-token oracle first.
//! Context-fingerprints mode emits the same checkpoints for comparison with
//! a sealed platform-specific receipt without rebuilding that oracle.

#[cfg(feature = "cuda")]
#[path = "runtime_verify/batch.rs"]
mod batch;
#[path = "runtime_verify/chat.rs"]
mod chat;
#[path = "runtime_verify/context.rs"]
mod context;
#[path = "runtime_verify/long_chat.rs"]
mod long_chat;
#[path = "runtime_verify/long_context.rs"]
mod long_context;
#[path = "runtime_verify/raw.rs"]
mod raw;

use std::{env, error::Error, io, path::PathBuf, time::Duration};

use inference_core::{CpuConfig, CpuKernel, CudaCompute, Device, Model};

type VerifyResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone)]
struct Profile {
    name: String,
    device: Device,
    tolerance: Option<f32>,
    threads: usize,
    affinity: Option<Vec<usize>>,
    gpu_layers: Option<usize>,
}

impl Profile {
    fn parse(name: &str) -> VerifyResult<Self> {
        let (selection, affinity) = name
            .split_once('@')
            .map_or((name, None), |(profile, cpus)| (profile, Some(cpus)));
        let (selection, threads) = selection
            .split_once(':')
            .map_or((selection, 1), |(profile, count)| {
                (profile, count.parse::<usize>().unwrap_or(0))
            });
        let gpu_layers = selection
            .strip_prefix("mixed-")
            .map(str::parse::<usize>)
            .transpose()?;
        if gpu_layers == Some(0) {
            return Err(io::Error::other("mixed placement needs GPU layers").into());
        }
        let (device, tolerance) = match selection {
            "scalar" if threads == 1 => (Device::Cpu(CpuKernel::Scalar), None),
            "avx2-packed" if threads > 0 => (Device::Cpu(CpuKernel::Avx2Packed), None),
            _ if gpu_layers.is_some() && threads > 0 => (Device::cuda(0), Some(1e-4)),
            "cuda-f32" => (
                Device::Cuda {
                    ordinal: 0,
                    compute: CudaCompute::F32,
                },
                Some(1e-4),
            ),
            "cuda-q16" => (
                Device::Cuda {
                    ordinal: 0,
                    compute: CudaCompute::Q16,
                },
                Some(1e-2),
            ),
            _ => return Err(io::Error::other(format!("unknown profile: {name}")).into()),
        };
        if (threads != 1 || affinity.is_some())
            && selection != "avx2-packed"
            && gpu_layers.is_none()
        {
            return Err(io::Error::other("thread count and affinity require avx2-packed").into());
        }
        if selection != "avx2-packed" && selection != name && gpu_layers.is_none() {
            return Err(io::Error::other("profile suffixes require avx2-packed").into());
        }
        let affinity = affinity
            .map(|list| {
                list.split(',')
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        Ok(Self {
            name: name.to_owned(),
            device,
            tolerance,
            threads,
            affinity,
            gpu_layers,
        })
    }

    fn load(&self, path: &std::path::Path) -> VerifyResult<Model> {
        if let Some(layers) = self.gpu_layers {
            return Ok(Model::load_mixed(
                path,
                CpuConfig {
                    kernel: CpuKernel::Avx2Packed,
                    threads: self.threads,
                    affinity: self.affinity.clone(),
                },
                0,
                layers,
            )?);
        }
        if self.threads > 1 || self.affinity.is_some() {
            let kernel = match self.device {
                Device::Cpu(kernel) => kernel,
                _ => unreachable!(),
            };
            Ok(Model::load_cpu(
                path,
                CpuConfig {
                    kernel,
                    threads: self.threads,
                    affinity: self.affinity.clone(),
                },
            )?)
        } else {
            Ok(Model::load_on(path, self.device)?)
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

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn main() -> VerifyResult<()> {
    let mut args = env::args().skip(1);
    let path = PathBuf::from(args.next().ok_or_else(|| {
        io::Error::other("usage: runtime_verify <model.gguf> chat <profile> | long-chat <profile> | context [profiles...] | context-fingerprints [profiles...] | batch <cuda-profile> [repetitions] [warmups] [forward|reverse]\nprofiles: scalar, avx2-packed[:N][@CPU,...], cuda-f32, cuda-q16; context defaults to avx2-packed")
    })?);
    let mode = args.next().ok_or_else(|| {
        io::Error::other("missing chat, long-chat, context, context-fingerprints or batch mode")
    })?;
    match mode.as_str() {
        "raw-generate" => {
            let profile = Profile::parse(&args.next().ok_or("missing raw profile")?)?;
            let capacity = args.next().ok_or("missing raw capacity")?.parse()?;
            let manifest = PathBuf::from(args.next().ok_or("missing raw manifest")?);
            let output = PathBuf::from(args.next().ok_or("missing raw destination")?);
            require(args.next().is_none(), "unexpected raw generation argument")?;
            raw::run(&path, profile, capacity, &manifest, &output)
        }
        "long-context-diff" => {
            let capacity = args.next().ok_or("missing populated capacity")?.parse()?;
            let reference = PathBuf::from(args.next().ok_or("missing reference anchor")?);
            let actual = PathBuf::from(args.next().ok_or("missing candidate anchor")?);
            let profile = Profile::parse(&args.next().ok_or("missing candidate profile")?)?;
            require(args.next().is_none(), "unexpected long comparison argument")?;
            long_context::diff(&path, capacity, &reference, &actual, &profile)
        }
        "long-context-capture" | "long-context-ids" => {
            let capacity = args.next().ok_or("missing populated capacity")?.parse()?;
            let profile = if mode == "long-context-capture" {
                Some(Profile::parse(
                    &args.next().ok_or("missing capture profile")?,
                )?)
            } else {
                None
            };
            let output = PathBuf::from(args.next().ok_or("missing capture destination")?);
            require(args.next().is_none(), "unexpected long probe argument")?;
            long_context::capture(&path, capacity, profile, &output)
        }
        "long-context-replay" => {
            let capacity = args
                .next()
                .ok_or("long-context-replay requires a capacity")?
                .parse()?;
            let anchor = PathBuf::from(
                args.next()
                    .ok_or("long-context-replay requires an anchor")?,
            );
            let profile = Profile::parse(
                &args
                    .next()
                    .ok_or("long-context-replay requires a profile")?,
            )?;
            let output = args.next().map(PathBuf::from);
            require(
                args.next().is_none(),
                "unexpected long-context-replay arguments",
            )?;
            long_context::replay(&path, capacity, &anchor, profile, output.as_deref())
        }
        "long-context" => {
            let capacity = args
                .next()
                .ok_or("long-context requires a capacity")?
                .parse()?;
            let first =
                Profile::parse(&args.next().ok_or("long-context requires a first profile")?)?;
            let second = Profile::parse(
                &args
                    .next()
                    .ok_or("long-context requires a second profile")?,
            )?;
            let output = args.next().map(PathBuf::from);
            require(args.next().is_none(), "unexpected long-context arguments")?;
            long_context::run(&path, capacity, first, second, output.as_deref())
        }
        #[cfg(feature = "cuda")]
        "batch" => {
            let profile = Profile::parse(&args.next().ok_or("batch requires a CUDA profile")?)?;
            let repetitions = args
                .next()
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(3);
            let warmups = args
                .next()
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(1);
            let reverse = match args.next().as_deref() {
                None | Some("forward") => false,
                Some("reverse") => true,
                _ => return Err("batch order must be forward or reverse".into()),
            };
            require(
                args.next().is_none(),
                "batch accepts profile, repetitions, warmups and order",
            )?;
            batch::run(&path, profile, repetitions, warmups, reverse)
        }
        #[cfg(not(feature = "cuda"))]
        "batch" => Err("batch requires the cuda build feature".into()),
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
            "expected chat, long-chat, context, context-fingerprints or batch mode",
        )
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threaded_profiles_are_explicit() {
        let profile = Profile::parse("avx2-packed:8@0,1,10,11,12,13,22,23").unwrap();
        assert_eq!(profile.device, Device::Cpu(CpuKernel::Avx2Packed));
        assert_eq!(profile.threads, 8);
        assert_eq!(profile.affinity, Some(vec![0, 1, 10, 11, 12, 13, 22, 23]));
        assert!(Profile::parse("scalar:8").is_err());
        assert!(Profile::parse("cuda-f32@0,1").is_err());
        assert!(Profile::parse("avx2-packed:0").is_err());
    }
}
