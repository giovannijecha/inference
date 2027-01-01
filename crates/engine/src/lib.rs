//! Original, local native inference for explicit GGUF model profiles.

#![deny(unsafe_op_in_unsafe_fn)]

mod arch;
mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
mod execution;
mod format;
pub mod json;
pub mod kv;
mod ops;
mod page_cache;
mod placement;
mod prompt;
mod runtime;
mod tokenizer;
pub mod tools;

#[cfg(test)]
#[allow(dead_code)] // Shared support also has CLI-only helpers.
#[path = "../tests/support/mod.rs"]
mod test_support;

#[cfg(feature = "cpu-timing")]
pub use cpu::device::timing as cpu_timing;
pub use cpu::{CpuConfig, CpuKernel};
#[cfg(feature = "cuda-timing")]
pub use cuda::device::timing as cuda_timing;
pub use execution::{
    DecodeMode, sampling::SamplingOptions, speculative::SpeculationMode, workspace::WorkspaceMemory,
};
pub use kv::{DiskCacheStats, KvPrecision, PagedKvPool, PrefixCacheStats, sha256::Sha256};
pub use placement::LoadOptions;
pub use prompt::{CompiledSchema, JsonConstraint};
pub use runtime::file_hash::{
    LARGE_FILE_CACHE_WINDOW_BYTES, sha256_file, sha256_file_hex, sha256_hex, sha256_large_file,
    sha256_large_file_hex,
};
pub use runtime::generation::{
    Generation, GenerationEvent, GenerationOptions, StopReason, StreamEvent,
};
pub use runtime::hardware::{device_capacity, machine_profile};
pub use runtime::{BatchLane, ConstrainedTurn, DecodeStep, Model, Session};
pub use runtime::{Conversation, TurnPhase};
pub use tokenizer::Tokenizer;

use std::{fmt, io};

/// Version shared by all client interfaces.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Explicit numerical execution profile surfaced in API responses, `/health`,
/// and evaluation receipts. `Balanced` is the certified default; `Strict`
/// remains explicitly available for exact-F32 verification and baselines.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ComputeProfile {
    Strict,
    #[default]
    Balanced,
}

impl ComputeProfile {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Balanced => "balanced",
        }
    }
}

impl std::str::FromStr for ComputeProfile {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "strict" => Ok(Self::Strict),
            "balanced" => Ok(Self::Balanced),
            _ => Err("profile must be strict or balanced"),
        }
    }
}

/// Arithmetic used by projections and attention on CUDA. `Balanced` is the
/// certified default; `F32` (`strict`) remains available for verification.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CudaCompute {
    F32,
    /// Hardware-FMA fast PTX with single-pass Q8_1 INT8 MMA, BF16 MMA and F16 KV.
    #[default]
    Balanced,
}

impl CudaCompute {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Balanced => "balanced",
        }
    }
}

impl std::str::FromStr for CudaCompute {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "f32" => Ok(Self::F32),
            "balanced" => Ok(Self::Balanced),
            _ => Err("CUDA compute must be f32 or balanced"),
        }
    }
}

/// Explicit placement and arithmetic. CUDA never falls back to a CPU kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Device {
    Cpu(CpuKernel),
    Cuda { ordinal: u32, compute: CudaCompute },
}

impl Device {
    /// CUDA with the default certified `Balanced` compute profile.
    pub const fn cuda(ordinal: u32) -> Self {
        Self::Cuda {
            ordinal,
            compute: CudaCompute::Balanced,
        }
    }
}

impl Default for Device {
    fn default() -> Self {
        Self::Cpu(CpuKernel::Scalar)
    }
}

/// CUDA allocation accounting in bytes. Free/total refer to the whole device;
/// allocated/peak_allocated count buffers owned by this loaded model.
#[derive(Clone, Copy, Debug)]
pub struct DeviceMemory {
    pub allocated: usize,
    pub peak_allocated: usize,
    pub free: usize,
    pub total: usize,
}

pub type Result<T> = std::result::Result<T, Error>;

/// A model I/O, compatibility, or inference error.
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Invalid(String),
    Unsupported(String),
    Device(String),
}

impl Error {
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }

    #[cfg(feature = "cuda")]
    fn device(message: impl Into<String>) -> Self {
        Self::Device(message.into())
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "model I/O: {error}"),
            Self::Invalid(message) => write!(f, "invalid input or checkpoint: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported checkpoint or request: {message}"),
            Self::Device(message) => write!(f, "native device: {message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}
