//! Original, local native inference for explicit GGUF model profiles.

#![deny(unsafe_op_in_unsafe_fn)]

mod chat_template;
mod conversation;
mod cpu;
#[cfg(feature = "cpu-timing")]
pub mod cpu_timing;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda-timing")]
pub mod cuda_timing;
mod generation;
mod gguf;
mod lfm3;
mod limits;
mod mellum;
mod ops;
mod runtime;
mod sampling;
mod stream;
mod tokenizer;
mod weights;

#[cfg(test)]
#[allow(dead_code)] // Shared support also has CLI-only helpers.
#[path = "../tests/support/mod.rs"]
mod test_support;

pub use conversation::{Conversation, TurnPhase};
pub use cpu::{CpuConfig, CpuKernel};
pub use generation::{Generation, GenerationEvent, GenerationOptions, StopReason, StreamEvent};
pub use runtime::{DecodeMode, DecodeStep, Model, Session, WorkspaceMemory};
pub use sampling::SamplingOptions;
pub use tokenizer::Tokenizer;

use std::{fmt, io};

/// Version shared by all client interfaces.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Arithmetic used by Q8_0 projections on CUDA. Sequence state and logits
/// remain F32 in every profile. Reduced-precision profiles are opt-in.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CudaCompute {
    #[default]
    F32,
    /// Dynamic 16-bit activation values, encoded as two signed INT8 planes.
    Q16,
}

impl CudaCompute {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q16 => "q16",
        }
    }
}

impl std::str::FromStr for CudaCompute {
    type Err = &'static str;

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
        match name {
            "f32" => Ok(Self::F32),
            "q16" => Ok(Self::Q16),
            _ => Err("CUDA compute must be f32 or q16"),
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
    /// CUDA with the full F32 activation profile.
    pub const fn cuda(ordinal: u32) -> Self {
        Self::Cuda {
            ordinal,
            compute: CudaCompute::F32,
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
