//! Original, local native inference for explicit GGUF model profiles.

#![deny(unsafe_op_in_unsafe_fn)]

mod cpu;
#[cfg(feature = "cpu-timing")]
pub mod cpu_timing;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda-timing")]
pub mod cuda_timing;
mod gguf;
mod lfm3;
mod ops;
mod qwen3;
mod runtime;
mod tokenizer;

pub use cpu::CpuKernel;
pub use runtime::{Generation, GenerationEvent, Model, Session};
pub use tokenizer::Tokenizer;

use std::{fmt, io};

/// Version shared by all client interfaces.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Explicit placement. CUDA never falls back to a CPU kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Device {
    Cpu(CpuKernel),
    Cuda(u32),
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
