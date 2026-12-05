//! Original, local CPU inference for explicit GGUF model profiles.

#![deny(unsafe_op_in_unsafe_fn)]

mod cpu;
#[cfg(feature = "cpu-timing")]
pub mod cpu_timing;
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

pub type Result<T> = std::result::Result<T, Error>;

/// A model I/O, compatibility, or inference error.
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Invalid(String),
    Unsupported(String),
}

impl Error {
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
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
