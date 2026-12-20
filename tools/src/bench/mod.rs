//! Versioned, local-only benchmark and exact replay support.

pub mod hash;
pub mod manifest;
pub mod measure;
#[allow(dead_code)] // Shared with CPU benchmark binaries; this library uses memory only.
mod os;
pub mod receipt;

use std::{error::Error, fmt, io};

pub type Result<T> = std::result::Result<T, BenchError>;

#[derive(Debug)]
pub struct BenchError(String);

impl BenchError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for BenchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl Error for BenchError {}

impl From<io::Error> for BenchError {
    fn from(error: io::Error) -> Self {
        Self(error.to_string())
    }
}

impl From<inference_engine::Error> for BenchError {
    fn from(error: inference_engine::Error) -> Self {
        Self(error.to_string())
    }
}
