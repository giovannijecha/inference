//! Explicit native CUDA placement; all model activation math stays on-device.

mod buffer;
mod context;
mod driver;
mod library;
mod operations;
#[cfg(feature = "cuda-timing")]
mod profiling;

use std::sync::Arc;

use buffer::Buffer;
use context::Context;

use crate::{DeviceMemory, Result, ops::WeightType};

pub(crate) struct Cuda {
    context: Arc<Context>,
}

impl Cuda {
    pub(crate) fn open(ordinal: u32) -> Result<Self> {
        Ok(Self {
            context: Context::open(ordinal)?,
        })
    }

    pub(crate) fn memory(&self) -> Result<DeviceMemory> {
        self.context.memory()
    }
}

pub(crate) struct Matrix {
    data: Buffer,
    kind: WeightType,
    columns: usize,
    rows: usize,
}

pub(crate) struct Conv {
    history: Buffer,
    taps: usize,
}

pub(crate) struct Kv {
    keys: Buffer,
    values: Buffer,
    context: usize,
}

#[cfg(test)]
mod tests;
