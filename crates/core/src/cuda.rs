//! Explicit native CUDA placement; all model activation math stays on-device.

mod arena;
mod buffer;
mod context;
mod dispatch;
mod driver;
mod graph;
mod library;
mod operations;
#[cfg(feature = "cuda-timing")]
mod profiling;
mod projections;

use std::sync::{Arc, Mutex};

use buffer::Buffer;
use context::Context;

use crate::{DeviceMemory, Result, ops::WeightType};

pub(crate) struct Cuda {
    context: Arc<Context>,
    packing: Mutex<Option<ActivationPacking>>,
}

impl Cuda {
    pub(crate) fn open(ordinal: u32) -> Result<Self> {
        Ok(Self {
            context: Context::open(ordinal)?,
            packing: Mutex::new(None),
        })
    }

    pub(crate) fn memory(&self) -> Result<DeviceMemory> {
        self.context.memory()
    }
}

struct ActivationPacking {
    capacity: usize,
    digits: Buffer,
    scales: Buffer,
    residuals: Buffer,
    flags: Buffer,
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
    capacity: usize,
}

pub(crate) struct Logits {
    values: Buffer,
    partials: Buffer,
    selected: Buffer,
    blocks: usize,
}

#[cfg(test)]
mod tests;
