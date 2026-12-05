//! Explicit native CUDA placement; all model activation math stays on-device.

mod arena;
mod buffer;
mod context;
mod dispatch;
mod driver;
mod graph;
mod library;
mod normalization;
mod operations;
#[cfg(feature = "cuda-timing")]
mod profiling;
mod projections;
mod quantized;
mod scale_plane;
mod scale_stage;
mod weights;

use std::sync::{Arc, Mutex};

use buffer::Buffer;
use context::Context;
use weights::{MatrixStorage, WeightBatch};

use crate::{CudaCompute, DeviceMemory, Result, ops::WeightType};

pub(crate) struct Cuda {
    context: Arc<Context>,
    packing: Mutex<Option<Packing>>,
    compute: CudaCompute,
    scale_scratch: Mutex<Option<Box<Buffer>>>,
    pending_weights: Mutex<Option<Box<WeightBatch>>>,
}

impl Cuda {
    pub(crate) fn open(ordinal: u32, compute: CudaCompute) -> Result<Self> {
        Ok(Self {
            context: Context::open(ordinal)?,
            packing: Mutex::new(None),
            compute,
            scale_scratch: Mutex::new(None),
            pending_weights: Mutex::new(None),
        })
    }

    pub(crate) fn memory(&self) -> Result<DeviceMemory> {
        self.context.memory()
    }

    fn quant_planes(&self) -> usize {
        match self.compute {
            CudaCompute::F32 => 0,
            CudaCompute::Q16 => 2,
        }
    }
}

enum Packing {
    Strict(ActivationPacking),
    Quantized(QuantPacking),
}

struct QuantPacking {
    capacity: usize,
    digits: Buffer,
    scales: Buffer,
    flags: Buffer,
}

struct ActivationPacking {
    capacity: usize,
    digits: Buffer,
    scales: Buffer,
    residuals: Buffer,
    flags: Buffer,
}

pub(crate) struct Matrix {
    data: MatrixStorage,
    kind: WeightType,
    columns: usize,
    rows: usize,
    compressed_scales: bool,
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
