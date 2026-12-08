//! Explicit native CUDA placement; all model activation math stays on-device.

mod arena;
mod attention;
mod buffer;
mod cohort;
mod cohort_projection;
mod context;
mod dispatch;
mod driver;
mod graph;
mod library;
mod mellum;
mod normalization;
mod operations;
#[cfg(feature = "cuda-timing")]
mod profiling;
mod projections;
mod quantized;
#[cfg(test)]
mod rotary;
mod routed;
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
    pending_weights: Mutex<Option<Box<WeightBatch>>>,
    #[cfg(test)]
    rotary_tables: Mutex<Vec<rotary::Table>>,
    #[cfg(test)]
    strict_scores: Mutex<Option<Buffer>>,
    #[cfg(test)]
    warp_routes: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    pub(crate) routed_probe_tile: std::sync::atomic::AtomicUsize,
}

impl Cuda {
    pub(crate) fn upload_hidden(
        &self,
        destination: &mut buffer::Buffer,
        source: &[f32],
    ) -> Result<()> {
        destination.upload_f32(source)
    }

    pub(crate) fn open(ordinal: u32, compute: CudaCompute) -> Result<Self> {
        Ok(Self {
            context: Context::open(ordinal)?,
            packing: Mutex::new(None),
            compute,
            pending_weights: Mutex::new(None),
            #[cfg(test)]
            rotary_tables: Mutex::new(Vec::new()),
            #[cfg(test)]
            strict_scores: Mutex::new(None),
            #[cfg(test)]
            warp_routes: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            routed_probe_tile: std::sync::atomic::AtomicUsize::new(32),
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
    #[cfg(test)]
    q4_sums: Buffer,
    flags: Buffer,
}

pub(crate) struct Matrix {
    data: MatrixStorage,
    #[cfg(test)]
    q4_panels: bool,
    kind: WeightType,
    columns: usize,
    rows: usize,
}

impl Matrix {
    fn scale_pointer(&self) -> u64 {
        self.data.pointer() + (self.rows.next_multiple_of(16) * self.columns) as u64
    }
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
