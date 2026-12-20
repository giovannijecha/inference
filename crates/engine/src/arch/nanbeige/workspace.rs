//! Per-session KV state and reusable scratch workspaces for `nanbeige`.

use super::weights::Network;
use crate::{Error, Result, cpu::Cpu, ops::Ops};

#[cfg(feature = "cuda")]
use {
    super::cuda_pool::SharedPagedPool,
    crate::{
        cuda::kv::PageLease,
        cuda::{
            Cuda,
            device::{buffer::Buffer, graph::Graph},
        },
        runtime::kv::BLOCK_TOKENS,
    },
    std::sync::{Arc, Mutex},
};

pub(crate) struct CpuKvLayer {
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
}

pub(crate) struct CpuWorkspace {
    pub(crate) context: usize,
    pub(crate) kv: Vec<CpuKvLayer>,
    pub(crate) hidden: Vec<f32>,
    pub(crate) normed: Vec<f32>,
    pub(crate) branch: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attended: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) rotations: <Cpu as Ops>::Rotations,
    pub(crate) ids: <Cpu as Ops>::Ids,
    pub(crate) logits: <Cpu as Ops>::Logits,
    pub(crate) tile_cap: usize,
}

impl CpuWorkspace {
    pub(crate) fn tile_capacity(&self) -> usize {
        self.tile_cap
    }
}

impl Network<Cpu> {
    pub(crate) fn workspace(&self, context: usize) -> Result<Box<CpuWorkspace>> {
        if context == 0 || context > self.config.context {
            return Err(Error::invalid(format!(
                "context {context} outside 1..={}",
                self.config.context
            )));
        }
        let cfg = &self.config;
        let tile_cap = self.device.tile_size(context).capacity;
        let kvw = cfg.heads.kv_width();
        let qw = cfg.heads.query_width();
        let kv = (0..cfg.logical_layers())
            .map(|_| CpuKvLayer {
                k: vec![0.0; context * kvw],
                v: vec![0.0; context * kvw],
            })
            .collect();
        Ok(Box::new(CpuWorkspace {
            context,
            kv,
            hidden: vec![0.0; tile_cap * cfg.width],
            normed: vec![0.0; tile_cap * cfg.width],
            branch: vec![0.0; tile_cap * cfg.width],
            q: vec![0.0; tile_cap * qw],
            k: vec![0.0; tile_cap * kvw],
            v: vec![0.0; tile_cap * kvw],
            attended: vec![0.0; tile_cap * qw],
            gate: vec![0.0; tile_cap * cfg.hidden],
            up: vec![0.0; tile_cap * cfg.hidden],
            rotations: self
                .device
                .rotation_buffer(tile_cap * (cfg.rotary_dim / 2))?,
            ids: self.device.ids(tile_cap)?,
            logits: self.device.logits_buffer(cfg.vocab)?,
            tile_cap,
        }))
    }
}

#[cfg(feature = "cuda")]
pub(super) use super::cuda_scratch::{
    CudaScratch, INITIAL_SCRATCH_CAP, ScratchState, logits_buffer_bytes,
};

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DecodeGraphKey {
    pub(crate) splits: usize,
    pub(crate) mode_tag: u8,
    pub(crate) scratch_alloc_id: u64,
    pub(crate) pool_alloc_id: u64,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DecodeGraphStats {
    pub(crate) captures: u64,
    pub(crate) replays: u64,
}

#[cfg(feature = "cuda")]
pub(crate) struct CudaWorkspace {
    // Declared first so captured executables drop strictly before `block_table_dev`,
    // `blocks`, and `pool`.
    pub(crate) decode_graph: Option<(DecodeGraphKey, Graph)>,
    pub(crate) decode_graph_stats: DecodeGraphStats,
    pub(crate) context: usize,
    pub(crate) max_blocks: usize,
    pub(crate) pool_alloc_id: u64,
    pub(crate) pool: Arc<Mutex<SharedPagedPool>>,
    pub(crate) blocks: PageLease<SharedPagedPool>,
    pub(crate) sealed_blocks: usize,
    pub(crate) block_table_dev: Buffer,
}

#[cfg(feature = "cuda")]
impl CudaWorkspace {
    pub(crate) fn ensure_blocks(&mut self, needed_tokens: usize) -> Result<()> {
        if self.blocks.grow(needed_tokens)? {
            self.upload_block_table()?;
        }
        Ok(())
    }

    pub(crate) fn upload_block_table(&mut self) -> Result<()> {
        crate::cuda::kv::upload_block_table(&self.block_table_dev, &self.blocks)
    }

    pub(crate) fn tile_capacity(&self) -> usize {
        512
    }
}

#[cfg(feature = "cuda")]
impl Network<Cuda> {
    pub(crate) fn workspace(&self, context: usize) -> Result<Box<CudaWorkspace>> {
        if context == 0 || context > self.config.context {
            return Err(Error::invalid(format!(
                "context {context} outside 1..={}",
                self.config.context
            )));
        }
        let pool = self.get_or_init_pool(context)?;
        let pool_alloc_id = pool
            .lock()
            .map_err(|_| Error::invalid("nanbeige pool lock"))?
            .alloc_id;
        let max_blocks = context.div_ceil(BLOCK_TOKENS);
        let table_bytes = max_blocks.saturating_mul(4);
        self.ensure_driver_headroom(table_bytes, 0, "nanbeige workspace block table")?;
        let _guard = self.device.enter()?;
        // Context accounting already holds any unmaterialized scratch promise in
        // `reserved`, so `allocate` atomically rejects competing workspaces that
        // would exceed the cap or steal promised scratch bytes.
        let block_table_dev = self.device.allocate(max_blocks, true)?;
        Ok(Box::new(CudaWorkspace {
            decode_graph: None,
            decode_graph_stats: DecodeGraphStats::default(),
            context,
            max_blocks,
            pool_alloc_id,
            blocks: PageLease::new(&pool, Vec::with_capacity(max_blocks), |p| &mut p.pool),
            pool,
            sealed_blocks: 0,
            block_table_dev,
        }))
    }
}
