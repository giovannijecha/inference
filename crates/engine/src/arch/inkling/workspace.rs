//! CPU and CUDA workspaces for `inkling2_loop` (48 logical layers, ring-wrapped
//! window KV + linear global KV, 48 × 4 causal short-conv states, AttnRes banks).

use super::config::Config;
#[cfg(feature = "cuda")]
use crate::ops::Ops;
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "cuda")]
use super::cuda_pool::SharedInklingPool;
#[cfg(feature = "cuda")]
use crate::{
    cuda::kv::PageLease,
    cuda::{Cuda, device::buffer::Buffer},
};

/// Per-logical-layer CPU KV cache + 4 short-conv ring histories.
pub(crate) struct CpuLayerState {
    pub(crate) k_cache: Vec<f32>,
    pub(crate) v_cache: Vec<f32>,
    pub(crate) k_conv: Vec<f32>,
    pub(crate) v_conv: Vec<f32>,
    pub(crate) attn_post_conv: Vec<f32>,
    pub(crate) ffn_post_conv: Vec<f32>,
}

/// CPU scalar reference workspace for `inkling2_loop`.
pub(crate) struct CpuWorkspace {
    pub(crate) context: usize,
    pub(crate) position: usize,
    pub(crate) layers: Vec<CpuLayerState>,
    pub(crate) tokens: Vec<u32>,
}

impl CpuWorkspace {
    pub(crate) fn new(config: &Config, context: usize) -> Result<Self> {
        if context == 0 || context > config.context_limit {
            return Err(Error::invalid("inkling2_loop context out of bounds"));
        }
        let kv_w = config.heads.kv_width();
        let d = config.width;
        let hist = config.l_cache - 1;
        let mut layers = Vec::with_capacity(config.logical_layers());
        for step in config.loop_spec.steps() {
            let cap = if config.is_global(step.physical_layer) {
                context
            } else {
                context.min(config.window)
            };
            layers.push(CpuLayerState {
                k_cache: vec![0.0; cap * kv_w],
                v_cache: vec![0.0; cap * kv_w],
                k_conv: vec![0.0; hist * kv_w],
                v_conv: vec![0.0; hist * kv_w],
                attn_post_conv: vec![0.0; hist * d],
                ffn_post_conv: vec![0.0; hist * d],
            });
        }
        Ok(Self {
            context,
            position: 0,
            layers,
            tokens: Vec::new(),
        })
    }

    pub(crate) fn tile_capacity(&self) -> usize {
        64
    }
}

/// Device-resident 4 short-conv state buffers for one logical layer.
#[cfg(feature = "cuda")]
pub(crate) struct CudaConvState {
    pub(crate) k_conv: Buffer,
    pub(crate) v_conv: Buffer,
    pub(crate) attn_post: Buffer,
    pub(crate) ffn_post: Buffer,
}

/// Reusable CUDA scratch buffers sized for up to `tile` tokens per chunk.
#[cfg(feature = "cuda")]
static NEXT_SCRATCH_ALLOC_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(feature = "cuda")]
pub(crate) struct CudaScratch {
    pub(crate) alloc_id: u64,
    pub(crate) tile: usize,
    pub(crate) bank_main: Buffer,
    pub(crate) bank_prev: Buffer,
    pub(crate) partial: Buffer,
    pub(crate) qkv_in: Buffer, // [3 * tile * d]
    pub(crate) q_in: Buffer,
    pub(crate) k_in: Buffer,
    pub(crate) v_in: Buffer,
    pub(crate) qn: Buffer,
    pub(crate) kn: Buffer,
    pub(crate) vn: Buffer,
    pub(crate) pair_2d: Buffer,
    pub(crate) ctrl_z: Buffer,
    pub(crate) ctrl_f: Buffer,
    pub(crate) ctrl_g: Buffer,
    pub(crate) msg: Buffer,
    pub(crate) q: Buffer,
    pub(crate) k: Buffer,
    pub(crate) v: Buffer,
    pub(crate) k_conv_out: Buffer,
    pub(crate) v_conv_out: Buffer,
    pub(crate) dyn_k: Buffer,
    pub(crate) dyn_v: Buffer,
    pub(crate) rel: Buffer,
    pub(crate) gate: Buffer,
    pub(crate) sink: Buffer,
    pub(crate) attn_out: Buffer,
    pub(crate) attn_proj: Buffer,
    pub(crate) attn_post_out: Buffer,
    pub(crate) ffn_in: Buffer,
    pub(crate) ffn_normed: Buffer,
    pub(crate) router_logits: Buffer,
    pub(crate) moe_gates: Buffer,
    pub(crate) moe_up: Buffer,
    pub(crate) moe_proj: Buffer,
    pub(crate) moe_out: Buffer,
    pub(crate) ffn_post_out: Buffer,
    pub(crate) partials: Buffer,
    pub(crate) ids: Buffer,
    pub(crate) seq_ids_dev: Buffer,
    pub(crate) positions_dev: Buffer,
    pub(crate) seq_lens_dev: Buffer,
    pub(crate) g_bt_dev: Buffer,
    pub(crate) w_bt_dev: Buffer,
    pub(crate) logits: <Cuda as Ops>::Logits,
    pub(crate) max_g_blocks: usize,
    pub(crate) win_blocks: usize,
}

#[cfg(feature = "cuda")]
impl CudaScratch {
    pub(crate) fn allocate(
        cuda: &Cuda,
        config: &Config,
        tile: usize,
        max_g_blocks: usize,
        win_blocks: usize,
    ) -> Result<Self> {
        let d = config.width;
        let q_w = config.heads.query_width();
        let kv_w = config.heads.kv_width();
        let rel_w = config.heads.query * config.d_rel;
        let routes = tile * config.top_k;
        let max_splits = crate::cuda::attention::paged::MAX_PAGED_DECODE_SPLITS;
        let part_len = (tile.min(16)) * config.heads.query * max_splits * (config.heads.width + 2);
        let alloc_id = NEXT_SCRATCH_ALLOC_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            alloc_id,
            tile,
            bank_main: cuda.scratch(config.max_main_banks() * tile * d)?,
            bank_prev: cuda.scratch(config.loop_banks().max(1) * tile * d)?,
            partial: cuda.scratch(tile * d)?,
            qkv_in: cuda.scratch(3 * tile * d)?,
            q_in: cuda.scratch(tile * d)?,
            k_in: cuda.scratch(tile * d)?,
            v_in: cuda.scratch(tile * d)?,
            qn: cuda.scratch(tile * d)?,
            kn: cuda.scratch(tile * d)?,
            vn: cuda.scratch(tile * d)?,
            pair_2d: cuda.scratch(tile * 2 * d)?,
            ctrl_z: cuda.scratch(tile * config.loop_gate_rank)?,
            ctrl_f: cuda.scratch(tile * d)?,
            ctrl_g: cuda.scratch(tile * d)?,
            msg: cuda.scratch(tile * d)?,
            q: cuda.scratch(tile * q_w)?,
            k: cuda.scratch(tile * kv_w)?,
            v: cuda.scratch(tile * kv_w)?,
            k_conv_out: cuda.scratch(tile * kv_w)?,
            v_conv_out: cuda.scratch(tile * kv_w)?,
            dyn_k: cuda.scratch(tile * config.heads.kv * config.l_cache)?,
            dyn_v: cuda.scratch(tile * config.heads.kv * config.l_cache)?,
            rel: cuda.scratch(tile * rel_w)?,
            gate: cuda.scratch(tile * q_w)?,
            sink: cuda.scratch(tile * config.heads.query)?,
            attn_out: cuda.scratch(tile * q_w)?,
            attn_proj: cuda.scratch(tile * d)?,
            attn_post_out: cuda.scratch(tile * d)?,
            ffn_in: cuda.scratch(tile * d)?,
            ffn_normed: cuda.scratch(tile * d)?,
            router_logits: cuda.scratch(tile * config.expert_count)?,
            moe_gates: cuda.scratch(routes * config.expert_ffn)?,
            moe_up: cuda.scratch(routes * config.expert_ffn)?,
            moe_proj: cuda.scratch(routes * d)?,
            moe_out: cuda.scratch(tile * d)?,
            ffn_post_out: cuda.scratch(tile * d)?,
            partials: cuda.scratch(part_len.max(256))?,
            ids: cuda.ids(tile)?,
            seq_ids_dev: cuda.allocate(tile.max(16), false)?,
            positions_dev: cuda.allocate(tile.max(16), false)?,
            seq_lens_dev: cuda.allocate(16, false)?,
            g_bt_dev: cuda.allocate(max_g_blocks.max(1), false)?,
            w_bt_dev: cuda.allocate(win_blocks.max(1), false)?,
            logits: cuda.logits_buffer(config.vocab)?,
            max_g_blocks: max_g_blocks.max(1),
            win_blocks: win_blocks.max(1),
        })
    }
}

/// Balanced/strict CUDA prefill chunk tile size (always a multiple of 32).
#[cfg(feature = "cuda")]
pub(super) const fn cuda_prefill_tile(balanced: bool) -> usize {
    if balanced { 512 } else { 64 }
}

/// Keeps fixed-size sliding-window arenas at `>= Q8_0` in balanced mode even when
/// context-scaling global KV downgrades to `Q4_0` (+30 MiB/lane, 3x lower KL).
#[cfg(feature = "cuda")]
pub(super) const fn window_kv_precision(
    balanced: bool,
    global: crate::runtime::kv::KvPrecision,
) -> crate::runtime::kv::KvPrecision {
    use crate::runtime::kv::KvPrecision;
    if !balanced {
        KvPrecision::F32
    } else if matches!(global, KvPrecision::Q4_0) {
        KvPrecision::Q8_0
    } else {
        global
    }
}

#[cfg(feature = "cuda")]
impl Config {
    /// Each independent sequence owns both a complete global block table
    /// and one ring with space for the next prefill tile.
    pub(crate) fn cuda_lane_bytes(
        &self,
        context: usize,
        balanced: bool,
        tier: crate::KvPrecision,
    ) -> usize {
        use crate::runtime::kv::BLOCK_TOKENS;
        let (_, global, window) = self.logical_kv_map();
        let width = self.heads.kv_width();
        let rounded = context.next_multiple_of(BLOCK_TOKENS);
        let ring = self.window + cuda_prefill_tile(balanced);
        let window_tier = window_kv_precision(balanced, tier);
        global * rounded * tier.bytes_per_token(width)
            + window * ring * window_tier.bytes_per_token(width)
    }

    /// Exact device bytes required by one lane's `CudaConvState` buffers.
    pub(crate) fn cuda_conv_state_bytes(&self) -> usize {
        let hist = self.l_cache.saturating_sub(1);
        let per_layer_words = 2usize
            .saturating_mul(hist)
            .saturating_mul(self.heads.kv_width().saturating_add(self.width));
        self.logical_layers()
            .saturating_mul(per_layer_words)
            .saturating_mul(4)
    }
}

/// CUDA paged-KV + conv-state workspace for one active `inkling2_loop` session.
#[cfg(feature = "cuda")]
pub(crate) struct CudaWorkspace {
    // Declared first so captured CUDA Graph executables and streams always drop
    // strictly before session-owned conv buffers and shared KV page leases.
    pub(crate) core_graph: Option<super::cuda_graph::CoreGraph>,
    pub(crate) outer_graphs: super::cuda_outer_graph::OuterGraphState,
    pub(crate) graph_budget: Arc<Mutex<super::cuda_graph::GraphBudget>>,
    pub(crate) has_graph_slot: bool,
    pub(crate) core_graph_stats: super::cuda_graph::CoreGraphStats,
    pub(crate) context: usize,
    pub(crate) position: usize,
    pub(crate) poisoned: bool,
    pub(crate) pool: Arc<Mutex<SharedInklingPool>>,
    pub(crate) global_blocks: PageLease<SharedInklingPool>,
    pub(crate) window_blocks: PageLease<SharedInklingPool>,
    pub(crate) tokens: Vec<u32>,
    pub(crate) conv: Vec<CudaConvState>,
    pub(crate) tile: usize,
    pub(crate) kv_map: Vec<(bool, usize)>,
    pub(crate) saved_prefix_blocks: usize,
    pub(crate) last_disk_checkpoint: usize,
}

#[cfg(feature = "cuda")]
impl Drop for CudaWorkspace {
    fn drop(&mut self) {
        self.release_graphs();
    }
}

#[cfg(feature = "cuda")]
impl CudaWorkspace {
    pub(crate) fn new(
        cuda: &Cuda,
        config: &Config,
        pool: Arc<Mutex<SharedInklingPool>>,
        graph_budget: Arc<Mutex<super::cuda_graph::GraphBudget>>,
        context: usize,
    ) -> Result<Self> {
        let _g = cuda.enter()?;
        let hist = config.l_cache - 1;
        let kv_w = config.heads.kv_width();
        let d = config.width;
        let mut conv = Vec::with_capacity(config.logical_layers());
        for _ in 0..config.logical_layers() {
            let k_conv = cuda.scratch(hist * kv_w)?;
            let v_conv = cuda.scratch(hist * kv_w)?;
            let attn_post = cuda.scratch(hist * d)?;
            let ffn_post = cuda.scratch(hist * d)?;
            k_conv.clear()?;
            v_conv.clear()?;
            attn_post.clear()?;
            ffn_post.clear()?;
            conv.push(CudaConvState {
                k_conv,
                v_conv,
                attn_post,
                ffn_post,
            });
        }
        let tile = cuda_prefill_tile(cuda.is_balanced());
        let ring_len = config.window + tile;
        let win_blocks_need = ring_len / crate::runtime::kv::BLOCK_TOKENS;
        let window_blocks = {
            let mut p = pool
                .lock()
                .map_err(|_| Error::invalid("inkling pool lock"))?;
            crate::cuda::kv::lease_blocks(
                &mut p.window.pool,
                win_blocks_need,
                "inkling sliding-window KV pool exhausted",
            )?
        };
        let (kv_map, _, _) = config.logical_kv_map();
        Ok(Self {
            core_graph: None,
            outer_graphs: super::cuda_outer_graph::OuterGraphState::new(config.physical_layers),
            graph_budget,
            has_graph_slot: false,
            core_graph_stats: super::cuda_graph::CoreGraphStats::default(),
            context,
            position: 0,
            poisoned: false,
            global_blocks: PageLease::new(&pool, Vec::new(), |p| &mut p.global.pool),
            window_blocks: PageLease::new(&pool, window_blocks, |p| &mut p.window.pool),
            pool,
            tokens: Vec::new(),
            conv,
            tile,
            kv_map,
            saved_prefix_blocks: 0,
            last_disk_checkpoint: 0,
        })
    }

    pub(crate) fn tile_capacity(&self) -> usize {
        self.tile
    }

    pub(crate) fn clear_conv(&mut self) -> Result<()> {
        for c in &mut self.conv {
            c.k_conv.clear()?;
            c.v_conv.clear()?;
            c.attn_post.clear()?;
            c.ffn_post.clear()?;
        }
        Ok(())
    }

    pub(crate) fn ensure_global_blocks(&mut self, end_pos: usize) -> Result<()> {
        self.global_blocks.grow(end_pos).map(|_| ())
    }

    /// Destroys all session-owned single-token CUDA Graphs and releases any
    /// acquired `GraphBudget` slot immediately.
    pub(crate) fn release_graphs(&mut self) {
        self.core_graph = None;
        self.outer_graphs.clear_graphs();
        if self.has_graph_slot {
            if let Ok(mut b) = self.graph_budget.lock() {
                b.release_slot(&mut self.has_graph_slot);
            } else {
                self.has_graph_slot = false;
            }
        }
    }

    pub(crate) fn reset(&mut self) {
        self.release_graphs();
        self.global_blocks.clear();
        let _ = self.clear_conv();
        self.position = 0;
        self.poisoned = false;
        self.tokens.clear();
        self.saved_prefix_blocks = 0;
        self.last_disk_checkpoint = 0;
    }
}
