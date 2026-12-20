//! Shared CUDA block-paged (`B = 16`) Radix prefix cache with D2D checkpointing.
//!
//! Full-attention layers store sealed `B = 16`-token KV blocks inside a bounded
//! VRAM arena indexed by `PagedKvPool`. Recurrent and sliding-window layers store
//! exact state snapshots in bounded D2D checkpoint slots attached to sealed block
//! boundaries, giving bit-exact prefix restoration for hybrid layouts.

use crate::{
    Result,
    cuda::{Cuda, device::buffer::Buffer},
    ops::Ops,
    runtime::kv::{BLOCK_TOKENS, PagedKvPool, PrefixCacheStats},
};

struct FullKvLayer {
    k_blocks: Buffer,
    v_blocks: Buffer,
    row_bytes: usize,
}

struct CheckpointSlot {
    buffers: Vec<Buffer>,
}

/// Model-scoped CUDA Radix prefix cache (`B = 16` blocks + optional recurrent/sliding slots).
pub(crate) struct CudaPrefixCache {
    pool: PagedKvPool,
    full_layers: Vec<FullKvLayer>,
    checkpoints: Vec<CheckpointSlot>,
    require_checkpoint: bool,
}

impl CudaPrefixCache {
    /// Lazily builds a bounded prefix cache sized to stay within `budget_bytes`.
    /// `full_row_bytes`: per-token K (and V) byte width for each full-attention layer.
    /// `checkpoint_buf_bytes`: byte size of each recurrent or sliding-window state buffer.
    pub(crate) fn new(
        cuda: &Cuda,
        full_row_bytes: &[usize],
        checkpoint_buf_bytes: &[usize],
        budget_bytes: usize,
    ) -> Result<Option<Self>> {
        let block_bytes: usize = full_row_bytes.iter().map(|&rb| 2 * BLOCK_TOKENS * rb).sum();
        let ckpt_bytes: usize = checkpoint_buf_bytes.iter().sum();
        if block_bytes == 0 || budget_bytes < block_bytes * 4 + ckpt_bytes {
            return Ok(None);
        }
        let require_checkpoint = ckpt_bytes > 0;
        let num_checkpoints = if require_checkpoint {
            ((budget_bytes / 3) / ckpt_bytes).clamp(2, 8)
        } else {
            0
        };
        let remaining_for_blocks = budget_bytes.saturating_sub(num_checkpoints * ckpt_bytes);
        let num_blocks = (remaining_for_blocks / block_bytes).clamp(16, 1024);

        let mut full_layers = Vec::with_capacity(full_row_bytes.len());
        for &row_bytes in full_row_bytes {
            let total_bytes = num_blocks * BLOCK_TOKENS * row_bytes;
            let words = total_bytes.div_ceil(4);
            full_layers.push(FullKvLayer {
                k_blocks: cuda.allocate(words, false)?,
                v_blocks: cuda.allocate(words, false)?,
                row_bytes,
            });
        }
        let mut checkpoints = Vec::with_capacity(num_checkpoints);
        for _ in 0..num_checkpoints {
            let mut buffers = Vec::with_capacity(checkpoint_buf_bytes.len());
            for &bytes in checkpoint_buf_bytes {
                buffers.push(cuda.allocate(bytes.div_ceil(4), false)?);
            }
            checkpoints.push(CheckpointSlot { buffers });
        }

        Ok(Some(Self {
            pool: PagedKvPool::new(num_blocks, num_checkpoints),
            full_layers,
            checkpoints,
            require_checkpoint,
        }))
    }

    pub(crate) fn stats(&self) -> PrefixCacheStats {
        self.pool.stats()
    }

    /// Probes for the longest reusable `B = 16`-aligned prefix of `tokens`
    /// (leaving at least 1 token uncached) and restores full KV blocks +
    /// recurrent/sliding checkpoint via D2D copy. Returns `matched_tokens`.
    pub(crate) fn restore_prefix(
        &mut self,
        tokens: &[u32],
        full_dsts: &[(&Buffer, &Buffer)],
        ckpt_dsts: &[&Buffer],
    ) -> Result<usize> {
        debug_assert_eq!(full_dsts.len(), self.full_layers.len());
        if self.require_checkpoint {
            debug_assert_eq!(ckpt_dsts.len(), self.checkpoints[0].buffers.len());
        }
        let m = self.pool.probe_prefix(tokens, self.require_checkpoint);
        if m.matched_tokens == 0 {
            return Ok(0);
        }
        for (layer, &(dst_k, dst_v)) in self.full_layers.iter().zip(full_dsts) {
            let blk_bytes = BLOCK_TOKENS * layer.row_bytes;
            for (logical_b, &phys_b) in m.blocks.iter().enumerate() {
                let src_off = phys_b as usize * blk_bytes;
                let dst_off = logical_b * blk_bytes;
                dst_k.copy_range_from(dst_off, &layer.k_blocks, src_off, blk_bytes)?;
                dst_v.copy_range_from(dst_off, &layer.v_blocks, src_off, blk_bytes)?;
            }
        }
        if let Some(slot_id) = m.last_recurrent_slot {
            let slot = &self.checkpoints[slot_id as usize];
            for (dst, src) in ckpt_dsts.iter().zip(&slot.buffers) {
                dst.copy_from(src)?;
            }
        }
        // Release temporary probe refs so cached blocks remain eligible for future hits/LRU.
        self.pool.release_blocks(&m.blocks);
        Ok(m.matched_tokens)
    }

    /// Saves all completed `B = 16`-token blocks of `tokens` (up to `tokens.len() / 16`)
    /// into the Radix prefix cache, attaching a recurrent/sliding checkpoint to the
    /// final full block when required.
    pub(crate) fn save_prefix(
        &mut self,
        tokens: &[u32],
        full_srcs: &[(&Buffer, &Buffer)],
        ckpt_srcs: &[&Buffer],
    ) -> Result<()> {
        let full_blocks = tokens.len() / BLOCK_TOKENS;
        if full_blocks == 0 || full_blocks > self.pool.total_blocks() {
            return Ok(());
        }
        debug_assert_eq!(full_srcs.len(), self.full_layers.len());

        let mut parent = 0x9e37_79b9_7f4a_7c15_6c62_272e_07bb_0142_u128;
        let mut held = Vec::with_capacity(full_blocks);

        for b in 0..full_blocks {
            let chunk: &[u32; BLOCK_TOKENS] = tokens[b * BLOCK_TOKENS..(b + 1) * BLOCK_TOKENS]
                .try_into()
                .expect("exact 16-token chunk");
            let is_last = b + 1 == full_blocks;
            if let Some((existing, hash)) = self.pool.lookup_sealed(parent, chunk) {
                if is_last
                    && self.require_checkpoint
                    && self.pool.recurrent_slot(existing).is_none()
                    && let Some(slot_id) = self.pool.alloc_recurrent_slot()
                {
                    let slot = &self.checkpoints[slot_id as usize];
                    for (dst, src) in slot.buffers.iter().zip(ckpt_srcs) {
                        dst.copy_from(src)?;
                    }
                    self.pool.attach_recurrent_slot(existing, slot_id);
                }
                held.push(existing);
                parent = hash;
                continue;
            }
            let Some(phys) = self.pool.alloc_block() else {
                break;
            };
            for (layer, &(src_k, src_v)) in self.full_layers.iter().zip(full_srcs) {
                let blk_bytes = BLOCK_TOKENS * layer.row_bytes;
                let src_off = b * blk_bytes;
                let dst_off = phys as usize * blk_bytes;
                layer
                    .k_blocks
                    .copy_range_from(dst_off, src_k, src_off, blk_bytes)?;
                layer
                    .v_blocks
                    .copy_range_from(dst_off, src_v, src_off, blk_bytes)?;
            }
            let ckpt_slot = if is_last && self.require_checkpoint {
                if let Some(slot_id) = self.pool.alloc_recurrent_slot() {
                    let slot = &self.checkpoints[slot_id as usize];
                    for (dst, src) in slot.buffers.iter().zip(ckpt_srcs) {
                        dst.copy_from(src)?;
                    }
                    Some(slot_id)
                } else {
                    None
                }
            } else {
                None
            };
            let (canon, hash) = self.pool.seal_block(phys, parent, chunk, ckpt_slot);
            held.push(canon);
            parent = hash;
        }
        self.pool.release_blocks(&held);
        Ok(())
    }
}

/// Full attention stores rows. Recurrent and sliding state is valid only
/// together with its matching checkpoint.
#[derive(Default)]
pub(crate) struct Layout<'a> {
    rows: Vec<(&'a Buffer, &'a Buffer)>,
    widths: Vec<usize>,
    checkpoints: Vec<&'a Buffer>,
}

impl<'a> Layout<'a> {
    pub fn full(&mut self, keys: &'a Buffer, values: &'a Buffer, width: usize) {
        self.rows.push((keys, values));
        self.widths.push(width);
    }
    pub fn tail(&mut self, buffer: &'a Buffer) {
        self.checkpoints.push(buffer);
    }
    fn with<R: Default>(
        &self,
        device: &Cuda,
        slot: &std::sync::Mutex<Option<CudaPrefixCache>>,
        op: impl FnOnce(&mut CudaPrefixCache) -> Result<R>,
    ) -> Result<R> {
        let _guard = device.enter()?;
        let mut slot = slot
            .lock()
            .map_err(|_| crate::Error::invalid("prefix cache lock"))?;
        if slot.is_none() {
            let bytes: Vec<_> = self.checkpoints.iter().map(|b| b.bytes()).collect();
            let budget = device
                .memory()?
                .free
                .saturating_sub(1280 << 20)
                .min(256 << 20);
            *slot = CudaPrefixCache::new(device, &self.widths, &bytes, budget)?;
        }
        match slot.as_mut() {
            Some(cache) => op(cache),
            None => Ok(R::default()),
        }
    }
    pub fn restore(
        &self,
        device: &Cuda,
        slot: &std::sync::Mutex<Option<CudaPrefixCache>>,
        tokens: &[u32],
    ) -> Result<usize> {
        self.with(device, slot, |cache| {
            cache.restore_prefix(tokens, &self.rows, &self.checkpoints)
        })
    }
    pub fn save(
        &self,
        device: &Cuda,
        slot: &std::sync::Mutex<Option<CudaPrefixCache>>,
        tokens: &[u32],
    ) -> Result<()> {
        self.with(device, slot, |cache| {
            cache.save_prefix(tokens, &self.rows, &self.checkpoints)
        })
    }
}
