//! Ordered paged arenas with one common token allocation map.
use super::{BlockId, Cuda, KvPrecision, PagedKvArena, PagedKvPool, Result};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_KV_STACK_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct Stack {
    pub(crate) alloc_id: u64,
    pub(crate) arenas: Vec<PagedKvArena>,
    pub(crate) pool: PagedKvPool,
    pub(crate) precision: KvPrecision,
}

impl Stack {
    pub(crate) fn allocate(
        cuda: &Cuda,
        logical_layers: usize,
        heads: crate::ops::Heads,
        num_blocks: usize,
        precision: KvPrecision,
    ) -> Result<Self> {
        let arenas = super::arenas(cuda, logical_layers, heads, num_blocks, precision)?;
        let alloc_id = NEXT_KV_STACK_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            alloc_id,
            arenas,
            pool: PagedKvPool::new(num_blocks, 0),
            precision,
        })
    }
}

impl Stack {
    /// Probe grants references to a whole prefix. Keep only the longest
    /// part accepted by the layout (e.g. backed by a recurrent snapshot).
    pub(crate) fn claim<T>(
        &mut self,
        tokens: &[u32],
        context: usize,
        eligible: impl FnOnce(usize) -> Option<(usize, T)>,
    ) -> Option<(Vec<BlockId>, T)> {
        let matched = self.pool.probe_prefix(tokens, false);
        let mut blocks = matched.blocks;
        let found = if matched.matched_tokens > 0 && matched.matched_tokens < context {
            eligible(blocks.len()).filter(|(count, _)| *count > 0 && *count <= blocks.len())
        } else {
            None
        };
        let keep = found.as_ref().map_or(0, |(n, _)| *n);
        for id in blocks.drain(keep..) {
            self.pool.release_block(id);
        }
        found.map(|(_, state)| (blocks, state))
    }
}
