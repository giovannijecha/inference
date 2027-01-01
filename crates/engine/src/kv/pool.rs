//! Block-paged KV allocator (`B = 16`), reference counting, and LRU Radix prefix cache.

use std::collections::{HashMap, VecDeque};

use super::{
    BLOCK_TOKENS,
    prefix::{PrefixCacheStats, ROOT_HASH, chain_block_hash},
};

/// Physical index of one `B = 16`-token block in the shared KV arena.
pub type BlockId = u32;

/// Physical index of one recurrent-state checkpoint slot (for hybrid models).
pub type RecurrentSlotId = u32;

#[derive(Clone, Debug)]
struct BlockMeta {
    refcount: u32,
    sealed_hash: Option<u128>,
    recurrent_slot: Option<RecurrentSlotId>,
    lru_stamp: u64,
}

/// Result of read-only prefix probing before allocating mutable append blocks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixMatch {
    /// Referenced physical blocks covering `0..matched_tokens` (refcount already incremented).
    pub blocks: Vec<BlockId>,
    /// Number of matched prompt tokens (always a multiple of `BLOCK_TOKENS`).
    pub matched_tokens: usize,
    /// Chained 128-bit hash of the last matched block (or `ROOT_HASH` if 0 matched).
    pub last_hash: u128,
    /// Recurrent checkpoint slot at the end of the matched prefix, if this model is hybrid.
    pub last_recurrent_slot: Option<RecurrentSlotId>,
}

/// Pre-allocated block pool with O(1) free-list, refcounting, LRU prefix eviction,
/// and optional recurrent-state checkpoint slots for hybrid architectures.
pub struct PagedKvPool {
    blocks: Vec<BlockMeta>,
    free_blocks: Vec<BlockId>,
    radix: HashMap<u128, BlockId>,
    /// Lazy-validated LRU queue of `(block_id, lru_stamp)` for unreferenced sealed blocks.
    lru: VecDeque<(BlockId, u64)>,
    next_stamp: u64,
    active_blocks: usize,
    cached_unreferenced: usize,
    /// Optional pool of recurrent checkpoint slots (`ShortConv` / `GatedDeltaNet`).
    free_recurrent_slots: Vec<RecurrentSlotId>,
    total_recurrent_slots: usize,
    stats: PrefixCacheStats,
}

impl PagedKvPool {
    /// Creates a pool with `num_blocks` physical `B = 16`-token KV blocks and
    /// `num_recurrent_slots` checkpoint slots for hybrid architectures (0 for pure GQA).
    pub fn new(num_blocks: usize, num_recurrent_slots: usize) -> Self {
        let mut free_blocks = Vec::with_capacity(num_blocks);
        for id in (0..num_blocks as u32).rev() {
            free_blocks.push(id);
        }
        let mut free_recurrent_slots = Vec::with_capacity(num_recurrent_slots);
        for slot in (0..num_recurrent_slots as u32).rev() {
            free_recurrent_slots.push(slot);
        }
        Self {
            blocks: (0..num_blocks)
                .map(|_| BlockMeta {
                    refcount: 0,
                    sealed_hash: None,
                    recurrent_slot: None,
                    lru_stamp: 0,
                })
                .collect(),
            free_blocks,
            radix: HashMap::new(),
            lru: VecDeque::new(),
            next_stamp: 1,
            active_blocks: 0,
            cached_unreferenced: 0,
            free_recurrent_slots,
            total_recurrent_slots: num_recurrent_slots,
            stats: PrefixCacheStats {
                total_blocks: num_blocks,
                free_blocks: num_blocks,
                ..Default::default()
            },
        }
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Number of blocks currently available (free + evictable unreferenced cached blocks).
    pub fn available_blocks(&self) -> usize {
        self.free_blocks.len() + self.cached_unreferenced
    }

    pub fn active_blocks(&self) -> usize {
        self.active_blocks
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            total_blocks: self.blocks.len(),
            active_blocks: self.active_blocks,
            cached_unreferenced_blocks: self.cached_unreferenced,
            free_blocks: self.free_blocks.len(),
            ..self.stats
        }
    }

    /// Probes the longest reusable full-block prefix of `prompt_tokens`.
    /// Always leaves at least 1 token uncached so the forward pass produces
    /// next-token logits cleanly. When `require_recurrent` is true, stops at the
    /// last matched block that has a live recurrent state checkpoint.
    /// Increments refcounts on all returned blocks (caller must release them!).
    pub fn probe_prefix(&mut self, prompt_tokens: &[u32], require_recurrent: bool) -> PrefixMatch {
        self.stats.probe_requests += 1;
        self.stats.total_prompt_tokens += prompt_tokens.len() as u64;

        let max_cached_tokens = prompt_tokens.len().saturating_sub(1);
        let full_blocks = max_cached_tokens / BLOCK_TOKENS;
        let mut matched = Vec::with_capacity(full_blocks);
        let mut hashes = Vec::with_capacity(full_blocks);
        let mut parent = ROOT_HASH;

        for b in 0..full_blocks {
            let chunk: &[u32; BLOCK_TOKENS] = prompt_tokens
                [b * BLOCK_TOKENS..(b + 1) * BLOCK_TOKENS]
                .try_into()
                .expect("exact block slice");
            let hash = chain_block_hash(parent, chunk);
            let Some(&block_id) = self.radix.get(&hash) else {
                break;
            };
            matched.push(block_id);
            hashes.push(hash);
            parent = hash;
        }

        if require_recurrent {
            while let Some(&last) = matched.last() {
                if self.blocks[last as usize].recurrent_slot.is_some() {
                    break;
                }
                matched.pop();
                hashes.pop();
            }
        }

        for &id in &matched {
            let meta = &mut self.blocks[id as usize];
            if meta.refcount == 0 {
                self.cached_unreferenced -= 1;
                self.active_blocks += 1;
            }
            meta.refcount += 1;
            meta.lru_stamp = 0;
        }

        let matched_tokens = matched.len() * BLOCK_TOKENS;
        if matched_tokens > 0 {
            self.stats.probe_hit_requests += 1;
            self.stats.cached_tokens_served += matched_tokens as u64;
        }
        let last_hash = hashes.last().copied().unwrap_or(ROOT_HASH);
        let last_recurrent_slot = matched
            .last()
            .and_then(|&id| self.blocks[id as usize].recurrent_slot);

        PrefixMatch {
            blocks: matched,
            matched_tokens,
            last_hash,
            last_recurrent_slot,
        }
    }

    /// Allocates one fresh mutable block (refcount = 1), evicting the LRU
    /// unreferenced cached block if the free list is empty.
    pub fn alloc_block(&mut self) -> Option<BlockId> {
        if let Some(id) = self.free_blocks.pop() {
            let meta = &mut self.blocks[id as usize];
            debug_assert_eq!(meta.refcount, 0);
            debug_assert!(meta.sealed_hash.is_none());
            meta.refcount = 1;
            meta.lru_stamp = 0;
            self.active_blocks += 1;
            return Some(id);
        }
        let evicted = self.evict_lru_block()?;
        let meta = &mut self.blocks[evicted as usize];
        meta.refcount = 1;
        meta.lru_stamp = 0;
        self.active_blocks += 1;
        Some(evicted)
    }

    /// Allocates a recurrent checkpoint slot, evicting the oldest unreferenced
    /// cached block that holds a recurrent slot if none are immediately free.
    pub fn alloc_recurrent_slot(&mut self) -> Option<RecurrentSlotId> {
        if let Some(slot) = self.free_recurrent_slots.pop() {
            return Some(slot);
        }
        if self.total_recurrent_slots == 0 {
            return None;
        }
        // Evict LRU unreferenced blocks until a recurrent slot is reclaimed.
        while self.free_recurrent_slots.is_empty() {
            let evicted = self.evict_lru_block()?;
            self.free_blocks.push(evicted);
        }
        self.free_recurrent_slots.pop()
    }

    /// Checks if `(parent_hash, tokens)` is already sealed in the Radix cache.
    /// If present, increments its refcount (removing it from LRU eligibility)
    /// and returns `Some((block_id, hash))` so callers skip redundant copies.
    pub fn lookup_sealed(
        &mut self,
        parent_hash: u128,
        tokens: &[u32; BLOCK_TOKENS],
    ) -> Option<(BlockId, u128)> {
        let hash = chain_block_hash(parent_hash, tokens);
        let &id = self.radix.get(&hash)?;
        let meta = &mut self.blocks[id as usize];
        if meta.refcount == 0 {
            self.cached_unreferenced -= 1;
            self.active_blocks += 1;
        }
        meta.refcount += 1;
        meta.lru_stamp = 0;
        Some((id, hash))
    }

    /// Attaches a recurrent/sliding checkpoint slot to an already-sealed block
    /// if it does not yet hold one (returning the slot to the free list if redundant).
    pub fn attach_recurrent_slot(&mut self, block: BlockId, slot: RecurrentSlotId) {
        let meta = &mut self.blocks[block as usize];
        if meta.recurrent_slot.is_none() {
            meta.recurrent_slot = Some(slot);
        } else {
            self.free_recurrent_slots.push(slot);
        }
    }

    /// Seals a completed `B = 16`-token block into the Radix prefix cache.
    /// If another sequence already sealed the exact same `(parent_hash, tokens)`,
    /// deduplicates by incrementing the canonical block's refcount, releasing
    /// `block` (and `recurrent_slot` if provided), and returning the canonical ID.
    pub fn seal_block(
        &mut self,
        block: BlockId,
        parent_hash: u128,
        tokens: &[u32; BLOCK_TOKENS],
        recurrent_slot: Option<RecurrentSlotId>,
    ) -> (BlockId, u128) {
        let hash = chain_block_hash(parent_hash, tokens);
        if let Some(&existing) = self.radix.get(&hash) {
            if existing == block {
                if let Some(slot) = recurrent_slot {
                    if self.blocks[block as usize].recurrent_slot.is_none() {
                        self.blocks[block as usize].recurrent_slot = Some(slot);
                    } else {
                        self.free_recurrent_slots.push(slot);
                    }
                }
                return (existing, hash);
            }
            // Deduplicate against already-cached canonical block.
            let ex_meta = &mut self.blocks[existing as usize];
            if ex_meta.refcount == 0 {
                self.cached_unreferenced -= 1;
                self.active_blocks += 1;
            }
            ex_meta.refcount += 1;
            ex_meta.lru_stamp = 0;
            if let Some(slot) = recurrent_slot {
                if ex_meta.recurrent_slot.is_none() {
                    ex_meta.recurrent_slot = Some(slot);
                } else {
                    self.free_recurrent_slots.push(slot);
                }
            }
            self.release_block(block);
            return (existing, hash);
        }
        let meta = &mut self.blocks[block as usize];
        debug_assert!(meta.refcount >= 1);
        meta.sealed_hash = Some(hash);
        if let Some(slot) = recurrent_slot
            && let Some(old) = meta.recurrent_slot.replace(slot)
        {
            self.free_recurrent_slots.push(old);
        }
        self.radix.insert(hash, block);
        (block, hash)
    }

    /// Releases a single block reference. Sealed blocks transition to the LRU
    /// cache when `refcount` hits 0; unsealed mutable blocks return to `free_blocks`.
    pub fn release_block(&mut self, block: BlockId) {
        let meta = &mut self.blocks[block as usize];
        debug_assert!(meta.refcount > 0);
        meta.refcount -= 1;
        if meta.refcount == 0 {
            self.active_blocks -= 1;
            if meta.sealed_hash.is_some() {
                let stamp = self.next_stamp;
                self.next_stamp += 1;
                meta.lru_stamp = stamp;
                self.cached_unreferenced += 1;
                self.lru.push_back((block, stamp));
            } else {
                if let Some(slot) = meta.recurrent_slot.take() {
                    self.free_recurrent_slots.push(slot);
                }
                self.free_blocks.push(block);
            }
        }
    }

    /// Releases all blocks owned by a finished or preempted sequence.
    pub fn release_blocks(&mut self, blocks: &[BlockId]) {
        for &id in blocks {
            self.release_block(id);
        }
    }

    /// Looks up the recurrent checkpoint slot attached to a block, if any.
    pub fn recurrent_slot(&self, block: BlockId) -> Option<RecurrentSlotId> {
        self.blocks
            .get(block as usize)
            .and_then(|m| m.recurrent_slot)
    }

    fn evict_lru_block(&mut self) -> Option<BlockId> {
        while let Some((id, stamp)) = self.lru.pop_front() {
            let meta = &mut self.blocks[id as usize];
            if meta.refcount == 0 && meta.lru_stamp == stamp && meta.sealed_hash.is_some() {
                if let Some(hash) = meta.sealed_hash.take() {
                    self.radix.remove(&hash);
                }
                if let Some(slot) = meta.recurrent_slot.take() {
                    self.free_recurrent_slots.push(slot);
                }
                meta.lru_stamp = 0;
                self.cached_unreferenced -= 1;
                self.stats.evictions += 1;
                return Some(id);
            }
        }
        None
    }
}
