//! Shared paged attention arena sizing, ownership and prefix publication.
mod lease;
pub(crate) mod pack;
#[cfg(test)]
mod pack_tests;
mod stack;
use super::{Cuda, attention::paged::PagedKvArena, device::buffer::Buffer};
use crate::runtime::kv::{BLOCK_TOKENS, BlockId, ROOT_HASH, chain_block_hash};
use crate::{Error, KvPrecision, PagedKvPool, Result, ops::Heads};
pub(crate) use lease::PageLease;
pub(crate) use stack::Stack;
use std::sync::{Arc, Mutex};

pub(crate) fn arenas(
    device: &Cuda,
    layers: usize,
    heads: Heads,
    blocks: usize,
    precision: KvPrecision,
) -> Result<Vec<PagedKvArena>> {
    pack::allocate_grouped_arenas(device, layers, heads, blocks, precision)
}

#[cfg(test)]
std::thread_local! {
    static EXTRA_RESERVE_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn set_extra_reserve_for_test(bytes: usize) {
    EXTRA_RESERVE_FOR_TEST.set(bytes);
}

/// Verifies live driver free VRAM and explicit budget caps immediately after
/// tentative KV pool allocation and BEFORE publishing the pool to callers.
pub(crate) fn verify_live_reserve(
    device: &Cuda,
    options: &crate::LoadOptions,
    pre_free: usize,
    min_free_bytes: usize,
    mandatory_late_bytes: usize,
) -> Result<()> {
    let mem = device.memory()?;
    #[cfg(test)]
    let extra = EXTRA_RESERVE_FOR_TEST.get();
    #[cfg(not(test))]
    let extra = 0usize;
    let required_free = min_free_bytes
        .saturating_add(mandatory_late_bytes)
        .saturating_add(extra);
    if mem.free < required_free {
        return Err(Error::unsupported(format!(
            "KV allocation left {} MiB free VRAM, below required {} MiB reserve",
            mem.free >> 20,
            required_free >> 20
        )));
    }
    if let Some(cap) = options.resident_vram_bytes {
        let total_needed = mem.allocated.saturating_add(mandatory_late_bytes);
        if total_needed > cap {
            return Err(Error::unsupported(format!(
                "KV allocation reached {} MiB tracked VRAM, exceeding {} MiB resident cap",
                total_needed >> 20,
                cap >> 20
            )));
        }
    }
    if let Some(budget) = options.vram_budget_bytes {
        let charged = pre_free.saturating_sub(mem.free);
        if charged.saturating_add(mandatory_late_bytes) > budget {
            return Err(Error::unsupported(format!(
                "KV allocation charged {} MiB live VRAM, exceeding {} MiB budget cap",
                charged >> 20,
                budget >> 20
            )));
        }
    }
    Ok(())
}

/// Reserve spare prefix pages for short contexts without exceeding the arena budget.
pub(crate) fn reserve_blocks(
    context: usize,
    configured_context: Option<usize>,
    max_batch: Option<usize>,
    max_vram_blocks: usize,
) -> usize {
    let required = context.div_ceil(BLOCK_TOKENS);
    // An explicit lane count replaces the single-session spare-page policy.
    // The device budget remains a hard bound on the shared arena.
    if let Some(lanes) = max_batch {
        return configured_context
            .unwrap_or(context)
            .max(context)
            .div_ceil(BLOCK_TOKENS)
            .saturating_mul(lanes.clamp(1, 16))
            .min(max_vram_blocks)
            .max(required);
    }
    if let Some(configured) = configured_context {
        let base = configured.max(context).div_ceil(BLOCK_TOKENS);
        let multi = if configured <= 2_048 {
            base.saturating_mul(16)
        } else if configured <= 4_096 {
            base.saturating_mul(2)
        } else {
            base
        };
        multi.min(max_vram_blocks).max(required)
    } else {
        required
            .saturating_mul(if context <= 2_048 { 16 } else { 1 })
            .min(max_vram_blocks)
            .max(required)
    }
}

pub(crate) fn precision(
    balanced: bool,
    explicit: Option<KvPrecision>,
    available: usize,
    bytes: impl Fn(KvPrecision) -> usize,
) -> Result<KvPrecision> {
    if !balanced && explicit.is_some_and(|p| p != KvPrecision::F32) {
        return Err(Error::unsupported(
            "strict profile requires f32 KV precision",
        ));
    }
    if let Some(tier) = explicit.or((!balanced).then_some(KvPrecision::F32)) {
        return Ok(tier);
    }
    [KvPrecision::F16, KvPrecision::Q8_0, KvPrecision::Q4_0]
        .into_iter()
        .find(|&tier| bytes(tier) <= available)
        .ok_or_else(|| {
            Error::unsupported(format!(
                "requested KV exceeds usable VRAM ({} MiB)",
                available >> 20
            ))
        })
}

/// New lanes must budget the existing arena at its actual precision.
/// Free memory already excludes those pages, so planning again is incorrect.
pub(crate) fn resident_precision<P>(
    slot: &Mutex<Option<Arc<Mutex<P>>>>,
    context: usize,
    describe: impl FnOnce(&P) -> (&PagedKvPool, KvPrecision),
) -> Result<Option<KvPrecision>> {
    let guard = slot.lock().map_err(|_| Error::invalid("KV arena lock"))?;
    let Some(pool) = guard.as_ref() else {
        return Ok(None);
    };
    let resident = pool.lock().map_err(|_| Error::invalid("KV pool lock"))?;
    let (global, precision) = describe(&resident);
    Ok((global.total_blocks() >= context.div_ceil(BLOCK_TOKENS)).then_some(precision))
}

/// Only resize when no session can still reference the old arenas.
pub(crate) fn acquire<P>(
    slot: &Mutex<Option<Arc<Mutex<P>>>>,
    required: usize,
    global: impl Fn(&P) -> &PagedKvPool,
    allocate: impl FnOnce() -> Result<P>,
) -> Result<Arc<Mutex<P>>> {
    let mut slot = slot
        .lock()
        .map_err(|_| Error::invalid("shared pool lock"))?;
    if let Some(existing) = slot.as_ref() {
        let pool = existing
            .lock()
            .map_err(|_| Error::invalid("KV pool lock"))?;
        let global = global(&pool);
        if global.total_blocks() >= required {
            return Ok(existing.clone());
        }
        if global.active_blocks() > 0 || Arc::strong_count(existing) > 1 {
            return Err(Error::unsupported(
                "cannot resize a KV pool with live sessions",
            ));
        }
    }
    *slot = None;
    let pool = Arc::new(Mutex::new(allocate()?));
    *slot = Some(pool.clone());
    Ok(pool)
}

pub(crate) fn grow<P>(
    pool: &Mutex<P>,
    blocks: &mut Vec<BlockId>,
    end: usize,
    global: impl Fn(&mut P) -> &mut PagedKvPool,
) -> Result<bool> {
    let need = end.div_ceil(BLOCK_TOKENS);
    if blocks.len() >= need {
        return Ok(false);
    }
    let mut pool = pool.lock().map_err(|_| Error::invalid("KV pool lock"))?;
    let global = global(&mut pool);
    let initial = blocks.len();
    while blocks.len() < need {
        let Some(id) = global.alloc_block() else {
            global.release_blocks(&blocks[initial..]);
            blocks.truncate(initial);
            return Err(Error::unsupported("KV block pool exhausted"));
        };
        blocks.push(id);
    }
    Ok(true)
}

pub(crate) fn lease_blocks(
    pool: &mut PagedKvPool,
    count: usize,
    exhausted: &'static str,
) -> Result<Vec<BlockId>> {
    let mut blocks = Vec::with_capacity(count);
    for _ in 0..count {
        match pool.alloc_block() {
            Some(id) => blocks.push(id),
            None => {
                for id in blocks {
                    pool.release_block(id);
                }
                return Err(Error::unsupported(exhausted));
            }
        }
    }
    Ok(blocks)
}

pub(crate) fn upload_block_table(table: &Buffer, blocks: &[BlockId]) -> Result<()> {
    if !blocks.is_empty() {
        table.upload_ids(blocks)?;
    }
    Ok(())
}

pub(crate) fn publish(
    pool: &mut PagedKvPool,
    blocks: &mut [BlockId],
    tokens: &[u32],
    sealed: usize,
) -> (u128, bool) {
    let mut parent = ROOT_HASH;
    let mut changed = false;
    for (i, (block, chunk)) in blocks
        .iter_mut()
        .zip(tokens.as_chunks::<BLOCK_TOKENS>().0)
        .enumerate()
    {
        if i < sealed {
            parent = chain_block_hash(parent, chunk);
            continue;
        }
        let (canonical, hash) = pool.seal_block(*block, parent, chunk, None);
        changed |= canonical != *block;
        *block = canonical;
        parent = hash;
    }
    (parent, changed)
}

/// Find the longest block-aligned Radix hit with a corresponding tail snapshot.
pub(crate) fn matching_snapshot(
    tokens: &[u32],
    matched_blocks: usize,
    has_snapshot: impl Fn(u128) -> bool,
) -> Option<(usize, u128)> {
    let mut hash = ROOT_HASH;
    let mut hashes = Vec::with_capacity(matched_blocks);
    for block in 0..matched_blocks {
        let chunk: &[u32; BLOCK_TOKENS] = tokens[block * BLOCK_TOKENS..(block + 1) * BLOCK_TOKENS]
            .try_into()
            .expect("block chunk");
        hash = chain_block_hash(hash, chunk);
        hashes.push(hash);
    }
    hashes
        .iter()
        .enumerate()
        .rev()
        .find(|(_, hash)| has_snapshot(**hash))
        .map(|(index, hash)| (index + 1, *hash))
}

pub(crate) fn snapshot_blocks(arenas: &[PagedKvArena], blocks: &[BlockId]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for arena in arenas {
        for &block in blocks {
            super::kv_disk::download_paged_block(arena, block, &mut out)?;
        }
    }
    Ok(out)
}

pub(crate) fn restore_blocks(
    arenas: &mut [PagedKvArena],
    blocks: &[BlockId],
    data: &[u8],
) -> Result<()> {
    let mut offset = 0;
    for arena in arenas {
        for &block in blocks {
            offset = super::kv_disk::upload_paged_block(arena, block, data, offset)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resizing_respects_leases_and_failed_growth_returns_pages() {
        let slot = Mutex::new(None);
        let create = |n| acquire(&slot, n, |p| p, || Ok(PagedKvPool::new(n, 0)));
        let old = create(2).unwrap();
        assert!(create(3).is_err());
        let mut blocks = Vec::new();
        assert!(grow(&old, &mut blocks, 3 * BLOCK_TOKENS, |p| p).is_err());
        assert!(blocks.is_empty());
        assert_eq!(old.lock().unwrap().active_blocks(), 0);
        drop(old);
        assert!(create(3).is_ok());
    }
}

#[test]
fn configured_lanes_have_room_beyond_short_prompt_defaults() {
    let blocks = 4608 / BLOCK_TOKENS;
    assert_eq!(
        reserve_blocks(4608, Some(4608), Some(4), blocks * 6),
        blocks * 4
    );
    assert_eq!(
        reserve_blocks(4608, Some(4608), Some(4), blocks * 3),
        blocks * 3
    );
    assert_eq!(
        reserve_blocks(4608, Some(4608), Some(1), blocks * 6),
        blocks
    );
}
