//! Shared VRAM `PagedKvArena` pools (global linear + sliding-window ring) and
//! exact in-memory Radix prefix cache with conv/window tail snapshots for `inkling2_loop`.

use crate::cuda::kv;
use std::sync::{Arc, Mutex};

use super::{
    weights::Network,
    workspace::{CudaWorkspace, cuda_prefill_tile, window_kv_precision},
};
use crate::{
    Error, Result,
    cuda::{Cuda, attention::paged::PagedKvArena},
    ops::Ops,
    runtime::{
        kv::{BLOCK_TOKENS, KvPrecision},
        placement::window,
    },
};

/// Host-side snapshot of conv states and window ring KV blocks at a cached prefix boundary.
pub(crate) struct TailSnapshot {
    pub(crate) hash: u128,
    pub(crate) conv_bytes: Vec<u8>,
    pub(crate) window_kv_bytes: Vec<u8>,
}

/// Shared VRAM pools for `inkling2_loop`:
/// - `global_arenas` (`8` logical layers): linear paged KV managed by `global_pool` (Radix-cached).
/// - `window_arenas` (`40` logical layers): ring-wrapped `window`-token paged KV per active lane.
pub(crate) struct SharedInklingPool {
    pub(crate) global: kv::Stack,
    pub(crate) window: kv::Stack,
    pub(crate) tail_snapshots: Vec<TailSnapshot>,
}

impl SharedInklingPool {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate(
        cuda: &Cuda,
        n_global: usize,
        n_window: usize,
        heads: crate::ops::Heads,
        global_blocks: usize,
        window_blocks: usize,
        global_precision: KvPrecision,
        window_precision: KvPrecision,
    ) -> Result<Self> {
        let global = kv::Stack::allocate(cuda, n_global, heads, global_blocks, global_precision)?;
        let window = kv::Stack::allocate(cuda, n_window, heads, window_blocks, window_precision)?;
        Ok(Self {
            global,
            window,
            tail_snapshots: Vec::new(),
        })
    }
}

impl Network<Cuda> {
    pub(crate) fn effective_kv_precision(&self, context: usize) -> Result<KvPrecision> {
        if let Some(tier) = kv::resident_precision(&self.shared_pool, context, |p| {
            (&p.global.pool, p.global.precision)
        })? {
            return Ok(tier);
        }
        self.select_kv_precision(context)
    }

    fn select_kv_precision(&self, context: usize) -> Result<KvPrecision> {
        let usable = self.usable_kv_vram_bytes()?;
        let capacity = self.options.context.unwrap_or(context).max(context);
        let lanes = self.options.max_batch.unwrap_or(1);
        let balanced = self.device.is_balanced();
        kv::precision(balanced, self.options.kv_precision, usable, |tier| {
            lanes * self.config.cuda_lane_bytes(capacity, balanced, tier)
        })
    }

    fn usable_kv_vram_bytes(&self) -> Result<usize> {
        let mem = self.device.memory()?;
        Ok(window::available(
            mem.free,
            self.options.remaining_device_budget(mem.allocated),
        ))
    }

    pub(crate) fn get_or_init_pool(&self, context: usize) -> Result<Arc<Mutex<SharedInklingPool>>> {
        let req_blocks = context.div_ceil(BLOCK_TOKENS);
        kv::acquire(
            &self.shared_pool,
            req_blocks,
            |p| &p.global.pool,
            || {
                let _dev = self.device.enter()?;
                let (_, n_glob, n_win) = self.config.logical_kv_map();
                let kvw = self.config.heads.kv_width();
                let tile = cuda_prefill_tile(self.device.is_balanced());
                let ring_len = self.config.window + tile;
                // Materialize the real reusable scratch before budgeting optional
                // pages. This includes the activation banks and routed projections.
                self.with_scratch(req_blocks, ring_len / BLOCK_TOKENS, |_| Ok(()))?;
                let glob_prec = self.select_kv_precision(context)?;
                let win_prec = window_kv_precision(self.device.is_balanced(), glob_prec);
                let usable = self.usable_kv_vram_bytes()?;
                let per_win_lane = n_win * ring_len * win_prec.bytes_per_token(kvw);
                let ceiling = if context <= 8192 { 16 } else { 4 };
                // A declared concurrency bound also caps spare rings. Each ring
                // has real device storage even while its lane is idle.
                let limit = self.options.max_batch.unwrap_or(ceiling).clamp(1, ceiling);
                let requested = self.options.max_batch.unwrap_or(1).clamp(1, limit);
                let bytes_per_gblk = n_glob * BLOCK_TOKENS * glob_prec.bytes_per_token(kvw);
                let plan = window::plan(
                    usable,
                    per_win_lane,
                    bytes_per_gblk,
                    req_blocks,
                    requested,
                    limit,
                )?;
                let win_blocks = plan.lanes * (ring_len / BLOCK_TOKENS);
                let total_glob_blocks = plan.global_blocks;
                let pre_free = self.device.memory()?.free;
                let pool = SharedInklingPool::allocate(
                    &self.device,
                    n_glob,
                    n_win,
                    self.config.heads,
                    total_glob_blocks,
                    win_blocks,
                    glob_prec,
                    win_prec,
                )?;
                let mandatory_late = plan
                    .lanes
                    .saturating_mul(self.config.cuda_conv_state_bytes());
                kv::verify_live_reserve(
                    &self.device,
                    &self.options,
                    pre_free,
                    window::DRIVER_HEADROOM,
                    mandatory_late,
                )?;
                Ok(pool)
            },
        )
    }

    pub(crate) fn workspace(&self, context: usize) -> Result<Box<CudaWorkspace>> {
        if context == 0 || context > self.config.context_limit {
            return Err(Error::invalid("inkling2_loop context out of bounds"));
        }
        let pool = self.get_or_init_pool(context)?;
        CudaWorkspace::new(
            &self.device,
            &self.config,
            pool,
            Arc::clone(&self.graph_budget),
            context,
        )
        .map(Box::new)
    }

    /// Saves a Radix prefix snapshot (global blocks + conv states + window KV ring) at `work.position`.
    pub(crate) fn publish_radix_prefix(&self, work: &mut CudaWorkspace) -> Result<()> {
        if work.poisoned {
            return Err(Error::invalid(
                "cannot publish poisoned inkling CUDA workspace to Radix cache",
            ));
        }
        let full_blocks = work.position / BLOCK_TOKENS;
        if full_blocks == 0 || full_blocks <= work.saved_prefix_blocks {
            return Ok(());
        }
        let _dev = self.device.enter()?;
        let conv_bytes = snapshot_conv_bytes(work)?;
        let pool = std::sync::Arc::clone(&work.pool);
        let mut p = pool
            .lock()
            .map_err(|_| Error::invalid("inkling pool lock"))?;
        let window_kv_bytes = snapshot_window_kv_bytes(&p.window.arenas, &work.window_blocks)?;
        let (parent, _) = kv::publish(
            &mut p.global.pool,
            &mut work.global_blocks,
            &work.tokens[..full_blocks * BLOCK_TOKENS],
            work.saved_prefix_blocks,
        );
        p.tail_snapshots.retain(|s| s.hash != parent);
        if p.tail_snapshots.len() >= 4 {
            p.tail_snapshots.remove(0);
        }
        p.tail_snapshots.push(TailSnapshot {
            hash: parent,
            conv_bytes,
            window_kv_bytes,
        });
        work.saved_prefix_blocks = full_blocks;
        Ok(())
    }

    /// Attempts an exact in-memory Radix prefix hit (requires matching global blocks + tail snapshot).
    pub(crate) fn try_match_radix_prefix(
        &self,
        work: &mut CudaWorkspace,
        tokens: &[u32],
    ) -> Result<usize> {
        if work.poisoned {
            return Err(Error::invalid(
                "cannot restore Radix prefix into poisoned inkling CUDA workspace",
            ));
        }
        if work.position != 0 || !work.global_blocks.is_empty() || tokens.len() <= BLOCK_TOKENS {
            return Ok(0);
        }
        let _dev = self.device.enter()?;
        let pool = std::sync::Arc::clone(&work.pool);
        let (blocks, conv_bytes, best_b) = {
            let mut p = pool
                .lock()
                .map_err(|_| Error::invalid("inkling pool lock"))?;
            let SharedInklingPool {
                global,
                tail_snapshots,
                ..
            } = &mut *p;
            let matched = global.claim(tokens, work.context, |count| {
                kv::matching_snapshot(tokens, count, |hash| {
                    tail_snapshots.iter().any(|s| s.hash == hash)
                })
            });
            let Some((blocks, snap_hash)) = matched else {
                return Ok(0);
            };
            let best_b = blocks.len();
            let snap = p
                .tail_snapshots
                .iter()
                .find(|s| s.hash == snap_hash)
                .unwrap();
            let conv_bytes = snap.conv_bytes.clone();
            let win_bytes = snap.window_kv_bytes.clone();
            // Restore window rings before binding `blocks` so any device error releases
            // the claimed blocks exactly once under `p` without self-deadlocking `work.reset()`.
            let win_res = maybe_fail_radix_window_for_test().and_then(|()| {
                restore_window_kv_bytes(&mut p.window.arenas, &work.window_blocks, &win_bytes)
            });
            if let Err(err) = win_res {
                p.global.pool.release_blocks(&blocks);
                drop(p);
                work.reset();
                return Err(err);
            }
            (blocks, conv_bytes, best_b)
        };
        work.release_graphs();
        work.global_blocks.bind(blocks);
        let conv_res =
            maybe_fail_radix_conv_for_test().and_then(|()| restore_conv_bytes(work, &conv_bytes));
        if let Err(err) = conv_res {
            // `pool` lock is released; `work.reset()` frees `global_blocks` cleanly once.
            work.reset();
            return Err(err);
        }
        let prefix_len = best_b * BLOCK_TOKENS;
        work.position = prefix_len;
        work.tokens.extend_from_slice(&tokens[..prefix_len]);
        work.saved_prefix_blocks = best_b;
        Ok(prefix_len)
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum RadixRestoreFault {
    Window,
    Conv,
}

#[cfg(test)]
std::thread_local! {
    static INJECT_RADIX_FAULT: std::cell::Cell<Option<RadixRestoreFault>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_inject_radix_fault(fault: Option<RadixRestoreFault>) {
    INJECT_RADIX_FAULT.set(fault);
}

#[cfg(test)]
fn maybe_fail_radix_window_for_test() -> Result<()> {
    if INJECT_RADIX_FAULT.get() == Some(RadixRestoreFault::Window) {
        INJECT_RADIX_FAULT.set(None);
        return Err(Error::device(
            "injected inkling radix window restore failure",
        ));
    }
    Ok(())
}

#[cfg(not(test))]
fn maybe_fail_radix_window_for_test() -> Result<()> {
    Ok(())
}

#[cfg(test)]
fn maybe_fail_radix_conv_for_test() -> Result<()> {
    if INJECT_RADIX_FAULT.get() == Some(RadixRestoreFault::Conv) {
        INJECT_RADIX_FAULT.set(None);
        return Err(Error::device("injected inkling radix conv restore failure"));
    }
    Ok(())
}

#[cfg(not(test))]
fn maybe_fail_radix_conv_for_test() -> Result<()> {
    Ok(())
}

pub(super) fn expected_conv_bytes(work: &CudaWorkspace) -> usize {
    work.conv
        .iter()
        .flat_map(|c| [&c.k_conv, &c.v_conv, &c.attn_post, &c.ffn_post])
        .map(crate::cuda::device::buffer::Buffer::bytes)
        .sum()
}

pub(super) fn expected_window_kv_bytes(
    arenas: &[PagedKvArena],
    blocks: &[crate::runtime::kv::BlockId],
) -> usize {
    arenas
        .iter()
        .map(|a| crate::cuda::kv_disk::paged_block_bytes(a).saturating_mul(blocks.len()))
        .sum()
}

pub(super) fn snapshot_conv_bytes(work: &CudaWorkspace) -> Result<Vec<u8>> {
    crate::cuda::workspace::snapshot_buffers(
        work.conv
            .iter()
            .flat_map(|c| [&c.k_conv, &c.v_conv, &c.attn_post, &c.ffn_post]),
    )
}

pub(super) fn restore_conv_bytes(work: &mut CudaWorkspace, data: &[u8]) -> Result<()> {
    crate::cuda::workspace::restore_buffers(
        work.conv
            .iter()
            .flat_map(|c| [&c.k_conv, &c.v_conv, &c.attn_post, &c.ffn_post]),
        data,
        "truncated inkling conv snapshot",
    )
}

pub(super) fn snapshot_window_kv_bytes(
    arenas: &[PagedKvArena],
    blocks: &[crate::runtime::kv::BlockId],
) -> Result<Vec<u8>> {
    kv::snapshot_blocks(arenas, blocks)
}

pub(super) fn restore_window_kv_bytes(
    arenas: &mut [PagedKvArena],
    blocks: &[crate::runtime::kv::BlockId],
    data: &[u8],
) -> Result<()> {
    kv::restore_blocks(arenas, blocks, data)
}
