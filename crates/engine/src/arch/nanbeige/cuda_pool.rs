//! Shared VRAM `PagedKvArena` pool + zero-copy Radix prefix cache for `nanbeige`.

use crate::cuda::kv;
use std::sync::{Arc, Mutex};

use super::{
    weights::Network,
    workspace::{CudaScratch, CudaWorkspace, INITIAL_SCRATCH_CAP},
};
use crate::{
    Error, PrefixCacheStats, Result,
    cuda::Cuda,
    ops::Ops,
    runtime::{
        kv::{BLOCK_TOKENS, KvPrecision},
        placement::window,
    },
};

pub(crate) use kv::Stack as SharedPagedPool;

impl Network<Cuda> {
    pub(crate) fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.shared_pool
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .and_then(|arc| arc.lock().ok().map(|p| p.pool.stats()))
            })
            .unwrap_or_default()
    }

    pub(crate) fn effective_kv_precision(&self, context: usize) -> Result<KvPrecision> {
        if let Some(tier) =
            kv::resident_precision(&self.shared_pool, context, |p| (&p.pool, p.precision))?
        {
            return Ok(tier);
        }
        self.select_kv_precision(context)
    }
    /// Binds load options and enforces explicit per-context CUDA allocation limits
    /// immediately after weights load and before publishing the model.
    pub(crate) fn configure_load_options(mut self, options: crate::LoadOptions) -> Result<Self> {
        self.device
            .configure_allocation_limits(options.resident_vram_bytes, options.vram_budget_bytes)?;
        self.options = options;
        Ok(self)
    }

    fn mandatory_table_bytes(&self, context: usize) -> usize {
        let lanes = self.options.max_batch.unwrap_or(1).clamp(1, 16);
        lanes
            .saturating_mul(context.div_ceil(BLOCK_TOKENS))
            .saturating_mul(4)
    }

    pub(super) fn ensure_driver_headroom(
        &self,
        add_bytes: usize,
        freed_bytes: usize,
        what: &str,
    ) -> Result<()> {
        if add_bytes == 0 {
            return Ok(());
        }
        let mem = self.device.memory()?;
        let net_add = add_bytes.saturating_sub(freed_bytes);
        if mem.free.saturating_sub(net_add) < window::DRIVER_HEADROOM {
            return Err(Error::unsupported(format!(
                "{what} would leave {} MiB free VRAM, below {} MiB driver reserve",
                mem.free.saturating_sub(net_add) >> 20,
                window::DRIVER_HEADROOM >> 20
            )));
        }
        Ok(())
    }

    pub(super) fn ensure_device_budget(
        &self,
        add_bytes: usize,
        freed_bytes: usize,
        what: &str,
    ) -> Result<()> {
        if add_bytes == 0 {
            return Ok(());
        }
        let net_add = add_bytes.saturating_sub(freed_bytes);
        if let Some(remaining) = self.device.remaining_budget()
            && net_add > remaining
        {
            return Err(Error::unsupported(format!(
                "{what} requires {net_add} B additional VRAM, exceeding {remaining} B remaining budget"
            )));
        }
        self.ensure_driver_headroom(add_bytes, freed_bytes, what)
    }

    fn select_kv_precision_with_usable(
        &self,
        context: usize,
        usable: usize,
    ) -> Result<KvPrecision> {
        let target = self.options.context.unwrap_or(context).max(context);
        kv::precision(
            self.device.is_balanced(),
            self.options.kv_precision,
            usable,
            |tier| {
                self.config
                    .logical_layers()
                    .saturating_mul(target)
                    .saturating_mul(tier.bytes_per_token(self.config.heads.kv_width()))
            },
        )
    }

    fn select_kv_precision(&self, context: usize) -> Result<KvPrecision> {
        let table_bytes = self.mandatory_table_bytes(context);
        let unreserved_scratch = self.unreserved_scratch_bytes()?;
        let unmaterialized_scratch = self.unmaterialized_scratch_bytes()?;
        let usable = self.usable_vram_bytes(
            table_bytes.saturating_add(unreserved_scratch),
            table_bytes.saturating_add(unmaterialized_scratch),
        )?;
        self.select_kv_precision_with_usable(context, usable)
    }

    fn usable_vram_bytes(
        &self,
        unreserved_mandatory: usize,
        total_mandatory_late: usize,
    ) -> Result<usize> {
        let mem = self.device.memory()?;
        let live_window = window::available(mem.free, None);
        let live_floor = mem
            .free
            .saturating_sub(window::DRIVER_HEADROOM.saturating_add(total_mandatory_late));
        let live_avail = live_window.min(live_floor);
        let remaining_cap = self
            .device
            .remaining_budget()
            .or_else(|| self.options.remaining_device_budget(mem.allocated));
        Ok(match remaining_cap {
            Some(cap) => live_avail.min(cap.saturating_sub(unreserved_mandatory)),
            None => live_avail,
        })
    }

    pub(super) fn get_or_init_pool(&self, context: usize) -> Result<Arc<Mutex<SharedPagedPool>>> {
        let req_blocks = context.div_ceil(BLOCK_TOKENS);
        kv::acquire(
            &self.shared_pool,
            req_blocks,
            |p| &p.pool,
            || {
                let _dev = self.device.enter()?;
                let table_bytes = self.mandatory_table_bytes(context);
                // Atomically reserve the promised initial scratch bytes before
                // sizing optional KV pages; drops automatically on any error.
                let local_promise = if self.unreserved_scratch_bytes()? > 0 {
                    Some(self.device.reserve(CudaScratch::required_bytes(
                        &self.config,
                        INITIAL_SCRATCH_CAP,
                    ))?)
                } else {
                    None
                };
                let total_mandatory_late =
                    table_bytes.saturating_add(self.unmaterialized_scratch_bytes()?);
                // Scratch promise is already charged in `Context.reserved`, so
                // only `table_bytes` remains unreserved against `remaining_budget`.
                let usable = self.usable_vram_bytes(table_bytes, total_mandatory_late)?;
                let precision = self.select_kv_precision_with_usable(context, usable)?;
                let bytes_per_block = self.config.logical_layers()
                    * BLOCK_TOKENS
                    * precision.bytes_per_token(self.config.heads.kv_width());
                let max_vram_blocks = usable / bytes_per_block.max(1);
                if req_blocks > max_vram_blocks {
                    return Err(Error::unsupported(format!(
                        "requested context {context} ({} MiB at {}) exceeds usable VRAM ({} MiB)",
                        (req_blocks * bytes_per_block) >> 20,
                        precision.name(),
                        usable >> 20
                    )));
                }
                let base_blocks = self
                    .options
                    .context
                    .unwrap_or(context)
                    .max(context)
                    .div_ceil(BLOCK_TOKENS);
                let committed_blocks = if let Some(lanes) = self.options.max_batch {
                    base_blocks
                        .saturating_mul(lanes.clamp(1, 16))
                        .min(max_vram_blocks)
                        .max(req_blocks)
                } else {
                    base_blocks.min(max_vram_blocks).max(req_blocks)
                };
                // Hold back preferred prefill scratch/packing headroom only from
                // genuinely optional spare Radix pages above committed blocks;
                // never downgrade KV precision or committed lane capacity.
                let desired_tile = self
                    .options
                    .context
                    .unwrap_or(context)
                    .max(context)
                    .min(if self.device.is_balanced() { 512 } else { 256 });
                let desired_cap = desired_tile
                    .next_power_of_two()
                    .clamp(INITIAL_SCRATCH_CAP, 1024)
                    .max(desired_tile);
                let extra_scratch =
                    CudaScratch::required_bytes(&self.config, desired_cap).saturating_sub(
                        CudaScratch::required_bytes(&self.config, INITIAL_SCRATCH_CAP),
                    );
                let extra_pack = self
                    .device
                    .packing_peak_bytes(&self.layer_projection_matrices(), desired_tile)?;
                let spare_vram_blocks = usable
                    .saturating_sub(extra_scratch.saturating_add(extra_pack))
                    / bytes_per_block.max(1);
                let target_blocks = kv::reserve_blocks(
                    context,
                    self.options.context,
                    self.options.max_batch,
                    spare_vram_blocks.max(committed_blocks),
                );
                let pre_free = self.device.memory()?.free;
                let pool = SharedPagedPool::allocate(
                    &self.device,
                    self.config.logical_layers(),
                    self.config.heads,
                    target_blocks,
                    precision,
                )?;
                kv::verify_live_reserve(
                    &self.device,
                    &self.options,
                    pre_free,
                    window::DRIVER_HEADROOM,
                    total_mandatory_late,
                )?;
                if let Some(promise) = local_promise
                    && let Ok(mut guard) = self.shared_scratch.lock()
                    && guard.idle.is_none()
                    && guard.active == 0
                    && guard.promise.is_none()
                {
                    guard.promise = Some(promise);
                }
                Ok(pool)
            },
        )
    }

    /// Zero-copy Radix prefix restore: increments block refcounts and binds them directly.
    pub(crate) fn restore_prefix(&self, tokens: &[u32], work: &mut CudaWorkspace) -> Result<usize> {
        if !work.blocks.is_empty() {
            return Ok(0);
        }
        let _guard = self.device.enter()?;
        let matched = work
            .pool
            .lock()
            .map_err(|_| Error::invalid("paged pool lock"))?
            .claim(tokens, work.context, |n| Some((n, ())));
        let Some((blocks, ())) = matched else {
            return Ok(0);
        };
        work.blocks.bind(blocks);
        work.sealed_blocks = work.blocks.len();
        if let Err(err) = work.upload_block_table() {
            work.blocks.clear();
            work.sealed_blocks = 0;
            return Err(err);
        }
        Ok(work.sealed_blocks * BLOCK_TOKENS)
    }

    /// Zero-copy Radix prefix seal for completed `B = 16`-aligned prefix blocks.
    pub(crate) fn save_prefix(&self, tokens: &[u32], work: &mut CudaWorkspace) -> Result<()> {
        if tokens.len() < BLOCK_TOKENS || !tokens.len().is_multiple_of(BLOCK_TOKENS) {
            return Ok(());
        }
        let n_blocks = tokens.len() / BLOCK_TOKENS;
        if work.blocks.len() < n_blocks {
            return Ok(());
        }
        let mut pool = work
            .pool
            .lock()
            .map_err(|_| Error::invalid("nanbeige pool lock"))?;
        let (_, changed) =
            kv::publish(&mut pool.pool, &mut work.blocks, tokens, work.sealed_blocks);
        work.sealed_blocks = work.sealed_blocks.max(n_blocks);
        drop(pool);
        if changed {
            let _guard = self.device.enter()?;
            work.upload_block_table()?;
        }
        Ok(())
    }
}
