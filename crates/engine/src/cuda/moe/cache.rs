//! Bounded GPU LRU expert cache with clean read-only file backing (zero D2H
//! evictions, pipelined multi-slot pinned H2D ring) and disjoint Host RAM
//! fallback for non-file-backed / synthetic execution.

use crate::{
    Error, Result,
    cuda::{
        Cuda,
        device::buffer::Buffer,
        moe::transfer::{HostRamPool, TransferEngine},
    },
    format::gguf::lazy::LazyTensor,
    ops::WeightType,
};

const SLOT_ALIGN: usize = 256;

const fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

/// Geometry and raw GGUF encoding of one MoE layer's experts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerExpertSpec {
    pub(crate) num_experts: usize,
    pub(crate) width: usize,
    pub(crate) inner: usize,
    pub(crate) gate_kind: WeightType,
    pub(crate) up_kind: WeightType,
    pub(crate) down_kind: WeightType,
    pub(crate) gate_bytes: usize,
    pub(crate) up_bytes: usize,
    pub(crate) down_bytes: usize,
}

impl LayerExpertSpec {
    pub(crate) fn new(
        num_experts: usize,
        width: usize,
        inner: usize,
        gate_kind: WeightType,
        up_kind: WeightType,
        down_kind: WeightType,
    ) -> Result<Self> {
        let gate_bytes = gate_kind.matrix_bytes(width, inner)?;
        let up_bytes = up_kind.matrix_bytes(width, inner)?;
        let down_bytes = down_kind.matrix_bytes(inner, width)?;
        Ok(Self {
            num_experts,
            width,
            inner,
            gate_kind,
            up_kind,
            down_kind,
            gate_bytes,
            up_bytes,
            down_bytes,
        })
    }

    pub(crate) const fn up_offset(self) -> usize {
        align_up(self.gate_bytes, SLOT_ALIGN)
    }

    pub(crate) const fn down_offset(self) -> usize {
        align_up(self.up_offset() + self.up_bytes, SLOT_ALIGN)
    }

    pub(crate) const fn slot_bytes(self) -> usize {
        align_up(self.down_offset() + self.down_bytes, SLOT_ALIGN)
    }
}

/// Clean read-only disk backing for MoE experts (zero D2H on VRAM eviction;
/// hot cold-experts stay in OS clean page cache with zero swap pressure).
pub(crate) struct LayerDiskBacking {
    pub(crate) gate: LazyTensor,
    pub(crate) up: LazyTensor,
    pub(crate) down: LazyTensor,
}

/// Cumulative runtime telemetry for the expert cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ExpertCacheStats {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) evictions: u64,
    pub(crate) h2d_bytes: u64,
    pub(crate) d2h_bytes: u64,
    pub(crate) disk_read_bytes: u64,
    pub(crate) cold_read_ns: u64,
    pub(crate) transfer_wait_ns: u64,
    pub(crate) cpu_moe_ns: u64,
    pub(crate) gpu_moe_ns: u64,
    pub(crate) prefill_moe_ns: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ExpertLoc {
    Gpu(u32),
    Ram(u32),
    Disk,
}

pub(super) struct LayerCache {
    pub(super) spec: LayerExpertSpec,
    pub(super) gpu_slots: usize,
    pub(super) gpu_pool: Buffer,
    pub(super) ram_pool: HostRamPool,
    /// True when `ram_pool` holds a complete read-only copy of all `0..num_experts`
    /// (enabling zero-D2H GPU LRU evictions and zero-copy pinned H2D misses).
    pub(super) ram_mirror: bool,
    pub(super) free_ram_slot: Option<u32>,
    pub(super) disk: Option<LayerDiskBacking>,
    pub(super) location: Vec<ExpertLoc>,
    pub(super) gpu_owner: Vec<u32>,
    pub(super) last_used: Vec<u64>,
    pub(super) validated: Vec<bool>,
    /// True only when all `0..num_experts` are populated, validated, and
    /// identity-mapped (`location[e] == Gpu(e)` and `gpu_owner[e] == e`) in `gpu_pool`.
    pub(super) resident_identity: bool,
}

impl LayerCache {
    pub(super) fn is_fully_resident_identity(&self) -> bool {
        let ne = self.spec.num_experts;
        self.resident_identity
            && self.gpu_slots == ne
            && self.gpu_owner.len() == ne
            && self.location.len() == ne
            && self.gpu_pool.bytes() >= ne.saturating_mul(self.spec.slot_bytes())
    }
}

/// Device-side pointer triple for one routed MoE step (`[count * top_k]` pointers each).
#[cfg(test)]
pub(crate) struct ResolvedRoutePointers {
    pub(crate) gate_ptrs: Vec<u64>,
    pub(crate) up_ptrs: Vec<u64>,
    pub(crate) down_ptrs: Vec<u64>,
}

/// Split hit (already VRAM-resident) vs miss (async DMA in-flight) route subsets
/// so hit experts execute on `compute_stream` in parallel with cold PCIe DMA.
pub(super) struct SplitRoutePointers {
    pub(super) hit_gates: Vec<u64>,
    pub(super) hit_ups: Vec<u64>,
    pub(super) hit_downs: Vec<u64>,
    pub(super) hit_map: Vec<u32>,
    pub(super) miss_gates: Vec<u64>,
    pub(super) miss_ups: Vec<u64>,
    pub(super) miss_downs: Vec<u64>,
    pub(super) miss_map: Vec<u32>,
}

/// Multi-layer GPU LRU expert cache with clean disk backing or disjoint Host RAM swap,
/// plus optional double-buffered VRAM streaming slabs for large prefill tiles.
pub(crate) struct DisjointExpertCache {
    pub(super) layers: Vec<LayerCache>,
    pub(super) transfer: TransferEngine,
    pub(super) max_slot_bytes: usize,
    pub(super) stream_slabs: Option<super::stream::StreamSlabs>,
    pub(super) scratch: super::stream::RouteScratch,
    pub(super) situ_scales: super::situ_moe::ScaleScratch,
    pub(super) cpu_pool: Option<super::cpu_exec::CpuMoePool>,
    pub(super) tick: u64,
    pub(super) stats: ExpertCacheStats,
}

pub(super) fn select_lru_victim(layer: &LayerCache, pinned: &[bool; 256]) -> Result<usize> {
    let mut victim_slot = None;
    let mut oldest_tick = u64::MAX;
    for (slot, &owner) in layer.gpu_owner.iter().enumerate() {
        let o = owner as usize;
        if !pinned[o] && layer.last_used[o] <= oldest_tick {
            oldest_tick = layer.last_used[o];
            victim_slot = Some(slot);
        }
    }
    victim_slot.ok_or_else(|| Error::device("no unpinned GPU expert cache slot available"))
}

impl DisjointExpertCache {
    /// Allocates per-layer bounded VRAM pools (and disjoint Host RAM pools only when
    /// `disk_backings[layer]` is `None`). Experts `0..gpu_slots` stream into VRAM via
    /// the pipelined pinned H2D ring without double RAM buffering.
    pub(crate) fn build<F>(
        cuda: &Cuda,
        specs: &[LayerExpertSpec],
        gpu_slots_per_layer: &[usize],
        ram_slots_per_layer: &[usize],
        mut disk_backings: Vec<Option<LayerDiskBacking>>,
        mut fill_expert: F,
    ) -> Result<Self>
    where
        F: FnMut(usize, usize, &mut [u8], &mut [u8], &mut [u8]) -> Result<()>,
    {
        if specs.len() != gpu_slots_per_layer.len() || specs.len() != ram_slots_per_layer.len() {
            return Err(Error::invalid("expert cache layer count mismatch"));
        }
        let max_slot = specs
            .iter()
            .map(|s| s.slot_bytes())
            .max()
            .unwrap_or(SLOT_ALIGN);
        let need_d2h = specs
            .iter()
            .zip(gpu_slots_per_layer)
            .zip(ram_slots_per_layer)
            .any(|((s, &g), &r)| g > 0 && r > 0 && r < s.num_experts);
        let has_full_ram = gpu_slots_per_layer
            .iter()
            .zip(ram_slots_per_layer)
            .any(|(&g, &r)| g == 0 && r > 0);
        let mut transfer = TransferEngine::new(&cuda.context, max_slot, need_d2h)?;
        let mut layers = Vec::with_capacity(specs.len());

        for (layer_idx, &spec) in specs.iter().enumerate() {
            let gpu_slots = gpu_slots_per_layer[layer_idx].min(spec.num_experts);
            let ram_mirror =
                ram_slots_per_layer[layer_idx] >= spec.num_experts && gpu_slots < spec.num_experts;
            let ram_slots = if ram_mirror {
                spec.num_experts
            } else {
                ram_slots_per_layer[layer_idx].min(spec.num_experts - gpu_slots)
            };
            let disk = disk_backings.get_mut(layer_idx).and_then(Option::take);
            if gpu_slots == 0 && ram_slots < spec.num_experts {
                return Err(Error::invalid(
                    "expert cache requires >= 1 GPU slot/layer unless full layer is in Host RAM",
                ));
            }
            if gpu_slots + ram_slots < spec.num_experts && disk.is_none() {
                return Err(Error::invalid(
                    "experts exceeding GPU+RAM cache require disk backing",
                ));
            }

            let slot_bytes = spec.slot_bytes();
            let gpu_pool = Buffer::new(&cuda.context, (gpu_slots * slot_bytes).max(256), false)?;
            let has_disjoint_spare = !ram_mirror && gpu_slots > 0 && ram_slots > 0;
            let ram_alloc_slots = ram_slots + usize::from(has_disjoint_spare);
            let mut ram_pool = HostRamPool::allocate(&cuda.context, ram_alloc_slots * slot_bytes)?;
            let free_ram_slot = if has_disjoint_spare && ram_pool.is_pinned() {
                Some(ram_slots as u32)
            } else {
                None
            };
            let mut location = vec![ExpertLoc::Disk; spec.num_experts];
            let mut gpu_owner = vec![0_u32; gpu_slots];
            let last_used = vec![0_u64; spec.num_experts];
            let mut validated = vec![false; spec.num_experts];

            super::load_ram::populate_layer_pools(
                layer_idx,
                spec,
                gpu_slots,
                ram_slots,
                ram_mirror,
                disk.as_ref(),
                &gpu_pool,
                &mut ram_pool,
                &mut transfer,
                &mut location,
                &mut gpu_owner,
                &mut validated,
                &mut fill_expert,
            )?;

            let resident_identity = gpu_slots == spec.num_experts
                && gpu_owner.len() == spec.num_experts
                && location.len() == spec.num_experts
                && gpu_pool.bytes() >= spec.num_experts.saturating_mul(slot_bytes)
                && (0..spec.num_experts).all(|e| {
                    location[e] == ExpertLoc::Gpu(e as u32)
                        && gpu_owner[e] == e as u32
                        && validated[e]
                });
            layers.push(LayerCache {
                spec,
                gpu_slots,
                gpu_pool,
                ram_pool,
                ram_mirror,
                free_ram_slot,
                disk,
                location,
                gpu_owner,
                last_used,
                validated,
                resident_identity,
            });
        }
        transfer.sync_transfer()?;
        let mut scratch = super::stream::RouteScratch::default();
        if layers.iter().any(|l| l.gpu_slots == l.spec.num_experts) {
            scratch.ensure(cuda, 64)?;
        }

        let need_cpu_pool = has_full_ram
            && layers
                .iter()
                .any(|l| l.gpu_slots == 0 && !l.ram_pool.is_empty() && !l.ram_pool.is_pinned());
        Ok(Self {
            layers,
            transfer,
            max_slot_bytes: max_slot,
            stream_slabs: None,
            scratch,
            situ_scales: Default::default(),
            cpu_pool: need_cpu_pool.then(super::cpu_exec::CpuMoePool::new),
            tick: 0,
            stats: ExpertCacheStats::default(),
        })
    }

    pub(crate) fn stats(&self) -> ExpertCacheStats {
        self.stats
    }

    /// Ensures every expert in `route_ids` is resident in VRAM for `layer`, performing
    /// zero-D2H pipelined async H2D loads for disk-backed / mirrored layers (or async
    /// pinned disjoint VRAM<->RAM swap), and returns device pointers matching `route_ids`.
    #[cfg(test)]
    pub(crate) fn prepare_layer_routes(
        &mut self,
        layer_idx: usize,
        route_ids: &[u32],
    ) -> Result<ResolvedRoutePointers> {
        let split = self.prepare_layer_routes_inner(layer_idx, route_ids, true)?;
        let n = route_ids.len();
        let mut gate_ptrs = vec![0_u64; n];
        let mut up_ptrs = vec![0_u64; n];
        let mut down_ptrs = vec![0_u64; n];
        for (i, &r) in split.hit_map.iter().enumerate() {
            gate_ptrs[r as usize] = split.hit_gates[i];
            up_ptrs[r as usize] = split.hit_ups[i];
            down_ptrs[r as usize] = split.hit_downs[i];
        }
        for (i, &r) in split.miss_map.iter().enumerate() {
            gate_ptrs[r as usize] = split.miss_gates[i];
            up_ptrs[r as usize] = split.miss_ups[i];
            down_ptrs[r as usize] = split.miss_downs[i];
        }
        Ok(ResolvedRoutePointers {
            gate_ptrs,
            up_ptrs,
            down_ptrs,
        })
    }

    /// Queues cold misses asynchronously on `transfer` without blocking `compute_stream`
    /// and returns separated `(hit, miss)` route pointers so hits overlap with PCIe DMA.
    pub(super) fn prepare_layer_routes_overlapped(
        &mut self,
        layer_idx: usize,
        route_ids: &[u32],
    ) -> Result<SplitRoutePointers> {
        self.prepare_layer_routes_inner(layer_idx, route_ids, false)
    }

    fn prepare_layer_routes_inner(
        &mut self,
        layer_idx: usize,
        route_ids: &[u32],
        sync_compute: bool,
    ) -> Result<SplitRoutePointers> {
        let layer = &mut self.layers[layer_idx];
        let num_experts = layer.spec.num_experts;
        let slot_bytes = layer.spec.slot_bytes();
        let up_off = layer.spec.up_offset() as u64;
        let down_off = layer.spec.down_offset() as u64;

        let mut pinned = [false; 256];
        let mut was_hit = [false; 256];
        if num_experts > pinned.len() {
            return Err(Error::invalid("expert count exceeds 256"));
        }
        let mut missing = [0_usize; 256];
        let mut num_missing = 0_usize;
        for &raw_id in route_ids {
            let e = raw_id as usize;
            if e >= num_experts {
                return Err(Error::invalid("routed expert id out of range"));
            }
            if !pinned[e] {
                pinned[e] = true;
                match layer.location[e] {
                    ExpertLoc::Gpu(_) => {
                        self.stats.hits += 1;
                        was_hit[e] = true;
                    }
                    ExpertLoc::Ram(_) | ExpertLoc::Disk => {
                        self.stats.misses += 1;
                        missing[num_missing] = e;
                        num_missing += 1;
                    }
                }
            }
        }

        let unique_required = pinned[..num_experts].iter().filter(|&&p| p).count();
        if unique_required > layer.gpu_slots {
            return Err(Error::unsupported(format!(
                "layer {layer_idx} batch needs {unique_required} unique experts, cache holds {}",
                layer.gpu_slots
            )));
        }

        if num_missing > 0 {
            if sync_compute {
                self.transfer.wait_compute_before_transfer()?;
            }
            super::load_ram::transfer_missing_experts(
                layer,
                &mut self.transfer,
                &mut self.stats,
                &pinned,
                &missing[..num_missing],
                select_lru_victim,
            )?;
            if sync_compute {
                self.transfer.wait_transfer_on_compute()?;
            }
        }

        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        let mut out = SplitRoutePointers {
            hit_gates: Vec::with_capacity(route_ids.len()),
            hit_ups: Vec::with_capacity(route_ids.len()),
            hit_downs: Vec::with_capacity(route_ids.len()),
            hit_map: Vec::with_capacity(route_ids.len()),
            miss_gates: Vec::with_capacity(num_missing.min(route_ids.len())),
            miss_ups: Vec::with_capacity(num_missing.min(route_ids.len())),
            miss_downs: Vec::with_capacity(num_missing.min(route_ids.len())),
            miss_map: Vec::with_capacity(num_missing.min(route_ids.len())),
        };
        for (r_idx, &raw_id) in route_ids.iter().enumerate() {
            let e = raw_id as usize;
            layer.last_used[e] = now;
            let ExpertLoc::Gpu(slot) = layer.location[e] else {
                return Err(Error::device("prepared expert missing from GPU cache"));
            };
            let base = layer.gpu_pool.pointer() + (slot as usize * slot_bytes) as u64;
            if was_hit[e] {
                out.hit_gates.push(base);
                out.hit_ups.push(base + up_off);
                out.hit_downs.push(base + down_off);
                out.hit_map.push(r_idx as u32);
            } else {
                out.miss_gates.push(base);
                out.miss_ups.push(base + up_off);
                out.miss_downs.push(base + down_off);
                out.miss_map.push(r_idx as u32);
            }
        }
        Ok(out)
    }
}
