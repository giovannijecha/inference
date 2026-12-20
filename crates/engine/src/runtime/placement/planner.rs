//! Automatic hardware-aware placement planner for resident vs beyond-memory
//! MoE execution (bounded GPU LRU expert cache + disjoint host RAM store).

#![allow(dead_code)] // Shared placement planner for offloaded MoE architectures.

use crate::{Error, Result, runtime::kv::KvPrecision};

/// Conservative VRAM headroom reserved for CUDA context, fragmentation, and display.
pub(crate) const DEFAULT_VRAM_RESERVE_BYTES: usize = 768 << 20;
/// Conservative host RAM headroom reserved for OS, driver, and runtime state.
pub(crate) const DEFAULT_HOST_RESERVE_BYTES: usize = 1536 << 20;
/// Safe host RAM headroom for automatic full-layer Host-RAM expert caching (zero swap).
pub(crate) const SAFE_HOST_CACHE_RESERVE_BYTES: usize = 3584 << 20;

/// Per-layer routed MoE footprint description for placement planning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MoeLayerFootprint {
    pub(crate) num_experts: usize,
    pub(crate) active_experts: usize,
    /// Aligned bytes of one complete expert `(gate + up + down)` on device.
    pub(crate) expert_bytes: usize,
    /// Relative per-token execution multiplicity (1 for standard layers, >1 for looped layers).
    pub(crate) execution_weight: u32,
}

impl MoeLayerFootprint {
    pub(crate) const fn total_bytes(self) -> usize {
        self.num_experts.saturating_mul(self.expert_bytes)
    }

    pub(crate) const fn min_active_bytes(self) -> usize {
        self.active_experts.saturating_mul(self.expert_bytes)
    }
}

/// Complete memory profile of one model configuration before loading weights.
#[derive(Clone, Debug)]
pub(crate) struct ModelMemoryProfile {
    pub(crate) non_moe_bytes: usize,
    pub(crate) moe_layers: Vec<MoeLayerFootprint>,
    pub(crate) workspace_bytes: usize,
    pub(crate) kv_bytes_f16: usize,
    pub(crate) kv_bytes_q8: usize,
    pub(crate) kv_bytes_q4: usize,
}

impl ModelMemoryProfile {
    pub(crate) fn total_moe_bytes(&self) -> usize {
        self.moe_layers
            .iter()
            .fold(0_usize, |acc, l| acc.saturating_add(l.total_bytes()))
    }

    pub(crate) fn kv_bytes(&self, tier: KvPrecision) -> usize {
        match tier {
            KvPrecision::F32 => self.kv_bytes_f16.saturating_mul(2),
            KvPrecision::F16 => self.kv_bytes_f16,
            KvPrecision::Q8_0 => self.kv_bytes_q8,
            KvPrecision::Q4_0 => self.kv_bytes_q4,
        }
    }
}

/// Hardware memory snapshot used by `plan_placement`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HardwareBudget {
    pub(crate) free_vram_bytes: usize,
    pub(crate) avail_host_ram_bytes: usize,
    pub(crate) vram_reserve_bytes: usize,
    pub(crate) host_reserve_bytes: usize,
}

/// Resulting verified placement plan (reported explicitly in receipts).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PlacementPlan {
    /// All weights, KV cache, and workspace fit directly in VRAM.
    Resident {
        kv_precision: KvPrecision,
        vram_used_bytes: usize,
    },
    /// Shared weights + bounded per-layer GPU LRU expert cache reside in VRAM;
    /// remaining experts live disjointly in Host RAM (with optional disk backing
    /// only if Host RAM cannot hold all non-GPU experts).
    MoeOffload {
        kv_precision: KvPrecision,
        gpu_slots_per_layer: Vec<usize>,
        ram_slots_per_layer: Vec<usize>,
        gpu_cache_bytes: usize,
        host_ram_bytes: usize,
        disk_backed: bool,
        vram_used_bytes: usize,
    },
}

/// Queries genuinely available host RAM from the OS without external crates.
pub(crate) fn host_available_memory_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
                return kb.checked_mul(1024);
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `dw_length` matches exact Win32 MEMORYSTATUSEX struct size.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 {
            usize::try_from(status.ull_avail_phys).ok()
        } else {
            None
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Computes a safe, deterministic placement plan from measured hardware budgets.
/// Never silently overflows VRAM; fails explicitly if shared weights + minimum
/// active expert cache + KV exceed usable VRAM.
pub(crate) fn plan_placement(
    profile: &ModelMemoryProfile,
    budget: HardwareBudget,
    preferred_kv: KvPrecision,
    allow_kv_downgrade: bool,
) -> Result<PlacementPlan> {
    plan_placement_split(
        profile,
        budget,
        preferred_kv,
        allow_kv_downgrade,
        false,
        false,
    )
}

/// Computes a placement plan, optionally preferring full-layer GPU + Host-RAM
/// split (zero per-layer LRU misses, zero VRAM/RAM duplication, zero disk I/O)
/// whenever all remaining layers fit within `usable_host`.
pub(crate) fn plan_placement_split(
    profile: &ModelMemoryProfile,
    budget: HardwareBudget,
    preferred_kv: KvPrecision,
    allow_kv_downgrade: bool,
    prefer_layer_split: bool,
    priority_last_layer: bool,
) -> Result<PlacementPlan> {
    let usable_vram = budget
        .free_vram_bytes
        .saturating_sub(budget.vram_reserve_bytes);
    let usable_host = budget
        .avail_host_ram_bytes
        .saturating_sub(budget.host_reserve_bytes);
    let total_moe = profile.total_moe_bytes();

    let candidates: &[KvPrecision] = if allow_kv_downgrade {
        match preferred_kv {
            KvPrecision::F32 => &[KvPrecision::F32],
            KvPrecision::F16 => &[KvPrecision::F16, KvPrecision::Q8_0, KvPrecision::Q4_0],
            KvPrecision::Q8_0 => &[KvPrecision::Q8_0, KvPrecision::Q4_0],
            KvPrecision::Q4_0 => &[KvPrecision::Q4_0],
        }
    } else {
        std::slice::from_ref(&preferred_kv)
    };

    // First try full Resident placement on preferred KV tier.
    let pref_kv_bytes = profile.kv_bytes(preferred_kv);
    let resident_need = profile
        .non_moe_bytes
        .saturating_add(total_moe)
        .saturating_add(profile.workspace_bytes)
        .saturating_add(pref_kv_bytes);
    if resident_need <= usable_vram {
        return Ok(PlacementPlan::Resident {
            kv_precision: preferred_kv,
            vram_used_bytes: resident_need,
        });
    }

    if profile.moe_layers.is_empty() {
        return Err(Error::unsupported(format!(
            "model requires {} MiB VRAM, only {} MiB usable",
            resident_need >> 20,
            usable_vram >> 20
        )));
    }

    let min_cache_bytes: usize = profile
        .moe_layers
        .iter()
        .fold(0_usize, |acc, l| acc.saturating_add(l.min_active_bytes()));

    // Try MoE offload across allowed KV precision tiers.
    for &kv in candidates {
        let fixed_vram = profile
            .non_moe_bytes
            .saturating_add(profile.workspace_bytes)
            .saturating_add(profile.kv_bytes(kv));
        if prefer_layer_split && fixed_vram < usable_vram {
            let cache_budget = usable_vram - fixed_vram;
            // Preferred: clean pinned-RAM mirror + per-layer GPU LRU when all experts fit in RAM
            // (zero D2H evictions, zero disk I/O, high Zipfian GPU hit rate across every layer).
            if total_moe <= usable_host && fixed_vram.saturating_add(min_cache_bytes) <= usable_vram
            {
                let (gpu_slots, gpu_bytes) =
                    allocate_layer_slots(&profile.moe_layers, cache_budget);
                let mut ram_slots = Vec::with_capacity(profile.moe_layers.len());
                let mut ram_bytes = 0_usize;
                for (l, &g) in profile.moe_layers.iter().zip(&gpu_slots) {
                    if g < l.num_experts {
                        ram_slots.push(l.num_experts);
                        ram_bytes = ram_bytes.saturating_add(l.total_bytes());
                    } else {
                        ram_slots.push(0);
                    }
                }
                return Ok(PlacementPlan::MoeOffload {
                    kv_precision: kv,
                    gpu_slots_per_layer: gpu_slots,
                    ram_slots_per_layer: ram_slots,
                    gpu_cache_bytes: gpu_bytes,
                    host_ram_bytes: ram_bytes,
                    disk_backed: false,
                    vram_used_bytes: fixed_vram.saturating_add(gpu_bytes),
                });
            }
            if let Some((gpu_slots, ram_slots, gpu_bytes, ram_bytes)) = allocate_full_layer_split(
                &profile.moe_layers,
                cache_budget,
                usable_host,
                priority_last_layer,
            ) {
                return Ok(PlacementPlan::MoeOffload {
                    kv_precision: kv,
                    gpu_slots_per_layer: gpu_slots,
                    ram_slots_per_layer: ram_slots,
                    gpu_cache_bytes: gpu_bytes,
                    host_ram_bytes: ram_bytes,
                    disk_backed: false,
                    vram_used_bytes: fixed_vram.saturating_add(gpu_bytes),
                });
            }
        }
        if fixed_vram.saturating_add(min_cache_bytes) > usable_vram {
            continue;
        }
        let cache_budget = usable_vram - fixed_vram;
        let (slots, gpu_cache_bytes) = if priority_last_layer && profile.moe_layers.len() > 1 {
            let last_idx = profile.moe_layers.len() - 1;
            let last_bytes = profile.moe_layers[last_idx].total_bytes();
            let prefix_min: usize = profile.moe_layers[..last_idx]
                .iter()
                .fold(0_usize, |acc, l| acc.saturating_add(l.min_active_bytes()));
            if last_bytes.saturating_add(prefix_min) <= cache_budget {
                let (mut s, used) = allocate_layer_slots(
                    &profile.moe_layers[..last_idx],
                    cache_budget - last_bytes,
                );
                s.push(profile.moe_layers[last_idx].num_experts);
                (s, used.saturating_add(last_bytes))
            } else {
                allocate_layer_slots(&profile.moe_layers, cache_budget)
            }
        } else {
            allocate_layer_slots(&profile.moe_layers, cache_budget)
        };
        let mirror_needed: usize = profile
            .moe_layers
            .iter()
            .zip(&slots)
            .filter(|(l, g)| **g < l.num_experts)
            .map(|(l, _)| l.total_bytes())
            .sum();
        if mirror_needed <= usable_host {
            let mut ram_slots = Vec::with_capacity(profile.moe_layers.len());
            let mut ram_bytes = 0_usize;
            for (l, &g) in profile.moe_layers.iter().zip(&slots) {
                if g < l.num_experts {
                    ram_slots.push(l.num_experts);
                    ram_bytes = ram_bytes.saturating_add(l.total_bytes());
                } else {
                    ram_slots.push(0);
                }
            }
            return Ok(PlacementPlan::MoeOffload {
                kv_precision: kv,
                gpu_slots_per_layer: slots,
                ram_slots_per_layer: ram_slots,
                gpu_cache_bytes,
                host_ram_bytes: ram_bytes,
                disk_backed: false,
                vram_used_bytes: fixed_vram.saturating_add(gpu_cache_bytes),
            });
        }
        let spare_bytes: usize = profile
            .moe_layers
            .iter()
            .zip(&slots)
            .filter(|(l, g)| **g > 0 && **g < l.num_experts)
            .map(|(l, _)| l.expert_bytes)
            .sum();
        let host_ram_needed = total_moe
            .saturating_sub(gpu_cache_bytes)
            .saturating_add(spare_bytes);
        let disk_backed = host_ram_needed > usable_host;
        let (ram_slots, host_ram_bytes) = if disk_backed {
            (vec![0_usize; profile.moe_layers.len()], usable_host)
        } else {
            // Start with disjoint RAM slots and upgrade as many partial-GPU layers as fit
            // inside `usable_host` to clean full-layer mirrors (eliminating D2H evictions).
            let mut r: Vec<usize> = profile
                .moe_layers
                .iter()
                .zip(&slots)
                .map(|(l, &g)| l.num_experts.saturating_sub(g))
                .collect();
            let mut used_ram = host_ram_needed;
            for (idx, (l, &g)) in profile.moe_layers.iter().zip(&slots).enumerate() {
                if g == 0 || g >= l.num_experts {
                    continue;
                }
                let upgrade_delta = g.saturating_sub(1).saturating_mul(l.expert_bytes);
                if used_ram.saturating_add(upgrade_delta) <= usable_host {
                    r[idx] = l.num_experts;
                    used_ram = used_ram.saturating_add(upgrade_delta);
                }
            }
            (r, used_ram)
        };
        return Ok(PlacementPlan::MoeOffload {
            kv_precision: kv,
            gpu_slots_per_layer: slots,
            ram_slots_per_layer: ram_slots,
            gpu_cache_bytes,
            host_ram_bytes,
            disk_backed,
            vram_used_bytes: fixed_vram.saturating_add(gpu_cache_bytes),
        });
    }

    Err(Error::unsupported(format!(
        "model shared weights + min MoE cache + KV exceed usable VRAM ({} MiB)",
        usable_vram >> 20
    )))
}

/// Assigns whole MoE layers to VRAM (`gpu_slots == num_experts`) and all remaining
/// whole layers to Host RAM (`ram_slots == num_experts`) when they fit in `usable_host`.
/// Because every layer is wholly GPU or wholly Host RAM, `StreamSlabs` is never needed.
fn allocate_full_layer_split(
    layers: &[MoeLayerFootprint],
    vram_budget: usize,
    usable_host: usize,
    priority_last_layer: bool,
) -> Option<(Vec<usize>, Vec<usize>, usize, usize)> {
    let gpu_budget = vram_budget;
    let n = layers.len();
    let mut gpu_slots = vec![0_usize; n];
    let mut ram_slots = vec![0_usize; n];
    let mut gpu_used = 0_usize;
    let mut ram_used = 0_usize;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let wa = layers[a].execution_weight.max(1);
        let wb = layers[b].execution_weight.max(1);
        wb.cmp(&wa).then_with(|| {
            if priority_last_layer && n > 0 {
                let la = usize::from(a == n - 1);
                let lb = usize::from(b == n - 1);
                lb.cmp(&la).then_with(|| a.cmp(&b))
            } else {
                a.cmp(&b)
            }
        })
    });

    for idx in order {
        let l = layers[idx];
        let sz = l.total_bytes();
        if gpu_used.saturating_add(sz) <= gpu_budget {
            gpu_slots[idx] = l.num_experts;
            gpu_used = gpu_used.saturating_add(sz);
        } else {
            ram_slots[idx] = l.num_experts;
            ram_used = ram_used.saturating_add(sz);
        }
    }
    if ram_used > usable_host {
        return None;
    }
    Some((gpu_slots, ram_slots, gpu_used, ram_used))
}

/// Allocates per-layer VRAM expert slots in descending `execution_weight` tiers
/// (filling higher-frequency layers to 100% resident before lower-weight tiers)
/// and proportionally within each tier, guaranteeing at least `active_experts`
/// slots per layer and at most `num_experts`.
fn allocate_layer_slots(layers: &[MoeLayerFootprint], budget_bytes: usize) -> (Vec<usize>, usize) {
    let mut slots: Vec<usize> = layers
        .iter()
        .map(|l| l.active_experts.min(l.num_experts))
        .collect();
    let mut used: usize = layers
        .iter()
        .zip(&slots)
        .map(|(l, &s)| s * l.expert_bytes)
        .sum();
    let mut tiers: Vec<u32> = layers.iter().map(|l| l.execution_weight.max(1)).collect();
    tiers.sort_unstable_by(|a, b| b.cmp(a));
    tiers.dedup();

    for tier in tiers {
        let remaining = budget_bytes.saturating_sub(used);
        if remaining == 0 {
            break;
        }
        let extra_total: usize = layers
            .iter()
            .zip(&slots)
            .filter(|(l, _)| l.execution_weight.max(1) == tier)
            .map(|(l, &s)| (l.num_experts - s) * l.expert_bytes)
            .sum();
        if extra_total == 0 {
            continue;
        }
        for (layer, slot) in layers.iter().zip(&mut slots) {
            if layer.execution_weight.max(1) != tier {
                continue;
            }
            let max_extra = layer.num_experts - *slot;
            if max_extra == 0 || layer.expert_bytes == 0 {
                continue;
            }
            let layer_extra_bytes = max_extra * layer.expert_bytes;
            let share =
                ((remaining as u128 * layer_extra_bytes as u128) / extra_total as u128) as usize;
            let add = (share / layer.expert_bytes).min(max_extra);
            *slot += add;
            used += add * layer.expert_bytes;
        }
        loop {
            let mut progressed = false;
            for (layer, slot) in layers.iter().zip(&mut slots) {
                if layer.execution_weight.max(1) == tier
                    && *slot < layer.num_experts
                    && used + layer.expert_bytes <= budget_bytes
                {
                    *slot += 1;
                    used += layer.expert_bytes;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }
    (slots, used)
}

#[cfg(test)]
#[path = "planner_tests.rs"]
mod tests;
