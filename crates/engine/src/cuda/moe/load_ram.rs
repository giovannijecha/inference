//! Parallel Host-RAM expert pool loader for `FullRam` layers (`0 B/tok` runtime disk I/O).

use super::{
    cache::{ExpertCacheStats, ExpertLoc, LayerCache, LayerDiskBacking, LayerExpertSpec},
    transfer::{HostRamPool, TransferEngine},
};
use crate::{Error, Result, cuda::device::buffer::Buffer};

/// Reads one cold expert into `stage` from disk or `ram_pool`, updating telemetry.
pub(super) fn fill_cold_expert(
    layer: &mut LayerCache,
    expert: usize,
    stage: &mut [u8],
    stats: &mut ExpertCacheStats,
) -> Result<()> {
    let up_off = layer.spec.up_offset();
    let down_off = layer.spec.down_offset();
    match layer.location[expert] {
        ExpertLoc::Disk => {
            let disk = layer
                .disk
                .as_ref()
                .ok_or_else(|| Error::device("missing disk backing for cold expert"))?;
            let (g_part, rest) = stage.split_at_mut(up_off);
            let (u_part, d_part) = rest.split_at_mut(down_off - up_off);
            let t0 = std::time::Instant::now();
            if layer.validated[expert] {
                disk.gate
                    .read_expert_bytes_raw(expert, &mut g_part[..layer.spec.gate_bytes])?;
                disk.up
                    .read_expert_bytes_raw(expert, &mut u_part[..layer.spec.up_bytes])?;
                disk.down
                    .read_expert_bytes_raw(expert, &mut d_part[..layer.spec.down_bytes])?;
            } else {
                disk.gate
                    .read_expert_bytes(expert, &mut g_part[..layer.spec.gate_bytes])?;
                disk.up
                    .read_expert_bytes(expert, &mut u_part[..layer.spec.up_bytes])?;
                disk.down
                    .read_expert_bytes(expert, &mut d_part[..layer.spec.down_bytes])?;
                layer.validated[expert] = true;
            }
            stats.cold_read_ns += t0.elapsed().as_nanos() as u64;
            stats.disk_read_bytes +=
                (layer.spec.gate_bytes + layer.spec.up_bytes + layer.spec.down_bytes) as u64;
            Ok(())
        }
        ExpertLoc::Ram(r) => {
            let slot_bytes = layer.spec.slot_bytes();
            let r_idx = r as usize;
            stage[..slot_bytes].copy_from_slice(
                &layer.ram_pool.as_slice()[r_idx * slot_bytes..(r_idx + 1) * slot_bytes],
            );
            Ok(())
        }
        ExpertLoc::Gpu(_) => Err(Error::device("cold load requested for GPU-resident expert")),
    }
}

/// Transfers `missing` cold experts into LRU victim GPU slots on `transfer`, using
/// parallel disk batch reads, zero-D2H pinned RAM mirror H2D, or async pinned
/// 1-free-slot disjoint VRAM<->RAM DMA swap.
pub(super) fn transfer_missing_experts(
    layer: &mut LayerCache,
    transfer: &mut TransferEngine,
    stats: &mut ExpertCacheStats,
    pinned: &[bool; 256],
    missing: &[usize],
    select_victim: fn(&LayerCache, &[bool; 256]) -> Result<usize>,
) -> Result<()> {
    if !missing.is_empty() {
        layer.resident_identity = false;
    }
    let slot_bytes = layer.spec.slot_bytes();
    let all_disk = layer.disk.is_some()
        && missing
            .iter()
            .all(|&e| matches!(layer.location[e], ExpertLoc::Disk));
    if all_disk && missing.len() >= 2 {
        let disk = layer.disk.as_ref().expect("checked disk backing");
        let up_usize = layer.spec.up_offset();
        let down_usize = layer.spec.down_offset();
        let exp_disk_bytes =
            (layer.spec.gate_bytes + layer.spec.up_bytes + layer.spec.down_bytes) as u64;
        for chunk in missing.chunks(super::transfer::H2D_RING_SLOTS) {
            let tw = std::time::Instant::now();
            let (ring_slots, mut stages) = transfer.acquire_h2d_batch(chunk.len(), slot_bytes)?;
            stats.transfer_wait_ns += tw.elapsed().as_nanos() as u64;
            let t0 = std::time::Instant::now();
            super::dispatch_batch::read_cold_batch_parallel(
                layer.spec,
                up_usize,
                down_usize,
                disk,
                &layer.validated,
                chunk,
                &mut stages,
            )?;
            stats.cold_read_ns += t0.elapsed().as_nanos() as u64;
            stats.disk_read_bytes += exp_disk_bytes * chunk.len() as u64;
            drop(stages);
            for (i, &e) in chunk.iter().enumerate() {
                layer.validated[e] = true;
                let slot = select_victim(layer, pinned)?;
                let victim = layer.gpu_owner[slot] as usize;
                let gpu_addr = layer.gpu_pool.pointer() + (slot * slot_bytes) as u64;
                transfer.submit_h2d_slot(ring_slots[i], gpu_addr, slot_bytes)?;
                stats.evictions += 1;
                stats.h2d_bytes += slot_bytes as u64;
                layer.location[victim] = ExpertLoc::Disk;
                layer.location[e] = ExpertLoc::Gpu(slot as u32);
                layer.gpu_owner[slot] = e as u32;
            }
        }
        return Ok(());
    }
    for &e in missing {
        let slot = select_victim(layer, pinned)?;
        let victim = layer.gpu_owner[slot] as usize;
        let gpu_addr = layer.gpu_pool.pointer() + (slot * slot_bytes) as u64;
        stats.evictions += 1;
        match layer.location[e] {
            ExpertLoc::Disk => {
                let tw = std::time::Instant::now();
                let (ring_slot, stage) = transfer.acquire_h2d_slot(slot_bytes)?;
                stats.transfer_wait_ns += tw.elapsed().as_nanos() as u64;
                fill_cold_expert(layer, e, stage, stats)?;
                transfer.submit_h2d_slot(ring_slot, gpu_addr, slot_bytes)?;
                stats.h2d_bytes += slot_bytes as u64;
                layer.location[victim] = ExpertLoc::Disk;
            }
            ExpertLoc::Ram(r) => {
                let r_idx = r as usize;
                if layer.ram_mirror {
                    if let Some(src) = layer.ram_pool.pinned_ptr_at(r_idx * slot_bytes) {
                        transfer.submit_h2d_direct(src, gpu_addr, slot_bytes)?;
                    } else {
                        let (ring_slot, stage) = transfer.acquire_h2d_slot(slot_bytes)?;
                        stage[..slot_bytes].copy_from_slice(
                            &layer.ram_pool.as_slice()
                                [r_idx * slot_bytes..(r_idx + 1) * slot_bytes],
                        );
                        transfer.submit_h2d_slot(ring_slot, gpu_addr, slot_bytes)?;
                    }
                    stats.h2d_bytes += slot_bytes as u64;
                    layer.location[victim] = ExpertLoc::Ram(victim as u32);
                } else if let Some(free_slot) = layer.free_ram_slot {
                    let dst_d2h = layer
                        .ram_pool
                        .pinned_mut_ptr_at(free_slot as usize * slot_bytes)
                        .expect("pinned disjoint RAM pool");
                    let src_h2d = layer
                        .ram_pool
                        .pinned_ptr_at(r_idx * slot_bytes)
                        .expect("pinned disjoint RAM pool");
                    transfer.submit_d2h_direct(dst_d2h, gpu_addr, slot_bytes)?;
                    transfer.submit_h2d_direct(src_h2d, gpu_addr, slot_bytes)?;
                    stats.d2h_bytes += slot_bytes as u64;
                    stats.h2d_bytes += slot_bytes as u64;
                    layer.location[victim] = ExpertLoc::Ram(free_slot);
                    layer.free_ram_slot = Some(r);
                } else {
                    let ram_range = r_idx * slot_bytes..(r_idx + 1) * slot_bytes;
                    let (ring_slot, stage) = transfer.acquire_h2d_slot(slot_bytes)?;
                    stage[..slot_bytes]
                        .copy_from_slice(&layer.ram_pool.as_slice()[ram_range.clone()]);
                    transfer.copy_d2h_async(gpu_addr, slot_bytes)?;
                    transfer.submit_h2d_slot(ring_slot, gpu_addr, slot_bytes)?;
                    transfer.sync_transfer()?;
                    layer.ram_pool.as_mut_slice()[ram_range]
                        .copy_from_slice(transfer.d2h_slice(slot_bytes));
                    stats.d2h_bytes += slot_bytes as u64;
                    stats.h2d_bytes += slot_bytes as u64;
                    layer.location[victim] = ExpertLoc::Ram(r);
                }
            }
            ExpertLoc::Gpu(_) => unreachable!("missing expert already on GPU"),
        }
        layer.location[e] = ExpertLoc::Gpu(slot as u32);
        layer.gpu_owner[slot] = e as u32;
    }
    Ok(())
}

/// Populates one layer's GPU pool and Host RAM pool (supporting clean RAM mirror
/// `ram_slots == num_experts`, disjoint GPU+RAM split, or disk-backed GPU LRU).
#[allow(clippy::too_many_arguments)]
pub(super) fn populate_layer_pools<F>(
    layer_idx: usize,
    spec: LayerExpertSpec,
    gpu_slots: usize,
    ram_slots: usize,
    ram_mirror: bool,
    disk: Option<&LayerDiskBacking>,
    gpu_pool: &Buffer,
    ram_pool: &mut HostRamPool,
    transfer: &mut TransferEngine,
    location: &mut [ExpertLoc],
    gpu_owner: &mut [u32],
    validated: &mut [bool],
    fill_expert: &mut F,
) -> Result<()>
where
    F: FnMut(usize, usize, &mut [u8], &mut [u8], &mut [u8]) -> Result<()>,
{
    let slot_bytes = spec.slot_bytes();
    let up_off = spec.up_offset();
    let down_off = spec.down_offset();
    if ram_mirror {
        populate_ram_pool(
            layer_idx,
            spec,
            0,
            ram_slots,
            disk,
            ram_pool.as_mut_slice(),
            location,
            validated,
            fill_expert,
        )?;
        if gpu_slots > 0 {
            if let Some(src) = ram_pool.pinned_ptr_at(0) {
                transfer.submit_h2d_direct(src, gpu_pool.pointer(), gpu_slots * slot_bytes)?;
            } else {
                for slot in 0..gpu_slots {
                    let (rs, stage) = transfer.acquire_h2d_slot(slot_bytes)?;
                    stage[..slot_bytes].copy_from_slice(
                        &ram_pool.as_slice()[slot * slot_bytes..(slot + 1) * slot_bytes],
                    );
                    let dst = gpu_pool.pointer() + (slot * slot_bytes) as u64;
                    transfer.submit_h2d_slot(rs, dst, slot_bytes)?;
                }
            }
            for (slot, owner) in gpu_owner.iter_mut().enumerate() {
                location[slot] = ExpertLoc::Gpu(slot as u32);
                *owner = slot as u32;
            }
        }
        if should_drop_layer_page_cache(gpu_slots, ram_slots, spec.num_experts) {
            drop_layer_page_cache(disk);
        }
        return Ok(());
    }
    for (slot, owner) in gpu_owner.iter_mut().enumerate() {
        let (ring_slot, stage) = transfer.acquire_h2d_slot(slot_bytes)?;
        let (g_part, rest) = stage.split_at_mut(up_off);
        let (u_part, d_part) = rest.split_at_mut(down_off - up_off);
        fill_expert(
            layer_idx,
            slot,
            &mut g_part[..spec.gate_bytes],
            &mut u_part[..spec.up_bytes],
            &mut d_part[..spec.down_bytes],
        )?;
        let dst = gpu_pool.pointer() + (slot * slot_bytes) as u64;
        transfer.submit_h2d_slot(ring_slot, dst, slot_bytes)?;
        location[slot] = ExpertLoc::Gpu(slot as u32);
        validated[slot] = true;
        *owner = slot as u32;
    }
    let ram_init_bytes = ram_slots * slot_bytes;
    populate_ram_pool(
        layer_idx,
        spec,
        gpu_slots,
        ram_slots,
        disk,
        &mut ram_pool.as_mut_slice()[..ram_init_bytes],
        location,
        validated,
        fill_expert,
    )?;
    if should_drop_layer_page_cache(gpu_slots, ram_slots, spec.num_experts) {
        drop_layer_page_cache(disk);
    }
    Ok(())
}

/// Returns `true` once every expert of the layer resides in GPU VRAM and/or
/// Host RAM, so disk backing will not be read again during inference.
pub(super) const fn should_drop_layer_page_cache(
    gpu_slots: usize,
    ram_slots: usize,
    num_experts: usize,
) -> bool {
    gpu_slots.saturating_add(ram_slots) >= num_experts
}

fn drop_layer_page_cache(disk: Option<&LayerDiskBacking>) {
    if let Some(d) = disk {
        d.gate.drop_page_cache();
        d.up.drop_page_cache();
        d.down.drop_page_cache();
    }
}

/// Populates `ram_pool` for `experts = start_expert..start_expert + ram_slots`, using
/// 8-thread parallel `pread` when `disk` is present, or `fill_expert` otherwise.
/// Preserves existing `ExpertLoc::Gpu(_)` entries when `ram_slots == spec.num_experts` (clean mirror).
#[allow(clippy::too_many_arguments)]
pub(super) fn populate_ram_pool<F>(
    layer_idx: usize,
    spec: LayerExpertSpec,
    start_expert: usize,
    ram_slots: usize,
    disk: Option<&LayerDiskBacking>,
    ram_pool: &mut [u8],
    location: &mut [ExpertLoc],
    validated: &mut [bool],
    fill_expert: &mut F,
) -> Result<()>
where
    F: FnMut(usize, usize, &mut [u8], &mut [u8], &mut [u8]) -> Result<()>,
{
    if ram_slots == 0 {
        return Ok(());
    }
    let slot_bytes = spec.slot_bytes();
    let up_off = spec.up_offset();
    let down_off = spec.down_offset();
    if let Some(d) = disk
        && ram_slots >= 8
    {
        let workers = 8.min(ram_slots);
        let chunk_slots = ram_slots.div_ceil(workers);
        let chunk_bytes = chunk_slots * slot_bytes;
        let mut results: Vec<Result<()>> = (0..workers).map(|_| Ok(())).collect();
        std::thread::scope(|s| {
            for ((w_idx, dst_chunk), res) in ram_pool
                .chunks_mut(chunk_bytes)
                .enumerate()
                .zip(results.iter_mut())
            {
                let start_r = w_idx * chunk_slots;
                let count_r = dst_chunk.len() / slot_bytes;
                s.spawn(move || {
                    for local in 0..count_r {
                        let expert = start_expert + start_r + local;
                        let dst = &mut dst_chunk[local * slot_bytes..(local + 1) * slot_bytes];
                        let (g_part, rest) = dst.split_at_mut(up_off);
                        let (u_part, d_part) = rest.split_at_mut(down_off - up_off);
                        if let Err(err) = d
                            .gate
                            .read_expert_bytes(expert, &mut g_part[..spec.gate_bytes])
                            .and_then(|()| {
                                d.up.read_expert_bytes(expert, &mut u_part[..spec.up_bytes])
                            })
                            .and_then(|()| {
                                d.down
                                    .read_expert_bytes(expert, &mut d_part[..spec.down_bytes])
                            })
                        {
                            *res = Err(err);
                            return;
                        }
                    }
                });
            }
        });
        for r in results {
            r?;
        }
        for r in 0..ram_slots {
            let expert = start_expert + r;
            if !matches!(location[expert], ExpertLoc::Gpu(_)) {
                location[expert] = ExpertLoc::Ram(r as u32);
            }
            validated[expert] = true;
        }
        return Ok(());
    }
    for r in 0..ram_slots {
        let expert = start_expert + r;
        let dst = &mut ram_pool[r * slot_bytes..(r + 1) * slot_bytes];
        let (g_part, rest) = dst.split_at_mut(up_off);
        let (u_part, d_part) = rest.split_at_mut(down_off - up_off);
        fill_expert(
            layer_idx,
            expert,
            &mut g_part[..spec.gate_bytes],
            &mut u_part[..spec.up_bytes],
            &mut d_part[..spec.down_bytes],
        )?;
        if !matches!(location[expert], ExpertLoc::Gpu(_)) {
            location[expert] = ExpertLoc::Ram(r as u32);
        }
        validated[expert] = true;
    }
    Ok(())
}

/// Warms the GPU LRU cache during streaming prefill by promoting the hottest
/// RAM-resident cold experts from the tile into the least-used GPU slots.
pub(super) fn warm_prefill_lru(
    layer: &mut LayerCache,
    transfer: &mut TransferEngine,
    stats: &mut ExpertCacheStats,
    tick: &mut u64,
    by_expert: &[Vec<u32>],
    cold_experts: &[usize],
    select_victim: fn(&LayerCache, &[bool; 256]) -> Result<usize>,
) -> Result<()> {
    if layer.gpu_slots == 0 || layer.gpu_slots >= layer.spec.num_experts || cold_experts.is_empty()
    {
        return Ok(());
    }
    let base = *tick;
    let mut max_cnt = 0_u64;
    for (e, list) in by_expert.iter().enumerate() {
        let c = list.len() as u64;
        if c > 0 {
            layer.last_used[e] = base.saturating_add(c);
            if c > max_cnt {
                max_cnt = c;
            }
        }
    }
    *tick = base.saturating_add(max_cnt.max(1));

    let mut ranked: Vec<(usize, usize)> = cold_experts
        .iter()
        .copied()
        .filter(|&e| matches!(layer.location[e], ExpertLoc::Ram(_)))
        .map(|e| (by_expert[e].len(), e))
        .collect();
    if ranked.is_empty() {
        return Ok(());
    }
    ranked.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
    let mut promote = [0_usize; 4];
    let mut n_promote = 0_usize;
    let pinned = [false; 256];
    let min_gpu_cnt = layer
        .gpu_owner
        .iter()
        .map(|&e| by_expert[e as usize].len())
        .min()
        .unwrap_or(0);
    for (cnt, e) in ranked.into_iter().take(4) {
        if cnt > min_gpu_cnt {
            promote[n_promote] = e;
            n_promote += 1;
        }
    }
    if n_promote == 0 {
        return Ok(());
    }
    transfer.wait_compute_before_transfer()?;
    transfer_missing_experts(
        layer,
        transfer,
        stats,
        &pinned,
        &promote[..n_promote],
        select_victim,
    )?;
    transfer.wait_transfer_on_compute()
}

#[cfg(test)]
#[path = "load_ram_tests.rs"]
mod tests;
