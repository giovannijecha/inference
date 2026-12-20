//! Double-buffered VRAM streaming slabs and zero-copy coalesced pinned-RAM /
//! parallel disk H2D queueing for offloaded MoE layers.

use super::{
    cache::{DisjointExpertCache, ExpertLoc},
    dispatch_batch::read_cold_into_stage,
};
use crate::{
    Result,
    cuda::{Cuda, device::buffer::Buffer},
};

/// Maximum experts per ping-pong slab (capped at `TARGET_SLAB_BYTES` per slab).
const MAX_STREAM_BATCH_EXPERTS: usize = 32;
const TARGET_SLAB_BYTES: usize = 48 << 20;

/// Lazily allocated double-buffered VRAM streaming slabs shared across all layers.
pub(super) struct StreamSlabs {
    pub(super) slabs: [Buffer; 2],
    pub(super) armed: [bool; 2],
    pub(super) slot_stride: usize,
    pub(super) batch_experts: usize,
}

impl StreamSlabs {
    pub(super) fn allocate(cuda: &Cuda, slot_stride: usize) -> Result<Self> {
        let batch_experts =
            (TARGET_SLAB_BYTES / slot_stride.max(1)).clamp(8, MAX_STREAM_BATCH_EXPERTS);
        let bytes = batch_experts * slot_stride;
        let s0 = Buffer::new(&cuda.context, bytes, false)?;
        let s1 = Buffer::new(&cuda.context, bytes, false)?;
        Ok(Self {
            slabs: [s0, s1],
            armed: [false, false],
            slot_stride,
            batch_experts,
        })
    }
}

impl DisjointExpertCache {
    pub(crate) fn ensure_stream_slabs(&mut self, cuda: &Cuda) -> Result<()> {
        if self.stream_slabs.is_none() {
            self.stream_slabs = Some(StreamSlabs::allocate(cuda, self.max_slot_bytes)?);
        }
        Ok(())
    }

    pub(super) fn queue_cold_slab(
        &mut self,
        layer_idx: usize,
        slab: usize,
        experts: &[usize],
    ) -> Result<()> {
        if experts.is_empty() {
            return Ok(());
        }
        let (slab_ptr, slab_stride, armed) = {
            let s = self.stream_slabs.as_ref().unwrap();
            (s.slabs[slab].pointer(), s.slot_stride, s.armed[slab])
        };
        if armed {
            self.transfer.transfer_wait_slab_compute(slab)?;
        }
        let layer = &mut self.layers[layer_idx];
        let slot_bytes = layer.spec.slot_bytes();
        let n = experts.len();

        // Fast path: zero-copy coalesced async DMA directly from pinned Host-RAM pool.
        if layer.ram_pool.is_pinned()
            && experts
                .iter()
                .all(|&e| matches!(layer.location[e], ExpertLoc::Ram(_)))
        {
            let mut i = 0;
            while i < n {
                let ExpertLoc::Ram(r0) = layer.location[experts[i]] else {
                    unreachable!();
                };
                let mut run = 1;
                if slab_stride == slot_bytes {
                    while i + run < n
                        && matches!(
                            layer.location[experts[i + run]],
                            ExpertLoc::Ram(rk) if rk as usize == r0 as usize + run
                        )
                    {
                        run += 1;
                    }
                }
                let src = layer
                    .ram_pool
                    .pinned_ptr_at(r0 as usize * slot_bytes)
                    .expect("pinned ram_pool");
                let dst = slab_ptr + (i * slab_stride) as u64;
                let bytes = run * slot_bytes;
                self.transfer.submit_h2d_direct(src, dst, bytes)?;
                self.stats.h2d_bytes += bytes as u64;
                i += run;
            }
            self.transfer.record_slab_transfer_done(slab)?;
            return Ok(());
        }

        // Fallback path: disk-backed or pageable RAM via the 16-slot pinned H2D ring.
        let up_off = layer.spec.up_offset();
        let down_off = layer.spec.down_offset();
        let disk_opt = layer.disk.as_ref();
        let ram_pool = layer.ram_pool.as_slice();
        let loc = layer.location.as_slice();
        let validated = layer.validated.as_slice();
        let spec = layer.spec;
        let ring_cap = super::transfer::H2D_RING_SLOTS;

        let t0 = std::time::Instant::now();
        for (chunk_idx, exp_chunk_all) in experts.chunks(ring_cap).enumerate() {
            let m = exp_chunk_all.len();
            let base_slot = chunk_idx * ring_cap;
            let (ring_slots, mut stages) = self.transfer.acquire_h2d_batch(m, slot_bytes)?;
            if m >= 4 {
                let workers = 4.min(m);
                let per_w = m.div_ceil(workers);
                let mut results: Vec<Result<()>> = (0..workers).map(|_| Ok(())).collect();
                let mut stage_chunks: Vec<&mut [&mut [u8]]> = stages.chunks_mut(per_w).collect();
                std::thread::scope(|s| {
                    for ((w_idx, st_chunk), res_slot) in
                        stage_chunks.iter_mut().enumerate().zip(results.iter_mut())
                    {
                        let base_i = w_idx * per_w;
                        let exp_sub = &exp_chunk_all[base_i..(base_i + st_chunk.len())];
                        s.spawn(move || {
                            for (&e, stage) in exp_sub.iter().zip(st_chunk.iter_mut()) {
                                if let Err(err) = read_cold_into_stage(
                                    spec, up_off, down_off, disk_opt, ram_pool, loc, validated, e,
                                    stage,
                                ) {
                                    *res_slot = Err(err);
                                    return;
                                }
                            }
                        });
                    }
                });
                for r in results {
                    r?;
                }
            } else {
                for (&e, stage) in exp_chunk_all.iter().zip(stages.iter_mut()) {
                    read_cold_into_stage(
                        spec, up_off, down_off, disk_opt, ram_pool, loc, validated, e, stage,
                    )?;
                }
            }
            drop(stages);
            for (local_i, &ring_slot) in ring_slots.iter().take(m).enumerate() {
                let dst = slab_ptr + ((base_slot + local_i) * slab_stride) as u64;
                self.transfer.submit_h2d_slot(ring_slot, dst, slot_bytes)?;
                self.stats.h2d_bytes += slot_bytes as u64;
            }
        }
        self.stats.cold_read_ns += t0.elapsed().as_nanos() as u64;
        for &e in experts {
            if matches!(layer.location[e], ExpertLoc::Disk) {
                layer.validated[e] = true;
                self.stats.disk_read_bytes +=
                    (spec.gate_bytes + spec.up_bytes + spec.down_bytes) as u64;
            }
        }
        self.transfer.record_slab_transfer_done(slab)?;
        Ok(())
    }
}
