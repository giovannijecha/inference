//! Reusable grow-only device and host scratch for routed MoE dispatch.

use super::transfer::PinnedBuffer;
use crate::{
    Result,
    cuda::{Cuda, device::buffer::Buffer},
    ops::Ops,
};

/// Reusable grow-only device and host scratch for routed MoE execution (zero per-step allocs).
/// Metadata buffers are double-buffered with pinned host staging so ping-pong slab dispatches
/// overlap async metadata + weight transfers with GPU compute without CPU stalls.
#[derive(Default)]
pub(super) struct RouteScratch {
    pub(super) route_ids: Option<Buffer>,
    pub(super) route_weights: Option<Buffer>,
    /// Contiguous per-slot device metadata: `[packed_ptrs (24B*cap) | route_map (4B*cap) | group_meta (8B*cap)]`.
    pub(super) meta_dev: [Option<Buffer>; 2],
    meta_host: [Option<PinnedBuffer>; 2],
    ids_host: Option<PinnedBuffer>,
    pub(super) cap_routes: usize,
    pub(super) alloc_id: u64,
    pub(super) host_ids: Vec<u32>,
    pub(super) host_route_map: Vec<u32>,
    pub(super) host_group_meta: Vec<u32>,
    pub(super) tmp_gates: Vec<u64>,
    pub(super) tmp_ups: Vec<u64>,
    pub(super) tmp_downs: Vec<u64>,
    pub(super) tmp_order: Vec<usize>,
}

impl RouteScratch {
    pub(super) const fn meta_offsets(cap: usize) -> (usize, usize, usize) {
        let ptrs_bytes = cap * 24;
        let rmap_bytes = cap * 4;
        let gmeta_bytes = cap * 8;
        (
            ptrs_bytes,
            ptrs_bytes + rmap_bytes,
            ptrs_bytes + rmap_bytes + gmeta_bytes,
        )
    }

    pub(super) fn ensure(&mut self, cuda: &Cuda, routes: usize) -> Result<()> {
        if self.cap_routes >= routes {
            return Ok(());
        }
        let cap = routes.next_power_of_two().max(64);
        let (_, _, total) = Self::meta_offsets(cap);
        // Allocate all replacement buffers before mutating `self` (transactional on error).
        let (r_ids, r_wts) = (cuda.allocate(cap, false)?, cuda.scratch(cap)?);
        let md = [
            Some(Buffer::new(&cuda.context, total, false)?),
            Some(Buffer::new(&cuda.context, total, false)?),
        ];
        let mh = [
            Some(PinnedBuffer::new(&cuda.context, total)?),
            Some(PinnedBuffer::new(&cuda.context, total)?),
        ];
        let ih = PinnedBuffer::new(&cuda.context, cap * 4)?;
        (
            self.route_ids,
            self.route_weights,
            self.meta_dev,
            self.meta_host,
            self.ids_host,
        ) = (Some(r_ids), Some(r_wts), md, mh, Some(ih));
        (self.cap_routes, self.alloc_id) = (cap, super::situ_kernels::next_moe_scratch_id());
        Ok(())
    }

    /// Downloads `routes` routed expert IDs via pinned host staging (avoiding
    /// pageable driver bounce copies on every MoE layer).
    pub(super) fn download_route_ids(&mut self, cuda: &Cuda, routes: usize) -> Result<()> {
        let bytes = routes * 4;
        let src_ptr = self.route_ids.as_ref().unwrap().pointer();
        let dst_pinned = self.ids_host.as_mut().unwrap().mut_ptr_at(0);
        cuda.context.api.check(
            unsafe {
                (cuda.context.api.download_async)(dst_pinned, src_ptr, bytes, std::ptr::null_mut())
            },
            "async download MoE route IDs",
        )?;
        cuda.context.synchronize()?;
        self.host_ids.resize(routes, 0);
        let raw = self.ids_host.as_ref().unwrap().as_slice(0, bytes);
        for (dst, chunk) in self.host_ids.iter_mut().zip(raw.chunks_exact(4)) {
            *dst = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }

    /// Packs `[gates | ups | downs | route_map | group_meta]` into pinned `meta_host[slot]`
    /// and submits one non-blocking `cuMemcpyHtoDAsync_v2` on the default compute stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_meta_async(
        &mut self,
        cuda: &Cuda,
        slot: usize,
        gates: &[u64],
        ups: &[u64],
        downs: &[u64],
        route_map: &[u32],
        group_meta: &[u32],
    ) -> Result<(u64, u64, u64, u64, u64)> {
        let n = gates.len();
        debug_assert_eq!(n, ups.len());
        debug_assert_eq!(n, downs.len());
        let ptrs_bytes = n * 24;
        let rmap_off = ptrs_bytes;
        let rmap_bytes = route_map.len() * 4;
        let gmeta_off = rmap_off + rmap_bytes;
        let gmeta_bytes = group_meta.len() * 4;
        let total = gmeta_off + gmeta_bytes;
        let host = self.meta_host[slot]
            .as_mut()
            .expect("meta_host initialized");
        let dst = host.as_mut_slice(0, total);
        let mut cur = 0;
        for &p in gates {
            dst[cur..cur + 8].copy_from_slice(&p.to_ne_bytes());
            cur += 8;
        }
        for &p in ups {
            dst[cur..cur + 8].copy_from_slice(&p.to_ne_bytes());
            cur += 8;
        }
        for &p in downs {
            dst[cur..cur + 8].copy_from_slice(&p.to_ne_bytes());
            cur += 8;
        }
        for &r in route_map {
            dst[cur..cur + 4].copy_from_slice(&r.to_ne_bytes());
            cur += 4;
        }
        for &g in group_meta {
            dst[cur..cur + 4].copy_from_slice(&g.to_ne_bytes());
            cur += 4;
        }
        let dev = self.meta_dev[slot].as_ref().expect("meta_dev initialized");
        let base = dev.pointer();
        if total > 0 {
            let src_ptr = self.meta_host[slot].as_ref().unwrap().ptr_at(0);
            cuda.context.api.check(
                unsafe {
                    (cuda.context.api.upload_async)(base, src_ptr, total, std::ptr::null_mut())
                },
                "async upload MoE route metadata",
            )?;
        }
        let stride = (n * 8) as u64;
        Ok((
            base,
            base + stride,
            base + 2 * stride,
            base + rmap_off as u64,
            base + gmeta_off as u64,
        ))
    }
}
