//! Asynchronous pinned-host DMA helpers for `TieredStaging`.
//! Coalesces write-plane and indexer-selection D2H transfers under one stream
//! synchronization and guards pinned host-buffer reuse with a CUDA event.

use std::ptr;

use super::tiered_sparse::TieredStaging;
use crate::{
    Result,
    cuda::{
        Cuda, attention::paged::PagedKvStorage, device::buffer::Buffer, moe::transfer::PinnedBuffer,
    },
};

impl TieredStaging {
    pub(super) fn wait_host_free(&mut self, cuda: &Cuda) -> Result<()> {
        if self.dma_armed {
            // SAFETY: `dma_done` was recorded on the default stream after reading pinned host bufs.
            cuda.context.api.check(
                unsafe { (cuda.context.api.event_wait)(self.dma_done) },
                "wait tiered staging DMA event",
            )?;
            self.dma_armed = false;
        }
        Ok(())
    }

    pub(super) fn mark_host_busy(&mut self, cuda: &Cuda) -> Result<()> {
        // SAFETY: records completion of preceding async H2D copies from pinned host bufs.
        cuda.context.api.check(
            unsafe { (cuda.context.api.event_record)(self.dma_done, ptr::null_mut()) },
            "record tiered staging DMA event",
        )?;
        self.dma_armed = true;
        Ok(())
    }

    pub(super) fn sync_stream(&mut self, cuda: &Cuda) -> Result<()> {
        // SAFETY: synchronizes the default stream, completing all pending async H2D/D2H.
        cuda.context.api.check(
            unsafe { (cuda.context.api.stream_sync)(ptr::null_mut()) },
            "sync tiered KV stream",
        )?;
        self.dma_armed = false;
        Ok(())
    }

    pub(super) fn arena_plane_ptrs(&self) -> ([u64; 4], usize) {
        match &self.arena.storage {
            PagedKvStorage::F32 { k_arena, v_arena } | PagedKvStorage::F16 { k_arena, v_arena } => {
                ([k_arena.pointer(), v_arena.pointer(), 0, 0], 2)
            }
            PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => (
                [k_q.pointer(), k_s.pointer(), v_q.pointer(), v_s.pointer()],
                4,
            ),
            PagedKvStorage::Q8 { .. } => unreachable!("validated in BlockPlaneLayout::new"),
        }
    }

    pub(super) fn upload_staged_planes_async(&self, cuda: &Cuda, n_blocks: usize) -> Result<()> {
        let (ptrs, n_planes) = self.arena_plane_ptrs();
        for (p, &ptr) in ptrs.iter().enumerate().take(n_planes) {
            let bytes = n_blocks * self.layout.planes[p];
            if bytes == 0 {
                continue;
            }
            // SAFETY: pinned host slice and device arena plane are >= `bytes`;
            // caller guards host reuse with `wait_host_free` / `mark_host_busy`.
            cuda.context.api.check(
                unsafe {
                    (cuda.context.api.upload_async)(
                        ptr,
                        self.host_buf.ptr_at(self.plane_host_off[p]),
                        bytes,
                        ptr::null_mut(),
                    )
                },
                "async upload tiered KV plane",
            )?;
        }
        Ok(())
    }

    pub(super) fn download_staged_planes_async(
        &mut self,
        cuda: &Cuda,
        n_blocks: usize,
    ) -> Result<()> {
        let (ptrs, n_planes) = self.arena_plane_ptrs();
        for (p, &ptr) in ptrs.iter().enumerate().take(n_planes) {
            let bytes = n_blocks * self.layout.planes[p];
            if bytes == 0 {
                continue;
            }
            // SAFETY: device arena plane and pinned host slice are >= `bytes`;
            // caller calls `sync_stream` before reading `host_buf`.
            cuda.context.api.check(
                unsafe {
                    (cuda.context.api.download_async)(
                        self.host_buf.mut_ptr_at(self.plane_host_off[p]),
                        ptr,
                        bytes,
                        ptr::null_mut(),
                    )
                },
                "async download tiered KV plane",
            )?;
        }
        Ok(())
    }

    pub(super) fn upload_meta_u32_async(
        &mut self,
        cuda: &Cuda,
        dst_ptr: u64,
        ids: &[u32],
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let bytes = ids.len() * 4;
        let slice = self.meta_host.as_mut_slice(0, bytes);
        for (i, &id) in ids.iter().enumerate() {
            slice[i * 4..i * 4 + 4].copy_from_slice(&id.to_ne_bytes());
        }
        // SAFETY: `meta_host` is pinned and >= `bytes`; caller guards reuse via `dma_done`.
        cuda.context.api.check(
            unsafe {
                (cuda.context.api.upload_async)(
                    dst_ptr,
                    self.meta_host.ptr_at(0),
                    bytes,
                    ptr::null_mut(),
                )
            },
            "async upload tiered KV ids",
        )
    }

    pub(super) fn queue_download_selected(
        &mut self,
        cuda: &Cuda,
        selected_blocks: &Buffer,
        selected_counts: &Buffer,
        sel_len: usize,
        count: usize,
    ) -> Result<()> {
        let need = (sel_len + count) * 4;
        if need > self.sel_host_cap {
            let new_cap = need.next_power_of_two();
            self.sel_host = PinnedBuffer::new(&cuda.context, new_cap)?;
            self.sel_host_cap = new_cap;
        }
        // SAFETY: `sel_host` is pinned with capacity >= `(sel_len + count) * 4`;
        // caller calls `sync_stream` before reading `sel_host`.
        cuda.context.api.check(
            unsafe {
                (cuda.context.api.download_async)(
                    self.sel_host.mut_ptr_at(0),
                    selected_blocks.pointer(),
                    sel_len * 4,
                    ptr::null_mut(),
                )
            },
            "async download selected blocks",
        )?;
        cuda.context.api.check(
            unsafe {
                (cuda.context.api.download_async)(
                    self.sel_host.mut_ptr_at(sel_len * 4),
                    selected_counts.pointer(),
                    count * 4,
                    ptr::null_mut(),
                )
            },
            "async download selected counts",
        )
    }

    pub(super) fn read_downloaded_selected(&mut self, sel_len: usize, count: usize) {
        self.host_sel_blocks.resize(sel_len, 0);
        self.host_sel_counts.resize(count, 0);
        let blk_bytes = self.sel_host.as_slice(0, sel_len * 4);
        for (dst, chunk) in self
            .host_sel_blocks
            .iter_mut()
            .zip(blk_bytes.chunks_exact(4))
        {
            *dst = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let cnt_bytes = self.sel_host.as_slice(sel_len * 4, count * 4);
        for (dst, chunk) in self
            .host_sel_counts
            .iter_mut()
            .zip(cnt_bytes.chunks_exact(4))
        {
            *dst = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
}
