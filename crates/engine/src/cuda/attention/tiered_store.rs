//! Host-RAM (lazy 256-block chunks) and sparse SSD backing storage for
//! indexer-driven tiered sparse KV (`TieredSparseKv`).

use std::{
    fs::{self, File, OpenOptions},
    io,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    Error, Result,
    cuda::moe::transfer::PinnedBuffer,
    ops::Heads,
    runtime::{
        kv::{BLOCK_TOKENS, KvPrecision, SparseKvTier},
        placement::machine::default_cache_dir,
    },
};

/// Lazy host-RAM allocation granularity (`256` blocks = `2.25 MiB` for Q4_0).
const HOST_CHUNK_BLOCKS: usize = 256;

static NEXT_SWAP_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug)]
pub(super) struct BlockPlaneLayout {
    pub(super) planes: [usize; 4],
    pub(super) num_planes: usize,
    pub(super) block_bytes: usize,
}

impl BlockPlaneLayout {
    pub(super) fn new(heads: Heads, precision: KvPrecision) -> Result<Self> {
        let elems = BLOCK_TOKENS * heads.kv_width();
        let (planes, num_planes) = match precision {
            KvPrecision::F32 => ([elems * 4, elems * 4, 0, 0], 2),
            KvPrecision::F16 => ([elems * 2, elems * 2, 0, 0], 2),
            KvPrecision::Q4_0 => {
                let q = elems / 2;
                let s = (elems / 32) * 2;
                ([q, s, q, s], 4)
            }
            KvPrecision::Q8_0 => {
                return Err(Error::unsupported(
                    "tiered sparse KV supports F32, F16, and Q4_0 precision",
                ));
            }
        };
        let block_bytes: usize = planes[..num_planes].iter().sum();
        Ok(Self {
            planes,
            num_planes,
            block_bytes,
        })
    }
}

enum TieredBacking {
    Host { chunks: Vec<Option<Vec<u8>>> },
    Disk { file: File, path: PathBuf },
}

impl Drop for TieredBacking {
    fn drop(&mut self) {
        if let Self::Disk { path, .. } = self {
            let _ = fs::remove_file(path);
        }
    }
}

/// Per-layer tiered sparse KV store (`PinnedHost` lazy chunks or `SsdBacked` sparse file).
pub(crate) struct TieredSparseKv {
    #[allow(dead_code)]
    pub(crate) tier: SparseKvTier,
    pub(crate) heads: Heads,
    pub(crate) precision: KvPrecision,
    pub(crate) num_blocks: usize,
    pub(super) layout: BlockPlaneLayout,
    backing: TieredBacking,
}

impl TieredSparseKv {
    pub(crate) fn allocate(
        tier: SparseKvTier,
        heads: Heads,
        precision: KvPrecision,
        num_blocks: usize,
    ) -> Result<Self> {
        let layout = BlockPlaneLayout::new(heads, precision)?;
        let backing = match tier {
            SparseKvTier::PinnedHost => {
                let n_chunks = num_blocks.div_ceil(HOST_CHUNK_BLOCKS);
                TieredBacking::Host {
                    chunks: vec![None; n_chunks],
                }
            }
            SparseKvTier::SsdBacked => {
                let dir = default_cache_dir().join("kv_swap");
                fs::create_dir_all(&dir)?;
                let id = NEXT_SWAP_ID.fetch_add(1, Ordering::Relaxed);
                let path = dir.join(format!("kv_{}_{}.bin", std::process::id(), id));
                let file = OpenOptions::new()
                    .create(true)
                    .truncate(true)
                    .read(true)
                    .write(true)
                    .open(&path)?;
                let total_bytes = (num_blocks as u64)
                    .checked_mul(layout.block_bytes as u64)
                    .ok_or_else(|| Error::invalid("SSD KV backing size overflow"))?;
                file.set_len(total_bytes)?;
                TieredBacking::Disk { file, path }
            }
            SparseKvTier::Vram => {
                return Err(Error::invalid(
                    "TieredSparseKv requires PinnedHost or SsdBacked tier",
                ));
            }
        };
        Ok(Self {
            tier,
            heads,
            precision,
            num_blocks,
            layout,
            backing,
        })
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        if let TieredBacking::Host { chunks } = &mut self.backing {
            for slot in chunks.iter_mut() {
                *slot = None;
            }
        }
        Ok(())
    }

    pub(super) fn write_block(&mut self, blk: usize, src: &[u8]) -> Result<()> {
        debug_assert_eq!(src.len(), self.layout.block_bytes);
        match &mut self.backing {
            TieredBacking::Host { chunks } => {
                let c_idx = blk / HOST_CHUNK_BLOCKS;
                let off = (blk % HOST_CHUNK_BLOCKS) * self.layout.block_bytes;
                let chunk = chunks[c_idx]
                    .get_or_insert_with(|| vec![0_u8; HOST_CHUNK_BLOCKS * self.layout.block_bytes]);
                chunk[off..off + self.layout.block_bytes].copy_from_slice(src);
            }
            TieredBacking::Disk { file, .. } => {
                let off = blk as u64 * self.layout.block_bytes as u64;
                write_all_at(file, src, off)?;
            }
        }
        Ok(())
    }

    pub(super) fn read_block(&self, blk: usize, dst: &mut [u8]) -> Result<()> {
        debug_assert_eq!(dst.len(), self.layout.block_bytes);
        match &self.backing {
            TieredBacking::Host { chunks } => {
                let c_idx = blk / HOST_CHUNK_BLOCKS;
                let off = (blk % HOST_CHUNK_BLOCKS) * self.layout.block_bytes;
                if let Some(chunk) = &chunks[c_idx] {
                    dst.copy_from_slice(&chunk[off..off + self.layout.block_bytes]);
                } else {
                    dst.fill(0);
                }
            }
            TieredBacking::Disk { file, .. } => {
                let off = blk as u64 * self.layout.block_bytes as u64;
                read_exact_at(file, dst, off)?;
            }
        }
        Ok(())
    }

    /// Gathers `ids` from host RAM or parallel 8-thread NVMe `pread` into plane-major
    /// pinned host staging `host_buf` at `plane_host_off[0..num_planes]`.
    pub(super) fn gather_to_planes(
        &self,
        ids: &[u32],
        host_buf: &mut PinnedBuffer,
        plane_host_off: [usize; 4],
        scratch_block: &mut [u8],
    ) -> Result<()> {
        let layout = self.layout;
        match &self.backing {
            TieredBacking::Host { chunks } => {
                let n = ids.len();
                let threads = if n >= 1024 { 8.min(n / 128) } else { 1 };
                if threads <= 1 {
                    for (slot, &blk_u32) in ids.iter().enumerate() {
                        copy_host_block_to_planes(
                            chunks,
                            blk_u32 as usize,
                            layout,
                            slot,
                            host_buf,
                            plane_host_off,
                        );
                    }
                } else {
                    gather_host_parallel(chunks, ids, layout, host_buf, plane_host_off, threads);
                }
            }
            TieredBacking::Disk { file, .. } => {
                let n = ids.len();
                let threads = if n >= 16 { 8.min(n / 2) } else { 1 };
                if threads <= 1 {
                    for (slot, &blk_u32) in ids.iter().enumerate() {
                        let off = blk_u32 as u64 * layout.block_bytes as u64;
                        read_exact_at(file, scratch_block, off)?;
                        scatter_block_to_planes(
                            scratch_block,
                            layout,
                            slot,
                            host_buf,
                            plane_host_off,
                        );
                    }
                } else {
                    let chunk_len = n.div_ceil(threads);
                    let mut raw = vec![0_u8; n * layout.block_bytes];
                    std::thread::scope(|s| -> Result<()> {
                        let mut handles = Vec::with_capacity(threads);
                        for (t_idx, dst_chunk) in
                            raw.chunks_mut(chunk_len * layout.block_bytes).enumerate()
                        {
                            let start = t_idx * chunk_len;
                            let end = (start + chunk_len).min(n);
                            let sub_ids = &ids[start..end];
                            handles.push(s.spawn(move || -> Result<()> {
                                for (i, &blk_u32) in sub_ids.iter().enumerate() {
                                    let off = blk_u32 as u64 * layout.block_bytes as u64;
                                    let dst = &mut dst_chunk
                                        [i * layout.block_bytes..(i + 1) * layout.block_bytes];
                                    read_exact_at(file, dst, off)?;
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            h.join()
                                .map_err(|_| Error::invalid("SSD KV gather thread panicked"))??;
                        }
                        Ok(())
                    })?;
                    for slot in 0..n {
                        let block =
                            &raw[slot * layout.block_bytes..(slot + 1) * layout.block_bytes];
                        scatter_block_to_planes(block, layout, slot, host_buf, plane_host_off);
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn block_bytes(&self) -> usize {
        self.layout.block_bytes
    }

    /// Streams blocks `0..num_blocks` directly to `writer` (zero GPU transfer).
    pub(crate) fn stream_blocks_to_writer(
        &self,
        num_blocks: usize,
        writer: &mut crate::runtime::kv::disk_cache_io::BulkExtentWriter<'_>,
        bounce: &mut [u8],
    ) -> Result<()> {
        if num_blocks > self.num_blocks {
            return Err(Error::invalid("tiered KV save block count out of bounds"));
        }
        let bb = self.layout.block_bytes;
        match &self.backing {
            TieredBacking::Host { chunks } => {
                let mut left = num_blocks;
                for slot in chunks.iter().take(num_blocks.div_ceil(HOST_CHUNK_BLOCKS)) {
                    let take_blks = left.min(HOST_CHUNK_BLOCKS);
                    let mut rem = take_blks * bb;
                    if let Some(buf) = slot {
                        writer.write_bytes(&buf[..rem])?;
                    } else {
                        bounce.fill(0);
                        while rem > 0 {
                            let step = rem.min(bounce.len());
                            writer.write_bytes(&bounce[..step])?;
                            rem -= step;
                        }
                    }
                    left -= take_blks;
                }
            }
            TieredBacking::Disk { file, .. } => {
                let mut off = 0usize;
                let total = num_blocks * bb;
                while off < total {
                    let take = (total - off).min(bounce.len());
                    read_exact_at(file, &mut bounce[..take], off as u64)?;
                    writer.write_bytes(&bounce[..take])?;
                    off += take;
                }
            }
        }
        Ok(())
    }

    /// Streams `prefix_bytes` from a verified SSD cache slice into blocks `0..prefix_blocks`.
    pub(crate) fn stream_blocks_from_reader(
        &mut self,
        slice: &crate::runtime::kv::disk_cache_format::KvSliceEntry,
        prefix_bytes: u64,
        reader: &mut crate::runtime::kv::disk_cache_io::VerifiedExtentReader<'_>,
    ) -> Result<bool> {
        let bb = self.layout.block_bytes;
        let pb = prefix_bytes as usize;
        if !pb.is_multiple_of(bb) || pb / bb > self.num_blocks {
            return Ok(false);
        }
        let chunk_bytes = HOST_CHUNK_BLOCKS * bb;
        let mut cursor = 0usize;
        reader.read_slice_verified(slice, prefix_bytes, |mut data| {
            match &mut self.backing {
                TieredBacking::Host { chunks } => {
                    while !data.is_empty() {
                        let (c_idx, c_off) = (cursor / chunk_bytes, cursor % chunk_bytes);
                        let dst = chunks[c_idx].get_or_insert_with(|| vec![0u8; chunk_bytes]);
                        let take = (chunk_bytes - c_off).min(data.len());
                        dst[c_off..c_off + take].copy_from_slice(&data[..take]);
                        cursor += take;
                        data = &data[take..];
                    }
                }
                TieredBacking::Disk { file, .. } => {
                    write_all_at(file, data, cursor as u64)?;
                    cursor += data.len();
                }
            }
            Ok(())
        })
    }
}

fn copy_host_block_to_planes(
    chunks: &[Option<Vec<u8>>],
    blk: usize,
    layout: BlockPlaneLayout,
    slot: usize,
    host_buf: &mut PinnedBuffer,
    plane_host_off: [usize; 4],
) {
    let c_idx = blk / HOST_CHUNK_BLOCKS;
    let c_off = (blk % HOST_CHUNK_BLOCKS) * layout.block_bytes;
    if let Some(chunk) = &chunks[c_idx] {
        scatter_block_to_planes(
            &chunk[c_off..c_off + layout.block_bytes],
            layout,
            slot,
            host_buf,
            plane_host_off,
        );
    } else {
        for (p, &p_off) in plane_host_off.iter().enumerate().take(layout.num_planes) {
            let pb = layout.planes[p];
            host_buf.as_mut_slice(p_off + slot * pb, pb).fill(0);
        }
    }
}

fn gather_host_parallel(
    chunks: &[Option<Vec<u8>>],
    ids: &[u32],
    layout: BlockPlaneLayout,
    host_buf: &mut PinnedBuffer,
    plane_host_off: [usize; 4],
    threads: usize,
) {
    let n = ids.len();
    let chunk_slots = n.div_ceil(threads);
    // Split the single pinned staging buffer into disjoint per-plane mutable slices.
    let mut plane_slices: Vec<&mut [u8]> = Vec::with_capacity(layout.num_planes);
    let total_cap =
        plane_host_off[layout.num_planes - 1] + n * layout.planes[layout.num_planes - 1];
    let mut rest = host_buf.as_mut_slice(0, total_cap);
    let mut cursor = 0_usize;
    for (p, &p_off) in plane_host_off.iter().enumerate().take(layout.num_planes) {
        let gap = p_off - cursor;
        let (_, tail) = rest.split_at_mut(gap);
        let need = n * layout.planes[p];
        let (mine, next) = tail.split_at_mut(need);
        plane_slices.push(mine);
        rest = next;
        cursor = p_off + need;
    }
    let mut per_thread_planes: Vec<Vec<&mut [u8]>> = (0..threads)
        .map(|_| Vec::with_capacity(layout.num_planes))
        .collect();
    for (p, slice) in plane_slices.into_iter().enumerate() {
        let pb = layout.planes[p];
        for (t_idx, part) in slice.chunks_mut(chunk_slots * pb).enumerate() {
            per_thread_planes[t_idx].push(part);
        }
    }
    std::thread::scope(|s| {
        for (t_idx, mut dst_planes) in per_thread_planes.into_iter().enumerate() {
            let start = t_idx * chunk_slots;
            if start >= n {
                continue;
            }
            let end = (start + chunk_slots).min(n);
            let sub_ids = &ids[start..end];
            s.spawn(move || {
                for (local_slot, &blk_u32) in sub_ids.iter().enumerate() {
                    let blk = blk_u32 as usize;
                    let c_idx = blk / HOST_CHUNK_BLOCKS;
                    let c_off = (blk % HOST_CHUNK_BLOCKS) * layout.block_bytes;
                    if let Some(chunk) = &chunks[c_idx] {
                        let block = &chunk[c_off..c_off + layout.block_bytes];
                        let mut src_off = 0_usize;
                        for (p, dst_p) in dst_planes.iter_mut().enumerate() {
                            let pb = layout.planes[p];
                            dst_p[local_slot * pb..(local_slot + 1) * pb]
                                .copy_from_slice(&block[src_off..src_off + pb]);
                            src_off += pb;
                        }
                    } else {
                        for (p, dst_p) in dst_planes.iter_mut().enumerate() {
                            let pb = layout.planes[p];
                            dst_p[local_slot * pb..(local_slot + 1) * pb].fill(0);
                        }
                    }
                }
            });
        }
    });
}

fn scatter_block_to_planes(
    block: &[u8],
    layout: BlockPlaneLayout,
    slot: usize,
    host_buf: &mut PinnedBuffer,
    plane_host_off: [usize; 4],
) {
    let mut src_off = 0_usize;
    for (p, &p_off) in plane_host_off.iter().enumerate().take(layout.num_planes) {
        let pb = layout.planes[p];
        host_buf
            .as_mut_slice(p_off + slot * pb, pb)
            .copy_from_slice(&block[src_off..src_off + pb]);
        src_off += pb;
    }
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short KV read",
                ));
            }
            done += n;
        }
        Ok(())
    }
}

fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_write(&buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::WriteZero, "short KV write"));
            }
            done += n;
        }
        Ok(())
    }
}
