//! Streaming sequential extent writer and integrity-verified slice reader for
//! the persistent content-addressed SSD prefix cache.
#![cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]

use super::{
    disk_cache_bg::BgSaveSession,
    disk_cache_format::{
        CHUNK_SIZE, CheckpointEntry, CheckpointRecord, DiskHeader, DiskPrefixKey, EXTENT_ALIGN,
        FIXED_HEADER_BYTES, KvSliceEntry, KvSliceSpec, encode_header, parse_and_validate_header,
    },
    sha256::{FastChunkHasher, Sha256},
};
use crate::Result;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::PathBuf,
};

/// Reusable streaming I/O buffer size (`8 MiB`).
pub(crate) const IO_BUF_BYTES: usize = 8 * 1024 * 1024;

/// Incremental 4 MiB chunk integrity hasher used by the background extent writer.
pub(crate) struct StreamingExtentHasher {
    total_written: u64,
    chunk_offset: usize,
    chunk_index: u64,
    chunk_hasher: FastChunkHasher,
    chunk_tags: Vec<[u8; 16]>,
}

impl StreamingExtentHasher {
    pub(crate) fn new() -> Self {
        Self {
            total_written: 0,
            chunk_offset: 0,
            chunk_index: 0,
            chunk_hasher: FastChunkHasher::new(0),
            chunk_tags: Vec::new(),
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_written += data.len() as u64;
        while !data.is_empty() {
            let room = CHUNK_SIZE - self.chunk_offset;
            let take = room.min(data.len());
            self.chunk_hasher.update(&data[..take]);
            self.chunk_offset += take;
            data = &data[take..];
            if self.chunk_offset == CHUNK_SIZE {
                let finished = std::mem::replace(
                    &mut self.chunk_hasher,
                    FastChunkHasher::new(self.chunk_index + 1),
                );
                self.chunk_tags.push(finished.finalize());
                self.chunk_index += 1;
                self.chunk_offset = 0;
            }
        }
    }

    pub(crate) fn finish(mut self) -> (u64, Vec<[u8; 16]>) {
        if self.chunk_offset > 0 {
            self.chunk_tags.push(self.chunk_hasher.finalize());
        }
        (self.total_written, self.chunk_tags)
    }
}

/// Producer-side slice validator that feeds bounded chunks to the background writer.
pub(crate) struct BulkExtentWriter<'a> {
    bg: &'a mut BgSaveSession,
    slice_specs: &'a [KvSliceSpec],
    current_slice: usize,
    slice_written: u64,
}

impl<'a> BulkExtentWriter<'a> {
    pub(crate) fn new_bg(bg: &'a mut BgSaveSession, slice_specs: &'a [KvSliceSpec]) -> Self {
        Self {
            bg,
            slice_specs,
            current_slice: 0,
            slice_written: 0,
        }
    }

    /// Streams raw bytes belonging to the current slice (may be called in chunks).
    pub(crate) fn write_bytes(&mut self, data: &[u8]) -> io::Result<()> {
        if self.current_slice >= self.slice_specs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "bulk extent writer exceeded declared slice count",
            ));
        }
        let expected = self.slice_specs[self.current_slice]
            .total_bytes()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "slice byte overflow"))?;
        let next_written = self
            .slice_written
            .checked_add(data.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "write overflow"))?;
        if next_written > expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "slice write exceeded declared byte length",
            ));
        }
        self.bg.push_bytes(data)?;
        self.slice_written = next_written;
        if self.slice_written == expected {
            self.current_slice += 1;
            self.slice_written = 0;
        }
        Ok(())
    }

    pub(crate) fn finish_bg(self) -> io::Result<()> {
        if self.current_slice != self.slice_specs.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "bulk extent writer finished before all declared slices were written",
            ));
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn drop_file_page_cache(file: &File) {
    use std::os::fd::AsRawFd;
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: `file` is a valid open descriptor for the duration of the call.
    let _ = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn drop_file_page_cache(_file: &File) {}

/// Verified sequential reader over KV slice prefixes inside a bulk extent.
pub(crate) struct VerifiedExtentReader<'a> {
    file: &'a mut File,
    header: &'a DiskHeader,
    verified_chunks: Vec<bool>,
    loaded_chunk: Option<usize>,
    buf: Vec<u8>,
}

impl<'a> VerifiedExtentReader<'a> {
    pub(crate) fn new(file: &'a mut File, header: &'a DiskHeader) -> Self {
        Self {
            file,
            header,
            verified_chunks: vec![false; header.chunk_tags.len()],
            loaded_chunk: None,
            buf: vec![0u8; CHUNK_SIZE],
        }
    }

    /// Reads `prefix_bytes` of `slice`, verifying every touched 4 MiB integrity chunk
    /// before delivering verified bytes to `sink`. Returns `Ok(false)` on corruption.
    pub(crate) fn read_slice_verified(
        &mut self,
        slice: &KvSliceEntry,
        prefix_bytes: u64,
        mut sink: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<bool> {
        if prefix_bytes == 0 {
            return Ok(true);
        }
        if prefix_bytes > slice.total_bytes {
            return Ok(false);
        }
        let rel_start = slice.offset - self.header.bulk_offset;
        let rel_end = rel_start + prefix_bytes;
        let first_chunk = (rel_start / CHUNK_SIZE as u64) as usize;
        let last_chunk = ((rel_end - 1) / CHUNK_SIZE as u64) as usize;
        for chunk_idx in first_chunk..=last_chunk {
            let chunk_rel_start = (chunk_idx as u64) * CHUNK_SIZE as u64;
            let chunk_len =
                (self.header.bulk_bytes - chunk_rel_start).min(CHUNK_SIZE as u64) as usize;
            let file_off = self.header.bulk_offset + chunk_rel_start;
            if self.loaded_chunk != Some(chunk_idx) {
                self.file.seek(SeekFrom::Start(file_off))?;
                if self.file.read_exact(&mut self.buf[..chunk_len]).is_err() {
                    self.loaded_chunk = None;
                    return Ok(false);
                }
                self.loaded_chunk = Some(chunk_idx);
            }
            if !self.verified_chunks[chunk_idx] {
                let mut h = FastChunkHasher::new(chunk_idx as u64);
                h.update(&self.buf[..chunk_len]);
                if h.finalize() != self.header.chunk_tags[chunk_idx] {
                    self.loaded_chunk = None;
                    return Ok(false);
                }
                self.verified_chunks[chunk_idx] = true;
            }
            let take_start = rel_start.saturating_sub(chunk_rel_start) as usize;
            let take_end = (rel_end - chunk_rel_start).min(chunk_len as u64) as usize;
            sink(&self.buf[take_start..take_end])?;
        }
        Ok(true)
    }
}

#[inline]
pub(crate) const fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

/// Owned metadata sent to the background writer at the start of a save job.
pub(crate) struct OwnedWriteMeta {
    pub(crate) key: DiskPrefixKey,
    pub(crate) token_count: u32,
    pub(crate) block_hashes: Vec<[u8; 32]>,
    pub(crate) checkpoints: Vec<CheckpointRecord>,
    pub(crate) slices: Vec<KvSliceSpec>,
}

pub(crate) struct FinishedEntry {
    pub(crate) id: [u8; 16],
    pub(crate) path: PathBuf,
    pub(crate) bytes: u64,
    pub(crate) header: DiskHeader,
}

pub(crate) struct ActiveJob {
    id: [u8; 16],
    pub(crate) tmp_path: PathBuf,
    final_path: PathBuf,
    meta: Box<OwnedWriteMeta>,
    cp_entries: Vec<CheckpointEntry>,
    slice_entries: Vec<KvSliceEntry>,
    cp_region_start: u64,
    bulk_offset: u64,
    bulk_bytes: u64,
    chunk_count: usize,
    writer: BufWriter<File>,
    extent: StreamingExtentHasher,
}

impl ActiveJob {
    pub(crate) fn open(
        id: [u8; 16],
        tmp_path: PathBuf,
        final_path: PathBuf,
        meta: Box<OwnedWriteMeta>,
    ) -> Result<Self> {
        let mut bulk_bytes = 0u64;
        let mut slice_rel = Vec::with_capacity(meta.slices.len());
        for s in &meta.slices {
            let len = s
                .total_bytes()
                .ok_or_else(|| crate::Error::invalid("KV slice byte size overflow"))?;
            slice_rel.push((bulk_bytes, len));
            bulk_bytes = bulk_bytes
                .checked_add(len)
                .ok_or_else(|| crate::Error::invalid("bulk KV extent size overflow"))?;
        }
        let chunk_count = if bulk_bytes == 0 {
            0usize
        } else {
            bulk_bytes.div_ceil(CHUNK_SIZE as u64) as usize
        };
        let var_header_bytes = meta.block_hashes.len() * 32
            + meta.checkpoints.len() * 52
            + meta.slices.len() * 36
            + chunk_count * 16;
        let cp_region_start = (FIXED_HEADER_BYTES + var_header_bytes) as u64;
        let mut cp_entries = Vec::with_capacity(meta.checkpoints.len());
        let mut cp_cursor = cp_region_start;
        for cp in &meta.checkpoints {
            let len = cp.payload.len() as u64;
            cp_entries.push(CheckpointEntry {
                token_pos: cp.token_pos,
                offset: cp_cursor,
                len,
                sha256: Sha256::digest(&cp.payload),
            });
            cp_cursor = cp_cursor
                .checked_add(len)
                .ok_or_else(|| crate::Error::invalid("checkpoint offset overflow"))?;
        }
        let bulk_offset = align_up(cp_cursor, EXTENT_ALIGN);
        let slice_entries: Vec<KvSliceEntry> = meta
            .slices
            .iter()
            .zip(slice_rel)
            .map(|(&spec, (rel, total_bytes))| KvSliceEntry {
                spec,
                offset: bulk_offset + rel,
                total_bytes,
            })
            .collect();

        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, file);
        writer.write_all(&vec![0u8; cp_region_start as usize])?;
        for cp in &meta.checkpoints {
            writer.write_all(&cp.payload)?;
        }
        let pad = (bulk_offset - cp_cursor) as usize;
        if pad > 0 {
            let zeros = vec![0u8; pad.min(64 * 1024)];
            let mut left = pad;
            while left > 0 {
                let step = left.min(zeros.len());
                writer.write_all(&zeros[..step])?;
                left -= step;
            }
        }
        Ok(Self {
            id,
            tmp_path,
            final_path,
            meta,
            cp_entries,
            slice_entries,
            cp_region_start,
            bulk_offset,
            bulk_bytes,
            chunk_count,
            writer,
            extent: StreamingExtentHasher::new(),
        })
    }

    pub(crate) fn write_chunk(&mut self, data: &[u8]) -> io::Result<()> {
        self.writer.write_all(data)?;
        self.extent.update(data);
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<FinishedEntry> {
        let (written_bulk, chunk_tags) = self.extent.finish();
        if written_bulk != self.bulk_bytes || chunk_tags.len() != self.chunk_count {
            return Err(crate::Error::invalid(
                "bulk KV extent byte or chunk count mismatch",
            ));
        }
        self.writer.flush()?;
        let header_bytes = encode_header(
            self.meta.key,
            self.meta.token_count,
            self.bulk_offset,
            self.bulk_bytes,
            &self.meta.block_hashes,
            &self.cp_entries,
            &self.slice_entries,
            &chunk_tags,
        );
        debug_assert_eq!(header_bytes.len(), self.cp_region_start as usize);
        let mut file = self.writer.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header_bytes)?;
        file.sync_data()?;
        drop_file_page_cache(&file);
        drop(file);
        fs::rename(&self.tmp_path, &self.final_path)?;
        let bytes = self.bulk_offset + self.bulk_bytes;
        let header = File::open(&self.final_path)
            .ok()
            .and_then(|mut f| parse_and_validate_header(&mut f, bytes))
            .ok_or_else(|| {
                let _ = fs::remove_file(&self.final_path);
                crate::Error::invalid("saved disk cache entry failed header verification")
            })?;
        Ok(FinishedEntry {
            id: self.id,
            path: self.final_path,
            bytes,
            header,
        })
    }
}
