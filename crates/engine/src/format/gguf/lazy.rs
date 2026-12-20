//! On-demand disk-backed tensor reader for tables too large for RAM (e.g. PLE)
//! and per-expert lazy slicing without duplicating file contents in page cache.

use std::{
    fs::{File, OpenOptions},
    path::PathBuf,
    sync::Arc,
};

use crate::{
    Error, Result, cpu,
    format::{gguf::GgufTensor, weights::WeightType},
};

/// A validated, read-only handle to a rank-2 or rank-3 GGUF tensor on disk.
/// Rows or expert slabs are read via positioned I/O (`pread` / `seek_read`) and
/// validated on demand, keeping resident host RAM at zero.
#[derive(Clone, Debug)]
pub(crate) struct LazyTensor {
    file: Arc<File>,
    path: Option<PathBuf>,
    offset: u64,
    bytes: u64,
    kind: WeightType,
    columns: usize,
    rows: usize,
    experts: usize,
    row_bytes: usize,
    expert_bytes: u64,
    expert_stride: u64,
    expert_inner_offset: u64,
}

#[allow(dead_code)] // Used by lazy PLE / beyond-memory MoE loaders in Phase 3.
impl LazyTensor {
    pub(super) fn from_matrix(
        file: Arc<File>,
        path: Option<PathBuf>,
        tensor: GgufTensor,
    ) -> Result<Self> {
        if tensor.shape.len() != 2 {
            return Err(Error::invalid("lazy matrix requires rank-2 GGUF tensor"));
        }
        let columns = tensor.shape[0];
        let rows = tensor.shape[1];
        let row_bytes = tensor
            .kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("lazy matrix width incompatible with encoding"))?;
        let expected = (row_bytes as u64)
            .checked_mul(rows as u64)
            .ok_or_else(|| Error::invalid("lazy matrix byte count overflow"))?;
        if expected != tensor.bytes {
            return Err(Error::invalid("lazy matrix byte count mismatch"));
        }
        Ok(Self {
            file,
            path,
            offset: tensor.offset,
            bytes: tensor.bytes,
            kind: tensor.kind,
            columns,
            rows,
            experts: 1,
            row_bytes,
            expert_bytes: expected,
            expert_stride: expected,
            expert_inner_offset: 0,
        })
    }

    /// Reopens the backing file with an independent OS handle and random-access
    /// hint (`FILE_FLAG_RANDOM_ACCESS` on Windows) so concurrent worker threads
    /// execute parallel NVMe reads without sharing a synchronous handle lock.
    pub(crate) fn reopen_random_access(&self) -> Self {
        let Some(path) = &self.path else {
            return self.clone();
        };
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
            opts.custom_flags(FILE_FLAG_RANDOM_ACCESS);
        }
        let Ok(file) = opts.open(path) else {
            return self.clone();
        };
        Self {
            file: Arc::new(file),
            ..self.clone()
        }
    }

    pub(super) fn from_experts(file: Arc<File>, tensor: GgufTensor) -> Result<Self> {
        if tensor.shape.len() != 3 {
            return Err(Error::invalid("lazy experts require rank-3 GGUF tensor"));
        }
        let columns = tensor.shape[0];
        let rows = tensor.shape[1];
        let experts = tensor.shape[2];
        let row_bytes = tensor
            .kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("lazy expert width incompatible with encoding"))?;
        let expert_bytes = tensor.expert_bytes()?;
        let expected = expert_bytes
            .checked_mul(experts as u64)
            .ok_or_else(|| Error::invalid("lazy experts byte count overflow"))?;
        if expected != tensor.bytes {
            return Err(Error::invalid("lazy experts byte count mismatch"));
        }
        Ok(Self {
            file,
            path: None,
            offset: tensor.offset,
            bytes: tensor.bytes,
            kind: tensor.kind,
            columns,
            rows,
            experts,
            row_bytes,
            expert_bytes,
            expert_stride: expert_bytes,
            expert_inner_offset: 0,
        })
    }

    pub(crate) fn kind(&self) -> WeightType {
        self.kind
    }

    /// Hints to the OS kernel to drop clean file page-cache pages for this
    /// tensor once copied into VRAM or `ram_pool`, preventing double-caching
    /// and swap pressure on memory-constrained hosts.
    pub(crate) fn drop_page_cache(&self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            const POSIX_FADV_DONTNEED: i32 = 4;
            unsafe extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            if let (Ok(off), Ok(len)) = (i64::try_from(self.offset), i64::try_from(self.bytes)) {
                // SAFETY: `self.file` is an open read-only file descriptor; hint-only syscall.
                unsafe {
                    let _ = posix_fadvise(self.file.as_raw_fd(), off, len, POSIX_FADV_DONTNEED);
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_experts(
        file: Arc<File>,
        offset: u64,
        kind: WeightType,
        columns: usize,
        rows: usize,
        experts: usize,
    ) -> Result<Self> {
        let row_bytes = kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("test lazy expert width incompatible"))?;
        let expert_bytes = (row_bytes as u64) * (rows as u64);
        let bytes = expert_bytes * (experts as u64);
        Ok(Self {
            file,
            path: None,
            offset,
            bytes,
            kind,
            columns,
            rows,
            experts,
            row_bytes,
            expert_bytes,
            expert_stride: expert_bytes,
            expert_inner_offset: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_test_file(
        file: Arc<File>,
        kind: WeightType,
        columns: usize,
        rows: usize,
    ) -> Result<Self> {
        let row_bytes = kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("test lazy matrix width incompatible"))?;
        let bytes = (row_bytes as u64) * (rows as u64);
        Ok(Self {
            file,
            path: None,
            offset: 0,
            bytes,
            kind,
            columns,
            rows,
            experts: 1,
            row_bytes,
            expert_bytes: bytes,
            expert_stride: bytes,
            expert_inner_offset: 0,
        })
    }

    pub(crate) fn columns(&self) -> usize {
        self.columns
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn experts(&self) -> usize {
        self.experts
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub(crate) fn expert_bytes(&self) -> usize {
        self.expert_bytes as usize
    }

    /// Splits a fused `[columns, 2 * inner, experts]` tensor into `(gate, up)`
    /// half-views with zero copying or transposition.
    pub(crate) fn split_half_experts(self) -> Result<(Self, Self)> {
        if !self.rows.is_multiple_of(2) || !self.expert_bytes.is_multiple_of(2) {
            return Err(Error::invalid("fused expert tensor rows must be even"));
        }
        let half_rows = self.rows / 2;
        let half_bytes = self.expert_bytes / 2;
        let gate = Self {
            rows: half_rows,
            expert_bytes: half_bytes,
            expert_stride: self.expert_stride,
            expert_inner_offset: self.expert_inner_offset,
            ..self.clone()
        };
        let up = Self {
            rows: half_rows,
            expert_bytes: half_bytes,
            expert_stride: self.expert_stride,
            expert_inner_offset: self.expert_inner_offset + half_bytes,
            ..self
        };
        Ok((gate, up))
    }

    /// Reads and validates one row of a rank-2 tensor into `dst` (exact `row_bytes()`).
    pub(crate) fn read_row_bytes(&self, row: usize, dst: &mut [u8]) -> Result<()> {
        if row >= self.rows {
            return Err(Error::invalid("lazy tensor row index out of range"));
        }
        if dst.len() != self.row_bytes {
            return Err(Error::invalid("lazy tensor row buffer size mismatch"));
        }
        let rel = (row as u64)
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| Error::invalid("lazy tensor row offset overflow"))?;
        if rel.saturating_add(self.row_bytes as u64) > self.bytes {
            return Err(Error::invalid("lazy tensor row read exceeds tensor bounds"));
        }
        let at = self
            .offset
            .checked_add(rel)
            .ok_or_else(|| Error::invalid("lazy tensor file offset overflow"))?;
        read_exact_at(&self.file, at, dst)?;
        self.kind.validate(dst)?;
        Ok(())
    }

    /// Reads, validates, and dequantizes one row of a rank-2 tensor into `dst` (`columns()`).
    pub(crate) fn read_row_f32(
        &self,
        row: usize,
        scratch: &mut [u8],
        dst: &mut [f32],
    ) -> Result<()> {
        if dst.len() != self.columns {
            return Err(Error::invalid("lazy tensor f32 output width mismatch"));
        }
        self.read_row_bytes(row, scratch)?;
        decode_row(self.kind, scratch, dst);
        Ok(())
    }

    /// Reads and validates one expert slab of a rank-3 tensor into `dst` (`expert_bytes()`).
    pub(crate) fn read_expert_bytes(&self, expert: usize, dst: &mut [u8]) -> Result<()> {
        self.read_expert_bytes_raw(expert, dst)?;
        self.kind.validate(dst)?;
        Ok(())
    }

    /// Reads one expert slab into `dst` with bounds and EOF checks, skipping format
    /// block re-validation for experts already validated once during this session.
    pub(crate) fn read_expert_bytes_raw(&self, expert: usize, dst: &mut [u8]) -> Result<()> {
        if expert >= self.experts {
            return Err(Error::invalid("lazy expert index out of range"));
        }
        if dst.len() as u64 != self.expert_bytes {
            return Err(Error::invalid("lazy expert buffer size mismatch"));
        }
        let rel = (expert as u64)
            .checked_mul(self.expert_stride)
            .and_then(|base| base.checked_add(self.expert_inner_offset))
            .ok_or_else(|| Error::invalid("lazy expert offset overflow"))?;
        if rel.saturating_add(self.expert_bytes) > self.bytes {
            return Err(Error::invalid("lazy expert read exceeds tensor bounds"));
        }
        let at = self
            .offset
            .checked_add(rel)
            .ok_or_else(|| Error::invalid("lazy expert file offset overflow"))?;
        read_exact_at(&self.file, at, dst)
    }
}

fn decode_row(kind: WeightType, raw: &[u8], dst: &mut [f32]) {
    match kind {
        WeightType::F32 => {
            for (d, b) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                *d = cpu::f32_at(b);
            }
        }
        WeightType::Q8_0 => {
            for (vals, blk) in dst.chunks_exact_mut(32).zip(raw.chunks_exact(34)) {
                let scale = crate::cpu::math::half(u16::from_le_bytes([blk[0], blk[1]]));
                for (d, &w) in vals.iter_mut().zip(&blk[2..]) {
                    *d = scale * f32::from(w as i8);
                }
            }
        }
        other => cpu::read_encoded_row(other, raw, dst),
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    while !dst.is_empty() {
        let n = file.read_at(dst, offset)?;
        if n == 0 {
            return Err(Error::invalid("unexpected EOF reading lazy GGUF tensor"));
        }
        offset = offset
            .checked_add(n as u64)
            .ok_or_else(|| Error::invalid("lazy GGUF file offset overflow"))?;
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !dst.is_empty() {
        let n = file.seek_read(dst, offset)?;
        if n == 0 {
            return Err(Error::invalid("unexpected EOF reading lazy GGUF tensor"));
        }
        offset = offset
            .checked_add(n as u64)
            .ok_or_else(|| Error::invalid("lazy GGUF file offset overflow"))?;
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::iq_tables::KVALUES_IQ4NL;
    use crate::test_support::FileFixture;

    #[test]
    fn lazy_tensor_reads_iq4_nl_rows_and_rejects_corrupt_or_oob() {
        let mut raw = vec![0_u8; 3 * 18];
        for r in 0..3 {
            let off = r * 18;
            raw[off..off + 2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0
            for j in 0..16 {
                raw[off + 2 + j] = (((r + j) & 15) as u8) | ((((15 - j) & 15) as u8) << 4);
            }
        }
        // Corrupt row 2 scale with NaN
        raw[2 * 18..2 * 18 + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let fixture = FileFixture::write(&raw);
        let file = Arc::new(File::open(fixture.path()).unwrap());
        let tensor = GgufTensor {
            shard: 0,
            shape: vec![32, 3],
            kind: WeightType::Iq4Nl,
            offset: 0,
            bytes: raw.len() as u64,
        };
        let lazy = LazyTensor::from_matrix(file, None, tensor).unwrap();
        assert_eq!(lazy.columns(), 32);
        assert_eq!(lazy.rows(), 3);
        assert_eq!(lazy.row_bytes(), 18);

        let mut scratch = vec![0_u8; 18];
        let mut out = vec![0.0_f32; 32];
        lazy.read_row_f32(1, &mut scratch, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], f32::from(KVALUES_IQ4NL[(1 + j) & 15]));
            assert_eq!(out[16 + j], f32::from(KVALUES_IQ4NL[15 - j]));
        }
        // Row 2 has NaN scale -> must fail explicitly on demand
        assert!(lazy.read_row_f32(2, &mut scratch, &mut out).is_err());
        // Out of bounds row -> must fail explicitly
        assert!(lazy.read_row_bytes(3, &mut scratch).is_err());
    }
}
