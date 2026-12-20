//! Streaming SHA-256 over local files with optional bounded-window Linux
//! page-cache release for large immutable weight artifacts.

use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

use super::{kv::sha256::Sha256, page_cache};

/// Minimum file size and completed-window stride for bounded-cache scans.
pub const LARGE_FILE_CACHE_WINDOW_BYTES: u64 = 64 * 1024 * 1024;

/// Fixed application read buffer size (`1 MiB`), kept independent of the
/// `64 MiB` page-cache release window.
const READ_BUFFER_BYTES: usize = 1024 * 1024;

/// Summary of best-effort page-cache hints issued during a file hash scan.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[allow(dead_code)]
pub(crate) struct ScanAdviceStats {
    pub(crate) windows_attempted: usize,
    pub(crate) bytes_advised: u64,
    pub(crate) windows_failed: usize,
}

impl ScanAdviceStats {
    fn record(&mut self, ok: bool, len: u64) {
        self.windows_attempted += 1;
        if ok {
            self.bytes_advised = self.bytes_advised.saturating_add(len);
        } else {
            self.windows_failed += 1;
        }
    }
}

/// Constant-space incremental tracker of completed page-aligned scan windows.
///
/// Safety and scoping invariants:
/// - Tracks only bytes already hashed from the stream.
/// - Emits strictly non-overlapping, contiguous, positive-length intervals
///   whose start and length fit in `i64` (never passes `len == 0` through EOF).
/// - Mid-stream flushes align to exact multiples of `window_bytes` (aligned to
///   whole OS pages); the final EOF tail flushes only complete hashed OS pages
///   when total consumed bytes reached at least one full window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WindowTracker {
    window_bytes: u64,
    page_size: u64,
    consumed_bytes: u64,
    advised_end: u64,
    overflowed: bool,
}

impl WindowTracker {
    pub(crate) fn new(window_bytes: u64, page_size: u64) -> Option<Self> {
        if page_size == 0 || !page_size.is_power_of_two() || window_bytes < page_size {
            return None;
        }
        let aligned_window = window_bytes & !(page_size - 1);
        if aligned_window == 0 {
            return None;
        }
        Some(Self {
            window_bytes: aligned_window,
            page_size,
            consumed_bytes: 0,
            advised_end: 0,
            overflowed: false,
        })
    }

    pub(crate) fn on_bytes(&mut self, count: usize) -> Option<(u64, u64)> {
        if self.overflowed || count == 0 {
            return None;
        }
        let Some(next) = self.consumed_bytes.checked_add(count as u64) else {
            self.overflowed = true;
            return None;
        };
        self.consumed_bytes = next;
        let ready = (self.consumed_bytes / self.window_bytes) * self.window_bytes;
        self.emit_up_to(ready)
    }

    pub(crate) fn finish_tail(&mut self) -> Option<(u64, u64)> {
        if self.overflowed || self.consumed_bytes < self.window_bytes {
            return None;
        }
        let ready = self.consumed_bytes & !(self.page_size - 1);
        self.emit_up_to(ready)
    }

    fn emit_up_to(&mut self, ready: u64) -> Option<(u64, u64)> {
        if ready <= self.advised_end {
            return None;
        }
        let start = self.advised_end;
        let len = ready - start;
        if start.checked_add(len).is_none()
            || i64::try_from(start).is_err()
            || i64::try_from(len).is_err()
        {
            return None;
        }
        self.advised_end = ready;
        Some((start, len))
    }

    #[cfg(test)]
    pub(crate) fn consumed_bytes(&self) -> u64 {
        self.consumed_bytes
    }

    #[cfg(test)]
    pub(crate) fn advised_end(&self) -> u64 {
        self.advised_end
    }

    #[cfg(test)]
    pub(crate) fn from_state_for_test(
        window_bytes: u64,
        page_size: u64,
        consumed_bytes: u64,
        advised_end: u64,
    ) -> Self {
        Self {
            window_bytes,
            page_size,
            consumed_bytes,
            advised_end,
            overflowed: false,
        }
    }
}

/// Formats a 32-byte SHA-256 digest as lowercase hexadecimal.
pub fn sha256_hex(digest: &[u8; 32]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(64);
    for &byte in digest {
        text.push(DIGITS[(byte >> 4) as usize] as char);
        text.push(DIGITS[(byte & 15) as usize] as char);
    }
    text
}

/// Computes the exact streaming SHA-256 digest of `path` without issuing any
/// page-cache eviction advice. Intended for executables, small manifests,
/// settings, receipts, prompts, and recently written staging files.
pub fn sha256_file(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; READ_BUFFER_BYTES];
    let (digest, _) = hash_reader_with_tracker(&mut file, &mut buf, None, |_, _| false)?;
    Ok(digest)
}

/// Convenience wrapper returning the lowercase hex SHA-256 of `path` without
/// page-cache eviction advice.
pub fn sha256_file_hex(path: &Path) -> io::Result<String> {
    Ok(sha256_hex(&sha256_file(path)?))
}

/// Computes the exact streaming SHA-256 digest of every byte of `path` in
/// order through EOF. On Linux regular files at least
/// `LARGE_FILE_CACHE_WINDOW_BYTES` (`64 MiB`), issues best-effort
/// `POSIX_FADV_DONTNEED` for each completed window on the same live read-only
/// file descriptor after hashing its bytes.
///
/// Small files (`< 64 MiB`), non-regular inputs, and non-Linux targets hash
/// identically with zero eviction advice. A failed hint never fails a valid
/// digest or masks an I/O read error.
pub fn sha256_large_file(path: &Path) -> io::Result<[u8; 32]> {
    let (digest, _) = sha256_file_with_window(path, LARGE_FILE_CACHE_WINDOW_BYTES)?;
    Ok(digest)
}

/// Convenience wrapper returning the lowercase hex SHA-256 of a large
/// immutable local artifact file using bounded-window cache release.
pub fn sha256_large_file_hex(path: &Path) -> io::Result<String> {
    Ok(sha256_hex(&sha256_large_file(path)?))
}

pub(crate) fn sha256_file_with_window(
    path: &Path,
    window_bytes: u64,
) -> io::Result<([u8; 32], ScanAdviceStats)> {
    sha256_file_with_window_hook(path, window_bytes, |file, off, len| {
        page_cache::advise_dontneed(file, off, len)
    })
}

pub(crate) fn sha256_file_with_window_hook<F>(
    path: &Path,
    window_bytes: u64,
    mut on_window: F,
) -> io::Result<([u8; 32], ScanAdviceStats)>
where
    F: FnMut(&File, u64, u64) -> bool,
{
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let tracker = if meta.is_file() && meta.len() >= window_bytes {
        page_cache::os_page_size().and_then(|ps| WindowTracker::new(window_bytes, ps))
    } else {
        None
    };
    let mut reader = &file;
    let mut buf = vec![0u8; READ_BUFFER_BYTES];
    hash_reader_with_tracker(&mut reader, &mut buf, tracker, |off, len| {
        on_window(&file, off, len)
    })
}

pub(crate) fn hash_reader_with_tracker<R, F>(
    reader: &mut R,
    buf: &mut [u8],
    mut tracker: Option<WindowTracker>,
    mut on_window: F,
) -> io::Result<([u8; 32], ScanAdviceStats)>
where
    R: Read,
    F: FnMut(u64, u64) -> bool,
{
    let mut hasher = Sha256::new();
    let mut stats = ScanAdviceStats::default();
    loop {
        match reader.read(buf) {
            Ok(0) => break,
            Ok(count) => {
                hasher.update(&buf[..count]);
                if let Some(t) = tracker.as_mut()
                    && let Some((off, len)) = t.on_bytes(count)
                {
                    stats.record(on_window(off, len), len);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    if let Some(t) = tracker.as_mut()
        && let Some((off, len)) = t.finish_tail()
    {
        stats.record(on_window(off, len), len);
    }
    Ok((hasher.finalize(), stats))
}
