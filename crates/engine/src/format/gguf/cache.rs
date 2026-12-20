//! Selective, best-effort Linux page-cache release for GGUF dense tensor ranges
//! already copied to a device.

use std::fs::File;

#[cfg(all(test, target_os = "linux"))]
pub(super) use crate::runtime::page_cache::os_page_size;

/// One validated, strictly page-aligned interior range to advise on a single shard.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct EvictRange {
    pub(super) shard: usize,
    pub(super) offset: u64,
    pub(super) len: u64,
}

/// Summary of best-effort page-cache advice issued for one `Gguf` load.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[allow(dead_code)]
pub(crate) struct AdviceStats {
    pub(crate) ranges_attempted: usize,
    pub(crate) bytes_advised: u64,
    pub(crate) ranges_failed: usize,
}

/// Bounded per-tensor tracker of dense GGUF ranges actually read through `Gguf`.
///
/// Bounded by the number of dense tensors read (`<= MAX_RECORDS` per shard),
/// never allocating per-page or per-element state.
#[derive(Debug, Default)]
pub(super) struct ReadRanges {
    ranges: Vec<(usize, u64, u64)>,
}

impl ReadRanges {
    pub(super) fn record(&mut self, shard: usize, offset: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if let Some(end) = offset.checked_add(bytes) {
            self.ranges.push((shard, offset, end));
        }
    }

    #[cfg(any(target_os = "linux", test))]
    pub(super) fn as_slice(&self) -> &[(usize, u64, u64)] {
        &self.ranges
    }
}

/// Computes strictly interior, whole-page byte intervals eligible for
/// `POSIX_FADV_DONTNEED`.
///
/// Safety and scoping invariants:
/// - Validates each range against `shard_lens[shard]` and rejects overflow or
///   empty intervals (`len == 0` in `posix_fadvise` means through EOF).
/// - Coalesces only contiguous or overlapping intervals within the same shard;
///   never crosses any gap (even 1 byte) or protected tensor range.
/// - Rounds `start` up and `end` down to whole OS pages, excluding every
///   partial boundary page that might be shared with metadata, alignment gaps,
///   lazy tensors, or neighboring untouched data.
#[cfg(any(target_os = "linux", test))]
pub(super) fn select_evictable_pages(
    ranges: &[(usize, u64, u64)],
    page_size: u64,
    shard_lens: &[u64],
) -> Vec<EvictRange> {
    if page_size == 0 || !page_size.is_power_of_two() || ranges.is_empty() {
        return Vec::new();
    }

    let mut valid: Vec<(usize, u64, u64)> = ranges
        .iter()
        .copied()
        .filter(|&(shard, start, end)| {
            shard_lens
                .get(shard)
                .is_some_and(|&file_len| start < end && end <= file_len)
        })
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }

    valid.sort_unstable();

    let mut merged: Vec<(usize, u64, u64)> = Vec::with_capacity(valid.len());
    for (shard, start, end) in valid {
        if let Some(last) = merged.last_mut()
            && last.0 == shard
            && start <= last.2
        {
            if end > last.2 {
                last.2 = end;
            }
        } else {
            merged.push((shard, start, end));
        }
    }

    let mask = page_size - 1;
    let mut out = Vec::with_capacity(merged.len());
    for (shard, start, end) in merged {
        let Some(up) = start.checked_add(mask) else {
            continue;
        };
        let aligned_start = up & !mask;
        let aligned_end = end & !mask;
        if aligned_end <= aligned_start {
            continue;
        }
        let len = aligned_end - aligned_start;
        if i64::try_from(aligned_start).is_ok() && i64::try_from(len).is_ok() {
            out.push(EvictRange {
                shard,
                offset: aligned_start,
                len,
            });
        }
    }
    out
}

/// Best-effort Linux page-cache release over the original opened shard
/// descriptors. Callers must unmap their own `MappedFile` views first.
/// Non-Linux platforms are an explicit no-op.
pub(super) fn advise_dontneed_ranges(
    files: &[File],
    shard_lens: &[u64],
    read_ranges: &ReadRanges,
) -> AdviceStats {
    #[cfg(target_os = "linux")]
    {
        use crate::runtime::page_cache;

        let Some(page_size) = page_cache::os_page_size() else {
            return AdviceStats::default();
        };
        let plan = select_evictable_pages(read_ranges.as_slice(), page_size, shard_lens);
        let mut stats = AdviceStats::default();
        for range in plan {
            let Some(file) = files.get(range.shard) else {
                continue;
            };
            if range.len == 0
                || i64::try_from(range.offset).is_err()
                || i64::try_from(range.len).is_err()
            {
                continue;
            }
            stats.ranges_attempted += 1;
            if page_cache::advise_dontneed(file, range.offset, range.len) {
                stats.bytes_advised = stats.bytes_advised.saturating_add(range.len);
            } else {
                stats.ranges_failed += 1;
            }
        }
        stats
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (files, shard_lens, read_ranges);
        AdviceStats::default()
    }
}
