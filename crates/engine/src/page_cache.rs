//! Shared, best-effort OS page-cache primitives for Linux regular files.
//!
//! Non-Linux targets compile to explicit no-ops so callers share one checked
//! boundary without duplicating platform FFI.

use std::fs::File;

/// Returns the operating system page size in bytes on Linux when positive and
/// a power of two; returns `None` on non-Linux platforms or query failure.
#[cfg(target_os = "linux")]
pub(crate) fn os_page_size() -> Option<u64> {
    const SC_PAGESIZE: i32 = 30;
    unsafe extern "C" {
        fn sysconf(name: i32) -> i64;
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe read-only OS query.
    let size = unsafe { sysconf(SC_PAGESIZE) };
    let size = u64::try_from(size).ok()?;
    if size > 0 && size.is_power_of_two() {
        Some(size)
    } else {
        None
    }
}

#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
pub(crate) fn os_page_size() -> Option<u64> {
    None
}

/// Issues a best-effort `POSIX_FADV_DONTNEED` hint on Linux for the validated
/// non-empty byte interval `[offset, offset + len)` of `file`.
///
/// Rejects `len == 0` (which in `posix_fadvise` means through EOF) and any
/// offset/length exceeding `i64::MAX` or overflowing `u64`. Returns `true`
/// only when the kernel accepted the hint (`rc == 0`).
#[cfg(target_os = "linux")]
pub(crate) fn advise_dontneed(file: &File, offset: u64, len: u64) -> bool {
    use std::os::fd::AsRawFd;
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }

    if len == 0 || offset.checked_add(len).is_none() {
        return false;
    }
    let (Ok(off), Ok(count)) = (i64::try_from(offset), i64::try_from(len)) else {
        return false;
    };
    if count <= 0 {
        return false;
    }
    // SAFETY: `file` is an open file descriptor owned by the caller; `count > 0`
    // and `POSIX_FADV_DONTNEED` is an advisory hint.
    unsafe { posix_fadvise(file.as_raw_fd(), off, count, POSIX_FADV_DONTNEED) == 0 }
}

#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
pub(crate) fn advise_dontneed(_file: &File, _offset: u64, _len: u64) -> bool {
    false
}
