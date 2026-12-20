//! Read-only OS memory-mapped file abstraction with checked bounds.
//!
//! Uses system APIs directly (`mmap`/`munmap` on Unix, `CreateFileMappingW` /
//! `MapViewOfFile` on Windows) with no external crates.
//!
//! # Safety Model & External File Invariants
//!
//! Memory-mapping exposes the underlying file's pages as a Rust `&[u8]`.
//! Because Rust `&[u8]` requires the referenced bytes to remain readable and
//! immutable for the lifetime of the borrow, `MappedFile` relies on the
//! following invariants:
//!
//! 1. **Immutable checkpoint files only**: Callers must only map local model
//!    artifacts that are not modified or truncated concurrently by another
//!    process while mapped. Concurrent writes violate `&[u8]` immutability
//!    (undefined behavior in Rust). External truncation can trigger `SIGBUS`
//!    on Unix or `EXCEPTION_IN_PAGE_ERROR` on Windows when reading unbacked
//!    pages. On Windows, `CreateFileMappingW` prevents resizing via the mapped
//!    section, while on Unix POSIX does not lock file length against external
//!    `ftruncate`. Code that must tolerate live truncation (such as sparse
//!    truncation tests) must use file-backed `Read`/`Seek` I/O instead.
//! 2. **Regular files and checked bounds**: `open` rejects non-regular files
//!    (directories, pipes, devices) and checks that file length fits in
//!    `usize`. Every untrusted offset/length lookup goes through `slice`,
//!    which uses checked arithmetic against the mapped `len`.
//! 3. **Single-owner unmapping**: `Drop` unmaps the exact `(ptr, len)` region
//!    once (and closes the Windows mapping handle), while keeping `_file` open
//!    for the full lifetime of the mapping.

use std::{fs::File, io, path::Path, ptr, slice};

use crate::{Error, Result};

/// Read-only memory-mapped view of an immutable regular checkpoint file.
///
/// See module-level safety invariants regarding concurrent external mutation
/// or truncation while mapped.
pub(crate) struct MappedFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping: *mut core::ffi::c_void,
    _file: File,
}

// SAFETY: The mapped region is immutable (`PROT_READ` / `PAGE_READONLY`) and
// remains valid for the lifetime of `MappedFile` until `Drop` unmaps it.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    /// Maps a regular file read-only into the process address space.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(Error::invalid("expected a regular file for memory mapping"));
        }
        let len = usize::try_from(meta.len())
            .map_err(|_| Error::unsupported("file exceeds platform address space"))?;
        if len == 0 {
            return Ok(Self {
                ptr: ptr::NonNull::dangling().as_ptr(),
                len: 0,
                #[cfg(windows)]
                mapping: ptr::null_mut(),
                _file: file,
            });
        }
        Self::map_non_empty(file, len)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` was mapped read-only for `self.len` bytes from a
        // regular file and stays mapped until `Drop`. Under the module safety
        // invariant, the underlying checkpoint file is not externally modified
        // or truncated while mapped.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Returns a checked byte subslice for an untrusted `[offset, offset + len)` range.
    pub(crate) fn slice(&self, offset: u64, len: u64) -> Result<&[u8]> {
        let start = usize::try_from(offset)
            .map_err(|_| Error::invalid("mapped slice offset exceeds address space"))?;
        let count = usize::try_from(len)
            .map_err(|_| Error::invalid("mapped slice length exceeds address space"))?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| Error::invalid("mapped slice range overflow"))?;
        self.as_bytes()
            .get(start..end)
            .ok_or_else(|| Error::invalid("mapped slice range out of bounds"))
    }
}

#[cfg(unix)]
mod imp {
    use super::*;
    use std::os::fd::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MADV_SEQUENTIAL: i32 = 2;
    const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;

    unsafe extern "C" {
        fn mmap(
            addr: *mut core::ffi::c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
        fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
    }

    impl MappedFile {
        pub(super) fn map_non_empty(file: File, len: usize) -> Result<Self> {
            // SAFETY: Valid read-only file descriptor, non-zero length, private mapping.
            let mapped = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if mapped == MAP_FAILED {
                return Err(Error::Io(io::Error::last_os_error()));
            }
            // Best-effort sequential hint for weight streaming; ignore failure.
            unsafe {
                let _ = madvise(mapped, len, MADV_SEQUENTIAL);
            }
            Ok(Self {
                ptr: mapped.cast::<u8>(),
                len,
                _file: file,
            })
        }
    }

    impl Drop for MappedFile {
        fn drop(&mut self) {
            if self.len != 0 {
                // SAFETY: `self.ptr` and `self.len` came from `mmap` and are unmapped once.
                unsafe {
                    let _ = munmap(self.ptr as *mut core::ffi::c_void, self.len);
                }
            }
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut core::ffi::c_void,
            security: *const core::ffi::c_void,
            protect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> *mut core::ffi::c_void;
        fn MapViewOfFile(
            mapping: *mut core::ffi::c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes: usize,
        ) -> *mut core::ffi::c_void;
        fn UnmapViewOfFile(base: *const core::ffi::c_void) -> i32;
        fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
    }

    impl MappedFile {
        pub(super) fn map_non_empty(file: File, len: usize) -> Result<Self> {
            // SAFETY: Valid file handle, read-only file mapping spanning the file size.
            let mapping = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle().cast(),
                    ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(Error::Io(io::Error::last_os_error()));
            }
            // SAFETY: `mapping` is a valid read-only file mapping handle.
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                let err = io::Error::last_os_error();
                unsafe {
                    let _ = CloseHandle(mapping);
                }
                return Err(Error::Io(err));
            }
            Ok(Self {
                ptr: view.cast::<u8>(),
                len,
                mapping,
                _file: file,
            })
        }
    }

    impl Drop for MappedFile {
        fn drop(&mut self) {
            if self.len != 0 {
                // SAFETY: `self.ptr` and `self.mapping` were created by `MapViewOfFile` /
                // `CreateFileMappingW` and are released once.
                unsafe {
                    let _ = UnmapViewOfFile(self.ptr.cast());
                    if !self.mapping.is_null() {
                        let _ = CloseHandle(self.mapping);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MappedFile;
    use std::{
        env, fs, process,
        sync::atomic::{AtomicU64, Ordering},
    };

    fn temp_path(tag: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        env::temp_dir().join(format!("inference-mmap-{}-{}-{tag}.bin", process::id(), id))
    }

    #[test]
    fn maps_empty_and_non_empty_files_with_bounds_checks() {
        let empty = temp_path("empty");
        fs::write(&empty, []).unwrap();
        let mapped = MappedFile::open(&empty).unwrap();
        assert_eq!(mapped.len(), 0);
        assert_eq!(mapped.as_bytes(), &[]);
        assert_eq!(mapped.slice(0, 0).unwrap(), &[]);
        assert!(mapped.slice(0, 1).is_err());
        drop(mapped);
        let _ = fs::remove_file(&empty);

        let path = temp_path("data");
        let data: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        fs::write(&path, &data).unwrap();
        let mapped = MappedFile::open(&path).unwrap();
        assert_eq!(mapped.len(), 1024);
        assert_eq!(mapped.slice(10, 20).unwrap(), &data[10..30]);
        assert!(mapped.slice(1020, 5).is_err());
        assert!(mapped.slice(u64::MAX, 1).is_err());
        assert!(mapped.slice(1, u64::MAX).is_err());
        drop(mapped);
        let _ = fs::remove_file(&path);

        // Non-regular paths (directories and missing files) must fail explicitly.
        assert!(MappedFile::open(&env::temp_dir()).is_err());
        assert!(MappedFile::open(&temp_path("does-not-exist")).is_err());
    }
}
