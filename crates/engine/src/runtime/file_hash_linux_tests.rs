//! Linux ext4 `mincore` verification of bounded-window SHA-256 page-cache
//! release, excluded-path preservation, and concurrent-reader safety.

use std::{
    fs::{self, File},
    io::{Read, Write},
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use super::{
    file_hash::{
        LARGE_FILE_CACHE_WINDOW_BYTES, sha256_file, sha256_file_with_window_hook, sha256_large_file,
    },
    kv::sha256::Sha256,
    page_cache,
};

struct TempFile(PathBuf);

impl TempFile {
    fn create_filled(tag: &str, size: usize) -> (Self, [u8; 32]) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "inference-p3-linux-{}-{id}-{tag}.bin",
            std::process::id()
        ));
        let mut f = File::create(&path).unwrap();
        let mut hasher = Sha256::new();
        let mut block = vec![0u8; 1024 * 1024];
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ id;
        let mut rem = size;
        while rem > 0 {
            let take = rem.min(block.len());
            for chunk in block[..take].chunks_exact_mut(8) {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                chunk.copy_from_slice(&state.to_le_bytes());
            }
            for byte in &mut block[take - (take % 8)..take] {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (state >> 56) as u8;
            }
            f.write_all(&block[..take]).unwrap();
            hasher.update(&block[..take]);
            rem -= take;
        }
        f.sync_all().unwrap();
        drop(f);
        (Self(path), hasher.finalize())
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn evict_fixture_cold(path: &Path) {
    let f = File::open(path).unwrap();
    let len = f.metadata().unwrap().len();
    if len > 0 {
        let _ = page_cache::advise_dontneed(&f, 0, len);
    }
}

/// Passive per-file `mincore` count over `[offset, offset + len)`: maps
/// temporarily, queries residency without touching any byte, and immediately
/// unmaps before returning.
fn resident_pages_range(path: &Path, offset: usize, len: usize) -> (usize, usize) {
    const PROT_READ: i32 = 1;
    const MAP_SHARED: i32 = 1;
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
        fn mincore(addr: *mut core::ffi::c_void, length: usize, vec: *mut u8) -> i32;
    }

    let page_size = page_cache::os_page_size().unwrap() as usize;
    assert_eq!(offset % page_size, 0, "mincore offset must be page aligned");
    if len == 0 {
        return (0, 0);
    }
    let file = File::open(path).unwrap();
    let pages = len.div_ceil(page_size);
    // SAFETY: Valid read-only regular file descriptor, page-aligned offset,
    // and positive length; immediately unmapped before returning.
    let ptr = unsafe {
        mmap(
            core::ptr::null_mut(),
            len,
            PROT_READ,
            MAP_SHARED,
            file.as_raw_fd(),
            offset as i64,
        )
    };
    assert_ne!(ptr, MAP_FAILED, "mmap for passive mincore failed");
    let mut vec = vec![0u8; pages];
    let rc = unsafe { mincore(ptr, len, vec.as_mut_ptr()) };
    let unmap_rc = unsafe { munmap(ptr, len) };
    assert_eq!(rc, 0, "mincore failed");
    assert_eq!(unmap_rc, 0, "munmap failed");
    let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
    (resident, pages)
}

fn resident_pages(path: &Path) -> (usize, usize) {
    let len = File::open(path).unwrap().metadata().unwrap().len() as usize;
    resident_pages_range(path, 0, len)
}

#[test]
#[ignore = "requires Linux ext4 page-cache verification"]
fn bounded_scan_evicts_completed_windows_during_scan_and_at_eof() {
    // 5 full 8 MiB windows + 1 MiB + 7,777 B unaligned tail = 41.007 MiB.
    // Large enough to exceed 8..16 MiB kernel sequential readahead while
    // remaining compact for synthetic verification.
    let window = 8 * 1024 * 1024u64;
    let size = (5 * window as usize) + (1024 * 1024) + 7_777;
    let (fx_plain, expected_plain) = TempFile::create_filled("plain", size);
    let (fx_bounded, expected_bounded) = TempFile::create_filled("bounded", size);
    evict_fixture_cold(&fx_plain.0);
    evict_fixture_cold(&fx_bounded.0);

    let (pre_plain, total_pages) = resident_pages(&fx_plain.0);
    let (pre_bounded, _) = resident_pages(&fx_bounded.0);
    assert_eq!(pre_plain, 0, "plain fixture should start cold");
    assert_eq!(pre_bounded, 0, "bounded fixture should start cold");

    // Baseline A: plain streaming scan leaves the entire file resident.
    let d_plain = sha256_file(&fx_plain.0).unwrap();
    assert_eq!(d_plain, expected_plain);
    let (post_plain, _) = resident_pages(&fx_plain.0);
    assert!(
        post_plain >= total_pages.saturating_sub(16),
        "plain scan should leave file resident: {post_plain}/{total_pages}"
    );

    // Candidate B: bounded scan evicts after each completed window and at EOF.
    let mut trace = Vec::new();
    let (d_bounded, stats) =
        sha256_file_with_window_hook(&fx_bounded.0, window, |file, off, len| {
            let ok = page_cache::advise_dontneed(file, off, len);
            let advised_end = (off + len) as usize;
            let (behind_res, _) = resident_pages_range(&fx_bounded.0, 0, advised_end);
            let (whole_res, _) = resident_pages(&fx_bounded.0);
            trace.push((off, len, behind_res, whole_res));
            ok
        })
        .unwrap();
    assert_eq!(d_bounded, expected_bounded);
    assert_eq!(stats.windows_attempted, 6);
    assert_eq!(stats.windows_failed, 0);

    // Every completed prefix [0 .. advised_end) must be evicted immediately.
    for &(off, len, behind_res, _) in &trace {
        assert!(
            behind_res <= 64,
            "completed prefix [0..{}) retained {behind_res} pages; trace={trace:?}",
            off + len
        );
    }

    // Whole-file residency after windows stays strictly below half the file
    // (only ahead-of-cursor kernel readahead remains), and collapses at EOF.
    let peak_whole = trace.iter().map(|&(_, _, _, w)| w).max().unwrap_or(0);
    assert!(
        peak_whole < total_pages / 2,
        "peak whole-file residency after windows not bounded: {peak_whole}/{total_pages}; trace={trace:?}"
    );

    let (post_bounded, _) = resident_pages(&fx_bounded.0);
    assert!(
        post_bounded <= 64,
        "post-EOF residency should collapse near zero: {post_bounded}/{total_pages}"
    );
}

#[test]
#[ignore = "requires Linux ext4 page-cache verification"]
fn plain_scan_and_below_threshold_file_preserve_warm_cache() {
    let size = 4 * 1024 * 1024usize; // 4 MiB < 64 MiB production threshold
    let (fx, expected) = TempFile::create_filled("small-warm", size);
    evict_fixture_cold(&fx.0);

    // Warm via plain scan.
    assert_eq!(sha256_file(&fx.0).unwrap(), expected);
    let (warm_pages, total_pages) = resident_pages(&fx.0);
    assert!(
        warm_pages >= total_pages.saturating_sub(16),
        "warm fixture should be cached: {warm_pages}/{total_pages}"
    );

    // Calling sha256_large_file on a <64 MiB file must NOT evict warm pages.
    assert!(size < LARGE_FILE_CACHE_WINDOW_BYTES as usize);
    assert_eq!(sha256_large_file(&fx.0).unwrap(), expected);
    let (after_large, _) = resident_pages(&fx.0);
    assert_eq!(
        after_large, warm_pages,
        "below-threshold file must not be evicted"
    );

    // Calling sha256_file again must NOT evict warm pages.
    assert_eq!(sha256_file(&fx.0).unwrap(), expected);
    let (after_plain, _) = resident_pages(&fx.0);
    assert_eq!(after_plain, warm_pages);
}

#[test]
#[ignore = "requires Linux ext4 page-cache verification"]
fn concurrent_reader_remains_valid_during_bounded_scan() {
    let window = 4 * 1024 * 1024u64;
    let size = (4 * window as usize) + 12_345;
    let (fx, expected) = TempFile::create_filled("concurrent", size);
    evict_fixture_cold(&fx.0);

    let path = Arc::new(fx.0.clone());
    let reader_path = Arc::clone(&path);
    let handle = thread::spawn(move || {
        let mut f = File::open(&*reader_path).unwrap();
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = f.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        h.finalize()
    });

    let (bounded_digest, stats) = sha256_file_with_window_hook(&path, window, |file, off, len| {
        page_cache::advise_dontneed(file, off, len)
    })
    .unwrap();
    let reader_digest = handle.join().unwrap();

    assert_eq!(bounded_digest, expected);
    assert_eq!(reader_digest, expected);
    assert_eq!(stats.windows_attempted, 5);
    assert_eq!(stats.windows_failed, 0);
}
