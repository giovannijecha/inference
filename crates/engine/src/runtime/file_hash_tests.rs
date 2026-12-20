//! Portable regression tests for streaming SHA-256 file scans and
//! bounded-window page-cache arithmetic.

use std::{
    fs,
    io::{self, Read},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use super::{
    file_hash::{
        LARGE_FILE_CACHE_WINDOW_BYTES, WindowTracker, hash_reader_with_tracker, sha256_file,
        sha256_file_hex, sha256_file_with_window_hook, sha256_hex, sha256_large_file,
        sha256_large_file_hex,
    },
    kv::sha256::Sha256,
};

const EMPTY_SHA: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
const ABC_SHA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
const NIST_448_SHA: &str = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "inference-file-hash-{}-{id}-{tag}.bin",
            std::process::id()
        ));
        fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct ChunkedReader<'a> {
    data: &'a [u8],
    pos: usize,
    pattern: &'a [usize],
    step: usize,
    inject_eintr_at: Option<usize>,
    eintr_done: bool,
    fail_at: Option<usize>,
}

impl<'a> Read for ChunkedReader<'a> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.inject_eintr_at == Some(self.step) && !self.eintr_done {
            self.eintr_done = true;
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "simulated eintr",
            ));
        }
        if self.fail_at == Some(self.step) {
            return Err(io::Error::other("simulated disk read error"));
        }
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let max_take = self.pattern[self.step % self.pattern.len()].max(1);
        self.step += 1;
        let take = (self.data.len() - self.pos).min(out.len()).min(max_take);
        out[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
        self.pos += take;
        Ok(take)
    }
}

#[test]
fn sha256_file_matches_known_vectors_and_padding_boundaries() {
    let empty = TempFile::new("empty", b"");
    assert_eq!(sha256_file_hex(&empty.0).unwrap(), EMPTY_SHA);
    assert_eq!(sha256_large_file_hex(&empty.0).unwrap(), EMPTY_SHA);

    let abc = TempFile::new("abc", b"abc");
    assert_eq!(sha256_file_hex(&abc.0).unwrap(), ABC_SHA);
    assert_eq!(sha256_large_file_hex(&abc.0).unwrap(), ABC_SHA);

    let nist = TempFile::new(
        "nist448",
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
    );
    assert_eq!(sha256_file_hex(&nist.0).unwrap(), NIST_448_SHA);
    assert_eq!(sha256_large_file_hex(&nist.0).unwrap(), NIST_448_SHA);

    // Exercise SHA-256 64-byte block/padding boundaries and page boundaries.
    for &len in &[
        1usize, 55, 56, 63, 64, 65, 127, 128, 4095, 4096, 4097, 65537,
    ] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();
        let f = TempFile::new(&format!("len-{len}"), &data);
        let expected = Sha256::digest(&data);
        assert_eq!(sha256_file(&f.0).unwrap(), expected);
        assert_eq!(sha256_large_file(&f.0).unwrap(), expected);
    }
}

#[test]
fn window_tracker_handles_boundaries_tails_partial_reads_and_large_offsets() {
    // Reject invalid parameters.
    assert!(WindowTracker::new(64 * 1024, 0).is_none());
    assert!(WindowTracker::new(64 * 1024, 3000).is_none());
    assert!(WindowTracker::new(2048, 4096).is_none());

    let page = 4096u64;
    let win = 64 * 1024u64;

    // Below window: zero mid-stream and zero tail advice.
    let mut t = WindowTracker::new(win, page).unwrap();
    assert_eq!(t.on_bytes((win - 1) as usize), None);
    assert_eq!(t.finish_tail(), None);
    assert_eq!(t.advised_end(), 0);

    // Exact window: single advice of exact window, zero tail.
    let mut t = WindowTracker::new(win, page).unwrap();
    assert_eq!(t.on_bytes(win as usize), Some((0, win)));
    assert_eq!(t.finish_tail(), None);

    // Window + 1 byte: only the completed window is advised; partial tail page excluded.
    let mut t = WindowTracker::new(win, page).unwrap();
    assert_eq!(t.on_bytes((win + 1) as usize), Some((0, win)));
    assert_eq!(t.finish_tail(), None);
    assert_eq!(t.advised_end(), win);

    // Three windows + unaligned tail (2 full pages + 777 bytes) fed in irregular reads.
    let total = 3 * win + 2 * page + 777;
    let mut t = WindowTracker::new(win, page).unwrap();
    let mut emitted = Vec::new();
    let mut rem = total;
    let steps = [1usize, 17, 4095, 4096, 4097, 13000, 32768];
    let mut idx = 0;
    while rem > 0 {
        let take = (steps[idx % steps.len()] as u64).min(rem) as usize;
        idx += 1;
        rem -= take as u64;
        if let Some(r) = t.on_bytes(take) {
            emitted.push(r);
        }
    }
    if let Some(r) = t.finish_tail() {
        emitted.push(r);
    }
    assert_eq!(
        emitted,
        vec![(0, win), (win, win), (2 * win, win), (3 * win, 2 * page)]
    );
    assert_eq!(t.consumed_bytes(), total);
    assert_eq!(t.advised_end(), 3 * win + 2 * page);
    // Verify strictly contiguous, non-overlapping, never zero-length, never past consumed.
    let mut cursor = 0u64;
    for (off, len) in emitted {
        assert_eq!(off, cursor);
        assert!(len > 0);
        assert_eq!(off % page, 0);
        assert_eq!(len % page, 0);
        cursor += len;
    }
    assert!(cursor <= total);

    // Large 64-bit offsets near multi-TiB and i64::MAX without allocating memory.
    let mut huge = WindowTracker::new(LARGE_FILE_CACHE_WINDOW_BYTES, 4096).unwrap();
    let four_tib = 4u64 << 40;
    let mut seen_windows = 0u64;
    let step_bytes = 64 * 1024 * 1024usize; // 64 MiB
    // Simulate advancing directly in 64 MiB steps up to 256 GiB? Too slow if 4096 steps?
    // 4096 steps is < 0.1 ms in Rust!
    for _ in 0..4096 {
        if let Some((off, len)) = huge.on_bytes(step_bytes) {
            assert_eq!(off, seen_windows * LARGE_FILE_CACHE_WINDOW_BYTES);
            assert_eq!(len, LARGE_FILE_CACHE_WINDOW_BYTES);
            seen_windows += 1;
        }
    }
    assert_eq!(huge.consumed_bytes(), 256u64 << 30);
    assert_eq!(seen_windows, 4096);
    assert!(four_tib > huge.consumed_bytes());

    // Overflow guard near u64::MAX must safely stop advising without panicking.
    let mut near_max = WindowTracker::from_state_for_test(
        LARGE_FILE_CACHE_WINDOW_BYTES,
        4096,
        u64::MAX - 16,
        (i64::MAX as u64) & !4095,
    );
    assert_eq!(near_max.on_bytes(32), None);
    assert_eq!(near_max.finish_tail(), None);
}

#[test]
fn partial_reads_eintr_hint_failure_and_read_error_preserve_integrity_semantics() {
    let data: Vec<u8> = (0..(3 * 65_536 + 9_001))
        .map(|i| ((i * 73 + 11) & 0xff) as u8)
        .collect();
    let expected = Sha256::digest(&data);

    // 1. Irregular partial reads + EINTR + failing advice still yield exact digest.
    let mut reader = ChunkedReader {
        data: &data,
        pos: 0,
        pattern: &[13, 4095, 4096, 4097, 20_000],
        step: 0,
        inject_eintr_at: Some(3),
        eintr_done: false,
        fail_at: None,
    };
    let mut buf = vec![0u8; 16_384];
    let tracker = WindowTracker::new(65_536, 4096);
    let mut ranges = Vec::new();
    let (digest, stats) = hash_reader_with_tracker(&mut reader, &mut buf, tracker, |off, len| {
        ranges.push((off, len));
        false // simulate unsupported/failed posix_fadvise
    })
    .unwrap();
    assert_eq!(digest, expected);
    assert_eq!(
        ranges,
        vec![
            (0, 65_536),
            (65_536, 65_536),
            (131_072, 65_536),
            (196_608, 8_192)
        ]
    );
    assert_eq!(stats.windows_attempted, 4);
    assert_eq!(stats.windows_failed, 4);
    assert_eq!(stats.bytes_advised, 0);

    // 2. Real I/O error mid-stream must propagate and never be masked by hint outcome.
    let mut failing = ChunkedReader {
        data: &data,
        pos: 0,
        pattern: &[70_000],
        step: 0,
        inject_eintr_at: None,
        eintr_done: false,
        fail_at: Some(2),
    };
    let err = hash_reader_with_tracker(
        &mut failing,
        &mut buf,
        WindowTracker::new(65_536, 4096),
        |_, _| false,
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Other);
}

#[test]
fn corruption_truncation_and_below_threshold_exclusion() {
    let mut data: Vec<u8> = (0..100_000).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
    let f = TempFile::new("mut", &data);
    let orig = sha256_large_file_hex(&f.0).unwrap();

    // Below threshold (64 MiB): zero advice calls even when hook is installed.
    let mut calls = 0usize;
    let (d_hook, stats) =
        sha256_file_with_window_hook(&f.0, LARGE_FILE_CACHE_WINDOW_BYTES, |_, _, _| {
            calls += 1;
            true
        })
        .unwrap();
    assert_eq!(sha256_hex(&d_hook), orig);
    assert_eq!(calls, 0);
    assert_eq!(stats.windows_attempted, 0);

    // Single-bit corruption changes digest.
    data[50_000] ^= 0x01;
    fs::write(&f.0, &data).unwrap();
    assert_ne!(sha256_large_file_hex(&f.0).unwrap(), orig);

    // Truncation changes digest.
    fs::write(&f.0, &data[..data.len() - 1]).unwrap();
    assert_ne!(sha256_large_file_hex(&f.0).unwrap(), orig);

    // Missing file returns NotFound error.
    let missing = f.0.with_extension("does-not-exist");
    assert_eq!(
        sha256_large_file(&missing).unwrap_err().kind(),
        io::ErrorKind::NotFound
    );
}
