#[cfg(target_os = "linux")]
#[path = "cache_linux_tests.rs"]
mod linux_mincore;

use super::{
    Gguf,
    cache::{EvictRange, ReadRanges, select_evictable_pages},
};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) static NEXT_ID: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempDirGuard(pub(super) PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

pub(super) fn align_up_usize(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

pub(super) struct TensorSpec<'a> {
    pub(super) name: &'a str,
    pub(super) shape: &'a [u64],
    pub(super) kind: u32,
    pub(super) data: &'a [u8],
    pub(super) rel_offset: u64,
}

/// Builds a valid GGUF v3 file with explicit metadata u32 entries and tensor layouts.
/// Returns `(file_bytes, data_section_start)`.
pub(super) fn build_gguf(meta_u32: &[(&str, u32)], tensors: &[TensorSpec<'_>]) -> (Vec<u8>, u64) {
    let mut out = b"GGUF".to_vec();
    out.extend(3_u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((meta_u32.len() as u64).to_le_bytes());
    for &(k, v) in meta_u32 {
        push_str(&mut out, k);
        out.extend(4_u32.to_le_bytes()); // GGUF_TYPE_UINT32
        out.extend(v.to_le_bytes());
    }
    for t in tensors {
        push_str(&mut out, t.name);
        out.extend((t.shape.len() as u32).to_le_bytes());
        for &dim in t.shape {
            out.extend(dim.to_le_bytes());
        }
        out.extend(t.kind.to_le_bytes());
        out.extend(t.rel_offset.to_le_bytes());
    }
    let data_start = align_up_usize(out.len(), 32);
    out.resize(data_start, 0);
    let mut max_end = 0usize;
    for t in tensors {
        let end = (t.rel_offset as usize) + t.data.len();
        max_end = max_end.max(end);
    }
    out.resize(data_start + max_end, 0);
    for t in tensors {
        let start = data_start + (t.rel_offset as usize);
        out[start..start + t.data.len()].copy_from_slice(t.data);
    }
    (out, data_start as u64)
}

pub(super) fn write_synced(path: &Path, bytes: &[u8]) {
    let mut f = File::create(path).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
}

pub(super) fn make_f32_bytes(count: usize, base: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for i in 0..count {
        let v = base + ((i % 251) as f32) * 0.001;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn select_evictable_pages_handles_alignment_gaps_coalescing_shards_empty_and_overflow() {
    let ps = 4096_u64;
    let lens = [65_536_u64, 65_536_u64];

    assert!(select_evictable_pages(&[], ps, &lens).is_empty());
    assert!(select_evictable_pages(&[(0, 0, 8192)], 0, &lens).is_empty());
    assert!(select_evictable_pages(&[(0, 0, 8192)], 3000, &lens).is_empty());

    assert_eq!(
        select_evictable_pages(&[(0, 4096, 12288)], ps, &lens),
        vec![EvictRange {
            shard: 0,
            offset: 4096,
            len: 8192
        }]
    );

    assert_eq!(
        select_evictable_pages(&[(0, 4096 + 32, 16384 - 64)], ps, &lens),
        vec![EvictRange {
            shard: 0,
            offset: 8192,
            len: 4096
        }]
    );

    assert!(select_evictable_pages(&[(0, 100, 4000)], ps, &lens).is_empty());
    assert!(select_evictable_pages(&[(0, 3000, 5000)], ps, &lens).is_empty());

    assert_eq!(
        select_evictable_pages(&[(0, 4096, 9000), (0, 9000, 16384)], ps, &lens),
        vec![EvictRange {
            shard: 0,
            offset: 4096,
            len: 12288
        }]
    );

    assert_eq!(
        select_evictable_pages(&[(0, 8192, 20480), (0, 4096, 12288)], ps, &lens),
        vec![EvictRange {
            shard: 0,
            offset: 4096,
            len: 16384
        }]
    );

    // Never cross any gap (even 32 B); exclude the shared gap boundary page.
    assert_eq!(
        select_evictable_pages(&[(0, 4096, 9000), (0, 9032, 20480)], ps, &lens),
        vec![
            EvictRange {
                shard: 0,
                offset: 4096,
                len: 4096
            },
            EvictRange {
                shard: 0,
                offset: 12288,
                len: 8192
            },
        ]
    );

    assert_eq!(
        select_evictable_pages(&[(1, 4096, 12288), (0, 4096, 12288)], ps, &lens),
        vec![
            EvictRange {
                shard: 0,
                offset: 4096,
                len: 8192
            },
            EvictRange {
                shard: 1,
                offset: 4096,
                len: 8192
            },
        ]
    );

    let mut rr = ReadRanges::default();
    rr.record(0, u64::MAX - 16, 64);
    rr.record(0, 4096, 0);
    assert!(rr.as_slice().is_empty());
    assert!(
        select_evictable_pages(
            &[
                (0, 12288, 4096),
                (0, 4096, 70_000),
                (5, 4096, 12288),
                (0, u64::MAX - 32, u64::MAX),
            ],
            ps,
            &lens
        )
        .is_empty()
    );
}

#[test]
fn gguf_read_ranges_record_only_completed_dense_reads_and_preserve_errors() {
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "inference-r5e2-rec-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir_all(&dir.0).unwrap();
    let path = dir.0.join("sample.gguf");

    let dense_ok = make_f32_bytes(4096, 1.0);
    let mut nan_vec = make_f32_bytes(4096, 2.0);
    nan_vec[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let lazy_mat = make_f32_bytes(4096, 3.0);
    let untouched = make_f32_bytes(4096, 4.0);

    let (bytes, data_start) = build_gguf(
        &[],
        &[
            TensorSpec {
                name: "dense_ok",
                shape: &[64, 64],
                kind: 0,
                data: &dense_ok,
                rel_offset: 0,
            },
            TensorSpec {
                name: "nan_vec",
                shape: &[4096],
                kind: 0,
                data: &nan_vec,
                rel_offset: 16384,
            },
            TensorSpec {
                name: "lazy_mat",
                shape: &[64, 64],
                kind: 0,
                data: &lazy_mat,
                rel_offset: 32768,
            },
            TensorSpec {
                name: "untouched",
                shape: &[64, 64],
                kind: 0,
                data: &untouched,
                rel_offset: 49152,
            },
        ],
    );
    write_synced(&path, &bytes);

    let mut gguf = Gguf::open_mapped(&path).unwrap();
    let t_dense = gguf.take_matrix("dense_ok", 64, 64).unwrap();
    gguf.with_matrix_slice(&t_dense, |s| {
        assert_eq!(s, dense_ok.as_slice());
        Ok(())
    })
    .unwrap();

    assert!(gguf.floats("nan_vec", &[4096]).is_err());

    let lazy = gguf.take_lazy_matrix("lazy_mat", 64, 64).unwrap();
    assert_eq!(lazy.rows(), 64);

    assert_eq!(
        gguf.read_ranges.as_slice(),
        &[(0, data_start, data_start + 16384)]
    );

    let err = gguf.finish_release_read_cache().unwrap_err();
    assert!(
        err.to_string().contains("untouched"),
        "unexpected err: {err}"
    );
}
