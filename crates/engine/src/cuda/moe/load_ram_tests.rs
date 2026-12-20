//! Deterministic unit and Linux `mincore` page-cache eviction tests for
//! MoE layer loading (`load_ram.rs`).

use super::should_drop_layer_page_cache;

#[test]
fn should_drop_layer_page_cache_covers_full_gpu_mirror_and_small_disjoint() {
    // Full GPU resident (C=1 core layers): drop page cache.
    assert!(should_drop_layer_page_cache(128, 0, 128));
    // Full-layer Host RAM mirror (outer layers and small mirrors < 8 experts): drop.
    assert!(should_drop_layer_page_cache(11, 128, 128));
    assert!(should_drop_layer_page_cache(0, 128, 128));
    assert!(should_drop_layer_page_cache(2, 4, 4));
    // Disjoint GPU+RAM with ram_slots >= 8 (Q8_0 outer layers): drop.
    assert!(should_drop_layer_page_cache(8, 120, 128));
    // Disjoint GPU+RAM with 1 <= ram_slots < 8 (C=2 core layers L11..L17): MUST drop.
    assert!(should_drop_layer_page_cache(124, 4, 128));
    assert!(should_drop_layer_page_cache(123, 5, 128));
    assert!(should_drop_layer_page_cache(127, 1, 128));
    // Disk-backed GPU LRU (cold experts remain on disk): preserve warm page cache.
    assert!(!should_drop_layer_page_cache(8, 0, 128));
    assert!(!should_drop_layer_page_cache(12, 0, 16));
    assert!(!should_drop_layer_page_cache(8, 4, 16));
    // Boundary & saturating arithmetic safety.
    assert!(should_drop_layer_page_cache(usize::MAX, 1, 128));
    assert!(should_drop_layer_page_cache(0, 0, 0));
}

#[cfg(target_os = "linux")]
mod linux_page_cache {
    use std::{
        fs::File,
        io::Write,
        os::fd::AsRawFd,
        path::{Path, PathBuf},
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
    };

    use crate::{
        CudaCompute,
        cuda::{
            Cuda,
            moe::cache::{DisjointExpertCache, LayerDiskBacking, LayerExpertSpec},
        },
        format::{gguf::LazyTensor, weights::WeightType},
        ops::Ops,
    };

    struct TempFileGuard(PathBuf);

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn pick_evictable_dir() -> PathBuf {
        let mut candidates = Vec::new();
        if let Some(d) = std::env::var_os("CARGO_TARGET_DIR") {
            candidates.push(PathBuf::from(d));
        }
        if let Some(d) = std::env::var_os("XDG_CACHE_HOME") {
            candidates.push(PathBuf::from(d));
        }
        if let Some(h) = std::env::var_os("HOME") {
            candidates.push(PathBuf::from(h).join(".cache"));
        }
        candidates.push(std::env::temp_dir());

        for dir in candidates {
            if std::fs::create_dir_all(&dir).is_err() {
                continue;
            }
            let probe =
                TempFileGuard(dir.join(format!("inference-r5e-probe-{}.bin", std::process::id())));
            let Ok(mut f) = File::create(&probe.0) else {
                continue;
            };
            if f.write_all(&[0x5a_u8; 4096]).is_err() || f.sync_all().is_err() {
                continue;
            }
            drop(f);
            let Ok(rf) = File::open(&probe.0) else {
                continue;
            };
            fadvise_dontneed(&rf);
            if count_resident_pages(&rf, 0, 4096).0 == 0 {
                return dir;
            }
        }
        panic!("no filesystem directory supporting POSIX_FADV_DONTNEED eviction found");
    }

    fn temp_disk_file(dir: &Path, tag: &str) -> TempFileGuard {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        TempFileGuard(dir.join(format!(
            "inference-r5e-{}-{}-{tag}.bin",
            std::process::id(),
            id
        )))
    }

    fn fadvise_dontneed(file: &File) {
        const POSIX_FADV_DONTNEED: i32 = 4;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        // SAFETY: valid open read-only descriptor; hint-only syscall.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    fn count_resident_pages(file: &File, offset: u64, len: usize) -> (usize, usize) {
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
        let page = 4096usize;
        let aligned_off = (offset as usize) & !(page - 1);
        let delta = (offset as usize) - aligned_off;
        let map_len = (delta + len).div_ceil(page) * page;
        let npages = map_len / page;
        // SAFETY: valid read-only file descriptor and page-aligned offset/length.
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                map_len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                aligned_off as i64,
            )
        };
        assert_ne!(ptr, MAP_FAILED, "mmap for mincore probe failed");
        let mut vec = vec![0u8; npages];
        // SAFETY: `ptr` is mapped for `map_len` bytes and `vec` holds `npages` entries.
        let rc = unsafe { mincore(ptr, map_len, vec.as_mut_ptr()) };
        unsafe {
            let _ = munmap(ptr, map_len);
        }
        assert_eq!(rc, 0, "mincore failed");
        let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
        (resident, npages)
    }

    fn write_fixture(path: &Path, ne: usize, mat_bytes: usize, corrupt_last: bool) -> Arc<File> {
        let mut f = File::create(path).unwrap();
        for idx in 0..(3 * ne) {
            let mut block = vec![0u8; mat_bytes];
            // Distinct finite F32 patterns per matrix to verify exact copy integrity.
            let val = ((idx % 19) as f32 + 0.25).to_le_bytes();
            for chunk in block.chunks_exact_mut(4) {
                chunk.copy_from_slice(&val);
            }
            if corrupt_last && idx == 3 * ne - 1 {
                block[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
            }
            f.write_all(&block).unwrap();
        }
        f.sync_all().unwrap();
        drop(f);
        let file = Arc::new(File::open(path).unwrap());
        fadvise_dontneed(&file);
        file
    }

    fn build_and_measure(
        cuda: &Cuda,
        file: &Arc<File>,
        ne: usize,
        d: usize,
        ff: usize,
        gpu_slots: usize,
        ram_slots: usize,
    ) -> crate::Result<(DisjointExpertCache, usize, usize)> {
        let tensor_bytes = ne * d * ff * 4;
        let make_lazy = |off: u64| {
            LazyTensor::from_test_experts(Arc::clone(file), off, WeightType::F32, d, ff, ne)
                .unwrap()
        };
        let backing = LayerDiskBacking {
            gate: make_lazy(0),
            up: make_lazy(tensor_bytes as u64),
            down: make_lazy((2 * tensor_bytes) as u64),
        };
        let readers = (
            backing.gate.clone(),
            backing.up.clone(),
            backing.down.clone(),
        );
        let spec =
            LayerExpertSpec::new(ne, d, ff, WeightType::F32, WeightType::F32, WeightType::F32)
                .unwrap();
        let cache = DisjointExpertCache::build(
            cuda,
            &[spec],
            &[gpu_slots],
            &[ram_slots],
            vec![Some(backing)],
            |_l, e, g, u, dn| {
                readers.0.read_expert_bytes(e, g)?;
                readers.1.read_expert_bytes(e, u)?;
                readers.2.read_expert_bytes(e, dn)
            },
        )?;
        let (res, total) = count_resident_pages(file, 0, 3 * tensor_bytes);
        Ok((cache, res, total))
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn disjoint_small_ram_slots_drops_page_cache_and_preserves_disk_backed_and_errors() {
        let d = 256usize;
        let ff = 256usize;
        let mat_bytes = d * ff * 4; // 256 KiB (64 pages)
        let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
        let _guard = cuda.enter().unwrap();

        // 1. Disjoint small ram_slots (gpu=12, ram=4 < 8, ne=16 -> 12 MiB): must drop page cache.
        let dir = pick_evictable_dir();
        let g1 = temp_disk_file(&dir, "disjoint4");
        let f1 = write_fixture(&g1.0, 16, mat_bytes, false);
        assert_eq!(count_resident_pages(&f1, 0, 3 * 16 * mat_bytes).0, 0);
        let (c1, res1, tot1) = build_and_measure(&cuda, &f1, 16, d, ff, 12, 4).unwrap();
        assert_eq!(tot1, 3072);
        assert!(
            res1 <= 6,
            "expected disjoint ram_slots=4 page cache dropped, found {res1}/{tot1} pages"
        );
        // Verify exact copied expert payload integrity in RAM slot 0 (expert 12).
        let slot_bytes = c1.layers[0].spec.slot_bytes();
        let ram_e12 = &c1.layers[0].ram_pool.as_slice()[..slot_bytes];
        let expected_gate_e12 = 12.25_f32.to_le_bytes();
        assert_eq!(&ram_e12[..4], &expected_gate_e12);
        drop(c1);

        // 2. Full GPU resident (gpu=16, ram=0, ne=16): must drop page cache.
        fadvise_dontneed(&f1);
        let (c2, res2, tot2) = build_and_measure(&cuda, &f1, 16, d, ff, 16, 0).unwrap();
        assert!(
            res2 <= 6,
            "expected full-GPU page cache dropped, found {res2}/{tot2} pages"
        );
        drop(c2);

        // 3. Small mirror (< 8 experts: gpu=2, ram=4, ne=4 -> 3 MiB): must drop page cache.
        let g3 = temp_disk_file(&dir, "mirror4");
        let f3 = write_fixture(&g3.0, 4, mat_bytes, false);
        assert_eq!(count_resident_pages(&f3, 0, 3 * 4 * mat_bytes).0, 0);
        let (c3, res3, tot3) = build_and_measure(&cuda, &f3, 4, d, ff, 2, 4).unwrap();
        assert!(
            res3 <= 6,
            "expected small mirror page cache dropped, found {res3}/{tot3} pages"
        );
        drop(c3);

        // 4. Disk-backed GPU LRU (gpu=4, ram=0, ne=16): must NOT drop page cache prematurely.
        fadvise_dontneed(&f1);
        let (c4, res4, tot4) = build_and_measure(&cuda, &f1, 16, d, ff, 4, 0).unwrap();
        assert!(
            res4 >= 768,
            "expected disk-backed layer to keep warm page cache, found only {res4}/{tot4} pages"
        );
        drop(c4);

        // 5. Corrupt NaN weight in expert must fail explicitly without panicking or leaking.
        let g5 = temp_disk_file(&dir, "corrupt");
        let f5 = write_fixture(&g5.0, 16, mat_bytes, true);
        assert!(build_and_measure(&cuda, &f5, 16, d, ff, 12, 4).is_err());
    }
}
