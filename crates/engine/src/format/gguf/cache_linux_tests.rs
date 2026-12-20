#[path = "cache_linux_extra_tests.rs"]
mod extra;

use super::{
    NEXT_ID, TempDirGuard, TensorSpec, align_up_usize, build_gguf, make_f32_bytes, write_synced,
};
use crate::format::{
    gguf::{Gguf, cache::os_page_size},
    mmap::MappedFile,
};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    os::fd::AsRawFd,
    path::PathBuf,
    sync::atomic::Ordering,
};

pub(super) fn count_fd_entries() -> usize {
    fs::read_dir("/proc/self/fd").unwrap().count()
}

pub(super) fn count_resident_pages(file: &File, offset: u64, len: usize) -> (usize, usize) {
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
    let ps = os_page_size().unwrap() as usize;
    assert_eq!(offset as usize % ps, 0);
    assert_eq!(len % ps, 0);
    let pages = len / ps;
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ,
            MAP_SHARED,
            file.as_raw_fd(),
            offset as i64,
        )
    };
    assert_ne!(ptr, MAP_FAILED, "mmap for mincore failed");
    let mut vec = vec![0_u8; pages];
    let rc = unsafe { mincore(ptr, len, vec.as_mut_ptr()) };
    assert_eq!(rc, 0, "mincore failed");
    unsafe {
        let _ = munmap(ptr, len);
    }
    let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
    (resident, pages)
}

pub(super) fn fadvise_all(file: &File) {
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
}

pub(super) fn pick_ext4_dir() -> PathBuf {
    let mut candidates = Vec::new();
    for key in ["TMPDIR", "CARGO_TARGET_DIR", "XDG_CACHE_HOME"] {
        if let Some(d) = std::env::var_os(key) {
            candidates.push(PathBuf::from(d));
        }
    }
    if let Some(h) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(h).join(".cache"));
    }
    candidates.push(std::env::temp_dir());
    for dir in candidates {
        if fs::create_dir_all(&dir).is_err() {
            continue;
        }
        let probe = dir.join(format!("inference-r5e2-probe-{}.bin", std::process::id()));
        if File::create(&probe)
            .and_then(|mut f| {
                f.write_all(&[0x5a_u8; 4096])?;
                f.sync_all()
            })
            .is_err()
        {
            let _ = fs::remove_file(&probe);
            continue;
        }
        let ok = File::open(&probe)
            .map(|rf| {
                fadvise_all(&rf);
                count_resident_pages(&rf, 0, 4096).0 == 0
            })
            .unwrap_or(false);
        let _ = fs::remove_file(&probe);
        if ok {
            return dir;
        }
    }
    panic!("no disk-backed filesystem supporting POSIX_FADV_DONTNEED found");
}

pub(super) fn warm_range(file: &mut File, offset: u64, len: usize) -> u64 {
    file.seek(SeekFrom::Start(offset)).unwrap();
    let mut buf = vec![0_u8; 65_536];
    let mut rem = len;
    let mut acc = 0_u64;
    while rem > 0 {
        let chunk = rem.min(buf.len());
        file.read_exact(&mut buf[..chunk]).unwrap();
        acc = acc.wrapping_add(buf[0] as u64);
        rem -= chunk;
    }
    acc
}

pub(super) fn interior_range(start: u64, len: usize, ps: u64) -> (u64, usize) {
    let s = (start + ps - 1) & !(ps - 1);
    let e = (start + len as u64) & !(ps - 1);
    (s, (e - s) as usize)
}

#[test]
#[ignore = "requires Linux disk-backed ext4 filesystem"]
fn selective_release_drops_dense_interior_preserves_protected_boundaries_lazy_and_concurrent() {
    let root = TempDirGuard(pick_ext4_dir().join(format!(
        "inference-r5e2-single-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir_all(&root.0).unwrap();
    let ps = os_page_size().unwrap();
    assert_eq!(ps, 4096);

    // dense_a ends mid-page; lazy_b starts 32 B later on the same shared boundary page.
    let dense_a = make_f32_bytes(524_288 - 512, 1.0);
    let lazy_b = make_f32_bytes(524_288, 2.0);
    let dense_c = make_f32_bytes(524_288, 3.0);
    let untouched_d = make_f32_bytes(524_288, 4.0);

    let off_a = 0_u64;
    let off_b = (dense_a.len() + 32) as u64;
    let off_c = align_up_usize((off_b as usize) + lazy_b.len() + 4096, 4096) as u64;
    let off_d = align_up_usize((off_c as usize) + dense_c.len() + 4096, 4096) as u64;

    let (file_bytes, ds) = build_gguf(
        &[],
        &[
            TensorSpec {
                name: "dense_a",
                shape: &[512, 1023],
                kind: 0,
                data: &dense_a,
                rel_offset: off_a,
            },
            TensorSpec {
                name: "lazy_b",
                shape: &[512, 1024],
                kind: 0,
                data: &lazy_b,
                rel_offset: off_b,
            },
            TensorSpec {
                name: "dense_c",
                shape: &[512, 1024],
                kind: 0,
                data: &dense_c,
                rel_offset: off_c,
            },
            TensorSpec {
                name: "untouched_d",
                shape: &[512, 1024],
                kind: 0,
                data: &untouched_d,
                rel_offset: off_d,
            },
        ],
    );

    let p_base = root.0.join("baseline.gguf");
    let p_cand = root.0.join("candidate.gguf");
    let p_conc = root.0.join("concurrent.gguf");
    let p_fail = root.0.join("failed.gguf");
    for p in [&p_base, &p_cand, &p_conc, &p_fail] {
        write_synced(p, &file_bytes);
    }

    let (a_s, a_l) = interior_range(ds + off_a, dense_a.len(), ps);
    let shared_page = a_s + a_l as u64;
    let (b_s, b_l) = interior_range(ds + off_b, lazy_b.len(), ps);
    let (c_s, c_l) = interior_range(ds + off_c, dense_c.len(), ps);
    let (d_s, d_l) = interior_range(ds + off_d, untouched_d.len(), ps);
    let fd_before = count_fd_entries();

    // Clear write()-created large folios (Linux 6.x creates up to 2 MiB write folios
    // that cannot be partially evicted by sub-2 MiB fadvise ranges), then warm from
    // disk via read() to simulate an existing warm checkpoint file on ext4.
    for p in [&p_base, &p_cand, &p_conc, &p_fail] {
        let mut rf = File::open(p).unwrap();
        fadvise_all(&rf);
        warm_range(&mut rf, 0, file_bytes.len());
        assert_eq!(count_resident_pages(&rf, a_s, a_l).0, a_l / ps as usize);
        assert_eq!(count_resident_pages(&rf, b_s, b_l).0, b_l / ps as usize);
        assert_eq!(count_resident_pages(&rf, c_s, c_l).0, c_l / ps as usize);
        assert_eq!(count_resident_pages(&rf, d_s, d_l).0, d_l / ps as usize);
    }

    // 1. Baseline (CPU / gguf.finish()): retains dense pages.
    {
        let mut g = Gguf::open_mapped(&p_base).unwrap();
        let ta = g.take_matrix("dense_a", 512, 1023).unwrap();
        g.with_matrix_slice(&ta, |s| {
            assert_eq!(s, dense_a.as_slice());
            Ok(())
        })
        .unwrap();
        let _lb = g.take_lazy_matrix("lazy_b", 512, 1024).unwrap();
        let tc = g.take_matrix("dense_c", 512, 1024).unwrap();
        g.with_matrix_slice(&tc, |s| {
            assert_eq!(s, dense_c.as_slice());
            Ok(())
        })
        .unwrap();
        g.discard_prefix("untouched_");
        g.finish().unwrap();
    }
    let rf_base = File::open(&p_base).unwrap();
    let (base_a, tot_a) = count_resident_pages(&rf_base, a_s, a_l);
    let (base_c, tot_c) = count_resident_pages(&rf_base, c_s, c_l);
    assert!(base_a * 100 >= tot_a * 95);
    assert!(base_c * 100 >= tot_c * 95);
    drop(rf_base);

    // 2. Candidate (GPU / finish_release_read_cache_stats()): drops dense_a & dense_c
    // interior pages, preserves shared boundary page, lazy_b, and untouched_d.
    let (stats, lazy_b_handle) = {
        let mut g = Gguf::open_mapped(&p_cand).unwrap();
        let ta = g.take_matrix("dense_a", 512, 1023).unwrap();
        g.with_matrix_slice(&ta, |s| {
            assert_eq!(s, dense_a.as_slice());
            Ok(())
        })
        .unwrap();
        let lb = g.take_lazy_matrix("lazy_b", 512, 1024).unwrap();
        let tc = g.take_matrix("dense_c", 512, 1024).unwrap();
        g.with_matrix_slice(&tc, |s| {
            assert_eq!(s, dense_c.as_slice());
            Ok(())
        })
        .unwrap();
        g.discard_prefix("untouched_");
        (g.finish_release_read_cache_stats().unwrap(), lb)
    };
    assert_eq!(stats.ranges_attempted, 2);
    assert_eq!(stats.ranges_failed, 0);
    assert_eq!(stats.bytes_advised, (a_l + c_l) as u64);

    let rf_cand = File::open(&p_cand).unwrap();
    let (cand_a, _) = count_resident_pages(&rf_cand, a_s, a_l);
    let (cand_shared, _) = count_resident_pages(&rf_cand, shared_page, ps as usize);
    let (cand_b, tot_b) = count_resident_pages(&rf_cand, b_s, b_l);
    let (cand_c, _) = count_resident_pages(&rf_cand, c_s, c_l);
    let (cand_d, tot_d) = count_resident_pages(&rf_cand, d_s, d_l);
    eprintln!(
        "R5E2_SINGLE: base_a={base_a}/{tot_a} base_c={base_c}/{tot_c} | cand_a={cand_a}/{tot_a} cand_shared={cand_shared}/1 cand_b={cand_b}/{tot_b} cand_c={cand_c}/{tot_c} cand_d={cand_d}/{tot_d} advised={}B",
        stats.bytes_advised
    );
    // Linux 6.x ext4 allocates large readahead folios (up to 256 KiB = 64 pages);
    // excluding a partial boundary page prevents evicting the single straddling folio
    // at an unaligned edge, while all strictly interior folios drop to 0 pages.
    let folio_margin = 64 * ps;
    let (core_a, core_a_tot) = count_resident_pages(
        &rf_cand,
        a_s + folio_margin,
        (a_l as u64 - 2 * folio_margin) as usize,
    );
    let (core_c, core_c_tot) = count_resident_pages(
        &rf_cand,
        c_s + folio_margin,
        (c_l as u64 - 2 * folio_margin) as usize,
    );
    eprintln!("R5E2_SINGLE_CORE: core_a={core_a}/{core_a_tot} core_c={core_c}/{core_c_tot}");
    assert_eq!(core_a, 0, "dense_a interior folios must drop to 0");
    assert_eq!(core_c, 0, "dense_c interior folios must drop to 0");
    assert!(
        cand_a <= 64,
        "dense_a should retain at most one boundary folio: {cand_a}/{tot_a}"
    );
    assert!(
        cand_c <= 64,
        "dense_c should retain at most one boundary folio: {cand_c}/{tot_c}"
    );
    assert_eq!(cand_shared, 1);
    assert!(cand_b * 100 >= tot_b * 95);
    assert!(cand_d * 100 >= tot_d * 95);

    let mut scratch = vec![0_u8; 512 * 4];
    let mut row_out = vec![0.0_f32; 512];
    lazy_b_handle
        .read_row_f32(0, &mut scratch, &mut row_out)
        .unwrap();
    for (i, &v) in row_out.iter().enumerate() {
        let exp = f32::from_le_bytes(lazy_b[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(v.to_bits(), exp.to_bits());
    }
    drop(lazy_b_handle);
    drop(rf_cand);

    // 3. Independent concurrent MappedFile remains valid and readable.
    let peer = MappedFile::open(&p_conc).unwrap();
    let peer_before = peer
        .slice(ds + off_a, dense_a.len() as u64)
        .unwrap()
        .to_vec();
    {
        let mut g = Gguf::open_mapped(&p_conc).unwrap();
        let ta = g.take_matrix("dense_a", 512, 1023).unwrap();
        g.with_matrix_slice(&ta, |_| Ok(())).unwrap();
        let _lb = g.take_lazy_matrix("lazy_b", 512, 1024).unwrap();
        let tc = g.take_matrix("dense_c", 512, 1024).unwrap();
        g.with_matrix_slice(&tc, |_| Ok(())).unwrap();
        g.discard_prefix("untouched_");
        g.finish_release_read_cache().unwrap();
    }
    assert_eq!(
        peer.slice(ds + off_a, dense_a.len() as u64).unwrap(),
        peer_before.as_slice()
    );
    drop(peer);

    // 4. Metadata-only and failed loads do NOT evict pages.
    {
        let g_meta = Gguf::open_mapped(&p_fail).unwrap();
        assert!(g_meta.has_tensor("dense_a"));
    }
    {
        let mut g = Gguf::open_mapped(&p_fail).unwrap();
        let ta = g.take_matrix("dense_a", 512, 1023).unwrap();
        g.with_matrix_slice(&ta, |_| Ok(())).unwrap();
        assert!(g.finish_release_read_cache().is_err());
    }
    let rf_fail = File::open(&p_fail).unwrap();
    let (fail_a, _) = count_resident_pages(&rf_fail, a_s, a_l);
    assert!(fail_a * 100 >= tot_a * 95);
    drop(rf_fail);

    assert_eq!(
        count_fd_entries(),
        fd_before,
        "file descriptor count leaked"
    );
}
