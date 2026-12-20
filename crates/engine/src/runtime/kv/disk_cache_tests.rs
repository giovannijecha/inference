use super::{
    disk_cache::{DiskCacheConfig, DiskPrefixCache},
    disk_cache_format::{CheckpointRecord, DiskPrefixKey, KvSliceSpec},
    sha256::Sha256,
};
use std::{
    fs::{self, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(1);

fn temp_cache_dir(label: &str) -> PathBuf {
    let n = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "inference_disk_cache_{label}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_key(tag: u8) -> DiskPrefixKey {
    DiskPrefixKey {
        model_fingerprint: [tag; 32],
        arch_id: 4,
        kv_precision: 3,
        compute_profile: 1,
    }
}

#[test]
fn sha256_matches_nist_vectors() {
    let hex = |d: [u8; 32]| -> String { d.iter().map(|b| format!("{b:02x}")).collect() };
    assert_eq!(
        hex(Sha256::digest(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(Sha256::digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(Sha256::digest(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn disk_cache_roundtrip_restart_and_partial_suffix_invalidation() {
    let dir = temp_cache_dir("roundtrip");
    let key = sample_key(0x5a);
    let tokens: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    let cp32 = CheckpointRecord {
        token_pos: 32,
        payload: b"recurrent-state-at-32".to_vec(),
    };
    let cp64 = CheckpointRecord {
        token_pos: 64,
        payload: b"recurrent-state-at-64".to_vec(),
    };
    let slices = [
        KvSliceSpec {
            tag: 1,
            layer: 0,
            unit_bytes: 64,
            units_total: 64,
        },
        KvSliceSpec {
            tag: 2,
            layer: 1,
            unit_bytes: 128,
            units_total: 64,
        },
    ];
    let data0: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
    let data1: Vec<u8> = (0..8192).map(|i| ((i * 13 + 9) & 0xff) as u8).collect();

    {
        let cache = DiskPrefixCache::open(DiskCacheConfig {
            dir: dir.clone(),
            max_bytes: 64 * 1024 * 1024,
        })
        .unwrap()
        .unwrap();
        let saved = cache
            .save(key, &tokens, &[cp32.clone(), cp64.clone()], &slices, |w| {
                w.write_bytes(&data0)?;
                w.write_bytes(&data1)?;
                Ok(())
            })
            .unwrap();
        assert!(saved);
        cache.wait_idle();
        assert_eq!(cache.stats().entries, 1);
    }

    // Reopen across simulated process restart.
    let cache = DiskPrefixCache::open(DiskCacheConfig {
        dir: dir.clone(),
        max_bytes: 64 * 1024 * 1024,
    })
    .unwrap()
    .unwrap();
    assert_eq!(cache.stats().entries, 1);

    // 1. Exact continuation (prompt extends tokens[0..64] with new tail).
    let mut cont = tokens.clone();
    cont.extend_from_slice(&[9991, 9992, 9993]);
    let m = cache.probe(&key, &cont, 1024).expect("full prefix match");
    assert_eq!(m.matched_tokens, 64);
    let mut got_cp = Vec::new();
    let mut got_slices: Vec<Vec<u8>> = Vec::new();
    let restored = cache
        .restore(
            &m,
            |cp| {
                got_cp = cp.to_vec();
                Ok(())
            },
            |slice, prefix_bytes, reader| {
                let mut buf = Vec::with_capacity(prefix_bytes as usize);
                let ok = reader.read_slice_verified(slice, prefix_bytes, |chunk| {
                    buf.extend_from_slice(chunk);
                    Ok(())
                })?;
                got_slices.push(buf);
                Ok(ok)
            },
        )
        .unwrap();
    assert!(restored);
    assert_eq!(got_cp, cp64.payload);
    assert_eq!(got_slices[0], data0);
    assert_eq!(got_slices[1], data1);

    // 2. Partial suffix invalidation: token 45 changed -> must restore checkpoint at 32!
    let mut edited = tokens.clone();
    edited[45] = 777_777;
    let m_partial = cache
        .probe(&key, &edited, 1024)
        .expect("partial prefix match");
    assert_eq!(m_partial.matched_tokens, 32);
    let mut got_cp_p = Vec::new();
    let mut got_p: Vec<Vec<u8>> = Vec::new();
    let restored_p = cache
        .restore(
            &m_partial,
            |cp| {
                got_cp_p = cp.to_vec();
                Ok(())
            },
            |slice, prefix_bytes, reader| {
                let mut buf = Vec::with_capacity(prefix_bytes as usize);
                let ok = reader.read_slice_verified(slice, prefix_bytes, |chunk| {
                    buf.extend_from_slice(chunk);
                    Ok(())
                })?;
                got_p.push(buf);
                Ok(ok)
            },
        )
        .unwrap();
    assert!(restored_p);
    assert_eq!(got_cp_p, cp32.payload);
    assert_eq!(got_p[0], &data0[..2048]);
    assert_eq!(got_p[1], &data1[..4096]);

    // 3. Wrong model fingerprint, KV precision, or compute profile -> miss.
    let mut other = key;
    other.model_fingerprint[0] ^= 1;
    assert!(cache.probe(&other, &cont, 1024).is_none());
    let mut other_kv = key;
    other_kv.kv_precision += 1;
    assert!(cache.probe(&other_kv, &cont, 1024).is_none());
    let mut other_prof = key;
    other_prof.compute_profile += 1;
    assert!(cache.probe(&other_prof, &cont, 1024).is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn disk_cache_rejects_untrusted_corruption_and_enforces_lru_budget() {
    let dir = temp_cache_dir("untrusted");
    let key = sample_key(0x11);
    let tokens: Vec<u32> = (0..32).map(|i| 500 + i).collect();
    let cp = CheckpointRecord {
        token_pos: 32,
        payload: b"state-32".to_vec(),
    };
    let slice = KvSliceSpec {
        tag: 0,
        layer: 0,
        unit_bytes: 1024,
        units_total: 32,
    };
    let payload = vec![0xab_u8; 32 * 1024];

    // Write garbage & orphan .tmp files before open -> cleaned up explicitly.
    fs::write(dir.join("orphan.tmp"), b"partial").unwrap();
    fs::write(dir.join("bad_magic.infcache"), b"NOTCACHE12345678").unwrap();
    fs::write(dir.join("truncated.infcache"), b"INFCACHE\x01\x00\x00\x00").unwrap();

    let cache = DiskPrefixCache::open(DiskCacheConfig {
        dir: dir.clone(),
        max_bytes: 16 * 1024 * 1024,
    })
    .unwrap()
    .unwrap();
    assert_eq!(cache.stats().entries, 0);
    assert!(!dir.join("orphan.tmp").exists());
    assert!(!dir.join("bad_magic.infcache").exists());
    assert!(!dir.join("truncated.infcache").exists());

    assert!(
        cache
            .save(key, &tokens, std::slice::from_ref(&cp), &[slice], |w| {
                w.write_bytes(&payload)?;
                Ok(())
            })
            .unwrap()
    );
    cache.wait_idle();
    let mut query = tokens.clone();
    query.push(9999);
    let matched = cache.probe(&key, &query, 1024).expect("match");

    // Flip 1 bit inside the bulk KV extent on disk -> restore must detect & quarantine!
    let file_len = fs::metadata(&matched.path).unwrap().len();
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&matched.path)
            .unwrap();
        f.seek(SeekFrom::Start(file_len - 17)).unwrap();
        f.write_all(&[0xaa]).unwrap();
    }
    let ok = cache
        .restore(
            &matched,
            |_| Ok(()),
            |s, n, r| r.read_slice_verified(s, n, |_| Ok(())),
        )
        .unwrap();
    assert!(!ok, "1-bit bulk KV corruption must fail explicitly");
    assert!(!matched.path.exists(), "corrupt entry must be evicted");
    assert_eq!(cache.stats().entries, 0);

    // Budget LRU eviction: budget allows 1 entry (each entry ~4 MiB aligned), saving 2nd evicts 1st.
    let cache_lru = DiskPrefixCache::open(DiskCacheConfig {
        dir: dir.clone(),
        max_bytes: 6 * 1024 * 1024,
    })
    .unwrap()
    .unwrap();
    let t1: Vec<u32> = (0..32).map(|i| 10 + i).collect();
    let t2: Vec<u32> = (0..32).map(|i| 200 + i).collect();
    assert!(
        cache_lru
            .save(key, &t1, std::slice::from_ref(&cp), &[slice], |w| {
                w.write_bytes(&payload)?;
                Ok(())
            })
            .unwrap()
    );
    cache_lru.wait_idle();
    assert!(
        cache_lru
            .save(key, &t2, std::slice::from_ref(&cp), &[slice], |w| {
                w.write_bytes(&payload)?;
                Ok(())
            })
            .unwrap()
    );
    cache_lru.wait_idle();
    assert_eq!(cache_lru.stats().entries, 1);
    assert!(cache_lru.stats().evictions >= 1);
    let mut q1 = t1.clone();
    q1.push(1);
    let mut q2 = t2.clone();
    q2.push(1);
    assert!(cache_lru.probe(&key, &q1, 1024).is_none());
    assert!(cache_lru.probe(&key, &q2, 1024).is_some());
    cache_lru.set_limit(0).unwrap();
    assert_eq!(cache_lru.stats().entries, 0);
    assert_eq!(cache_lru.stats().total_bytes, 0);
    assert!(cache_lru.probe(&key, &q2, 1024).is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn disk_cache_rejects_checkpoint_bitflip_and_header_tamper() {
    let dir = temp_cache_dir("tamper");
    let key = sample_key(0x22);
    let tokens: Vec<u32> = (0..32).map(|i| 800 + i).collect();
    let cp = CheckpointRecord {
        token_pos: 32,
        payload: b"sensitive-recurrent-state-payload".to_vec(),
    };
    let slice = KvSliceSpec {
        tag: 0,
        layer: 0,
        unit_bytes: 64,
        units_total: 32,
    };
    let payload = vec![0x33_u8; 32 * 64];
    // Disabled config returns None cleanly without creating files.
    assert!(
        DiskPrefixCache::open(DiskCacheConfig {
            dir: dir.join("disabled"),
            max_bytes: 0,
        })
        .unwrap()
        .is_none()
    );

    let cache = DiskPrefixCache::open(DiskCacheConfig {
        dir: dir.clone(),
        max_bytes: 32 * 1024 * 1024,
    })
    .unwrap()
    .unwrap();
    assert!(
        cache
            .save(key, &tokens, std::slice::from_ref(&cp), &[slice], |w| {
                w.write_bytes(&payload)?;
                Ok(())
            })
            .unwrap()
    );
    cache.wait_idle();
    let mut query = tokens.clone();
    query.push(42);
    let matched = cache.probe(&key, &query, 1024).expect("match");
    // Corrupt 1 byte inside checkpoint payload -> SHA-256 must reject & quarantine.
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&matched.path)
            .unwrap();
        f.seek(SeekFrom::Start(matched.checkpoint.offset + 3))
            .unwrap();
        f.write_all(&[0xff]).unwrap();
    }
    let ok = cache
        .restore(
            &matched,
            |_| Ok(()),
            |s, n, r| r.read_slice_verified(s, n, |_| Ok(())),
        )
        .unwrap();
    assert!(!ok, "checkpoint SHA-256 bitflip must fail explicitly");
    assert!(!matched.path.exists());

    // Save again, corrupt 1 byte in fixed header, reopen -> must reject & delete on startup!
    assert!(
        cache
            .save(key, &tokens, std::slice::from_ref(&cp), &[slice], |w| {
                w.write_bytes(&payload)?;
                Ok(())
            })
            .unwrap()
    );
    cache.wait_idle();
    let matched2 = cache.probe(&key, &query, 1024).expect("match2");
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&matched2.path)
            .unwrap();
        f.seek(SeekFrom::Start(50)).unwrap();
        f.write_all(&[0xfe]).unwrap();
    }
    drop(cache);
    let reopened = DiskPrefixCache::open(DiskCacheConfig {
        dir: dir.clone(),
        max_bytes: 32 * 1024 * 1024,
    })
    .unwrap()
    .unwrap();
    assert_eq!(reopened.stats().entries, 0);
    assert!(!matched2.path.exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn disk_cache_async_save_bounded_drop_and_explicit_error_handling() {
    let dir = temp_cache_dir("async_bg");
    let key = sample_key(0x77);
    let tokens1: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let tokens2: Vec<u32> = (0..32).map(|i| 300 + i).collect();
    let cp = CheckpointRecord {
        token_pos: 32,
        payload: b"async-cp".to_vec(),
    };
    let slice = KvSliceSpec {
        tag: 0,
        layer: 0,
        unit_bytes: 64,
        units_total: 32,
    };
    let payload = vec![0x55_u8; 32 * 64];

    let cache = DiskPrefixCache::open(DiskCacheConfig {
        dir: dir.clone(),
        max_bytes: 32 * 1024 * 1024,
    })
    .unwrap()
    .unwrap();

    // 1. Bounded in-flight slot: while job 1 is mid-stream, a concurrent save
    //    must drop immediately without blocking and increment `dropped_saves`.
    let res1 = cache
        .save(key, &tokens1, std::slice::from_ref(&cp), &[slice], |w| {
            let res2 = cache
                .save(key, &tokens2, std::slice::from_ref(&cp), &[slice], |w2| {
                    w2.write_bytes(&payload)?;
                    Ok(())
                })
                .unwrap();
            assert!(!res2, "concurrent save must drop when in-flight slot busy");
            w.write_bytes(&payload)?;
            Ok(())
        })
        .unwrap();
    assert!(res1);
    cache.wait_idle();
    let st = cache.stats();
    assert_eq!(st.saves, 1);
    assert_eq!(st.dropped_saves, 1);
    assert_eq!(st.pending_saves, 0);
    assert_eq!(st.save_errors, 0);

    // 2. Explicit I/O error handling: removing cache directory causes background
    //    write to fail cleanly, increment `save_errors`, and leave cache usable.
    fs::remove_dir_all(&dir).unwrap();
    let res_err = cache
        .save(key, &tokens2, std::slice::from_ref(&cp), &[slice], |w| {
            w.write_bytes(&payload)?;
            Ok(())
        })
        .unwrap();
    assert!(
        res_err,
        "submission succeeded; failure happens in background"
    );
    cache.wait_idle();
    let st_err = cache.stats();
    assert_eq!(st_err.save_errors, 1);
    assert_eq!(st_err.pending_saves, 0);
    assert_eq!(st_err.saves, 1);

    // Recreate dir -> cache recovers cleanly on next save!
    fs::create_dir_all(&dir).unwrap();
    let res_ok = cache
        .save(key, &tokens2, std::slice::from_ref(&cp), &[slice], |w| {
            w.write_bytes(&payload)?;
            Ok(())
        })
        .unwrap();
    assert!(res_ok);
    cache.wait_idle();
    let st_ok = cache.stats();
    assert_eq!(st_ok.saves, 2);
    assert_eq!(st_ok.save_errors, 1);
    assert_eq!(st_ok.pending_saves, 0);

    let _ = fs::remove_dir_all(&dir);
}
