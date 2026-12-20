//! Unit tests for `disk_prefix::restore` tri-state recovery, late slice failure,
//! invalid checkpoint data vs genuine device errors, and exact single invalidation.

use super::{DiskPrefixState, RestoreOutcome, restore, save};
use crate::{
    ComputeProfile, Error, Result,
    runtime::kv::{
        BLOCK_TOKENS,
        disk_cache::{DiskCacheConfig, DiskPrefixCache},
        disk_cache_format::{CheckpointRecord, DiskPrefixKey, KvSliceEntry, KvSliceSpec},
        disk_cache_io::{BulkExtentWriter, VerifiedExtentReader},
    },
};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "inference-r6b1-dp-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct MockState {
    context: usize,
    slices: Vec<Vec<u8>>,
    restored_slices: Vec<Vec<u8>>,
    restored_cp: Vec<u8>,
    prepared: usize,
    completed: usize,
    invalidated: usize,
    fail_prepare: bool,
    fail_slice_idx: Option<usize>,
    reject_slice_idx: Option<usize>,
    reject_checkpoint: bool,
    fail_checkpoint: bool,
}

impl MockState {
    fn new(context: usize, slice_bytes: usize) -> Self {
        Self {
            context,
            slices: vec![vec![0xA5; slice_bytes], vec![0x5A; slice_bytes]],
            restored_slices: vec![Vec::new(), Vec::new()],
            restored_cp: Vec::new(),
            prepared: 0,
            completed: 0,
            invalidated: 0,
            fail_prepare: false,
            fail_slice_idx: None,
            reject_slice_idx: None,
            reject_checkpoint: false,
            fail_checkpoint: false,
        }
    }
}

impl DiskPrefixState for MockState {
    fn key(&self, fingerprint: [u8; 32], profile: ComputeProfile) -> Result<DiskPrefixKey> {
        Ok(DiskPrefixKey {
            model_fingerprint: fingerprint,
            arch_id: 99,
            kv_precision: 2,
            compute_profile: match profile {
                ComputeProfile::Strict => 1,
                ComputeProfile::Balanced => 2,
            },
        })
    }
    fn context(&self) -> usize {
        self.context
    }
    fn describe(&self, tokens: usize) -> Result<Option<Vec<KvSliceSpec>>> {
        let blocks = (tokens / BLOCK_TOKENS) as u32;
        let ub = (self.slices[0].len() / blocks as usize) as u64;
        Ok(Some(vec![
            KvSliceSpec {
                tag: 10,
                layer: 0,
                unit_bytes: ub,
                units_total: blocks,
            },
            KvSliceSpec {
                tag: 11,
                layer: 0,
                unit_bytes: ub,
                units_total: blocks,
            },
        ]))
    }
    fn write_slices(
        &self,
        _tokens: usize,
        writer: &mut BulkExtentWriter<'_>,
        _bounce: &mut [u8],
    ) -> Result<()> {
        for s in &self.slices {
            writer.write_bytes(s)?;
        }
        Ok(())
    }
    fn prepare_restore(&mut self, _pos: usize) -> Result<bool> {
        self.prepared += 1;
        if self.fail_prepare {
            return Err(Error::Device(String::from("mock prepare failure")));
        }
        Ok(true)
    }
    fn read_slice(
        &mut self,
        slice: &KvSliceEntry,
        prefix_bytes: u64,
        reader: &mut VerifiedExtentReader<'_>,
    ) -> Result<bool> {
        let idx = if slice.spec.tag == 10 { 0 } else { 1 };
        if self.fail_slice_idx == Some(idx) {
            return Err(Error::Device(String::from("mock slice upload error")));
        }
        if self.reject_slice_idx == Some(idx) {
            return Ok(false);
        }
        let mut dst = Vec::new();
        let ok = reader.read_slice_verified(slice, prefix_bytes, |chunk| {
            dst.extend_from_slice(chunk);
            Ok(())
        })?;
        if ok {
            self.restored_slices[idx] = dst;
        }
        Ok(ok)
    }
    fn apply_checkpoint(&mut self, _pos: usize, payload: &[u8]) -> Result<bool> {
        if self.fail_checkpoint {
            return Err(Error::Device(String::from("mock checkpoint upload error")));
        }
        if self.reject_checkpoint {
            return Ok(false);
        }
        self.restored_cp = payload.to_vec();
        Ok(true)
    }
    fn complete_restore(&mut self, pos: usize, _tokens: &[u32]) {
        self.completed = pos;
    }
    fn invalidate_restore(&mut self) {
        self.invalidated += 1;
        for s in &mut self.restored_slices {
            s.clear();
        }
        self.restored_cp.clear();
        self.completed = 0;
    }
}

#[test]
fn b4_disk_prefix_restore_distinguishes_not_attempted_restored_reset_and_device_errors() {
    let dir = temp_cache_dir("tristate");
    let cache = DiskPrefixCache::open(DiskCacheConfig {
        dir: dir.clone(),
        max_bytes: 32 << 20,
    })
    .unwrap()
    .expect("cache opened");
    let fp = [0x11u8; 32];
    let tokens: Vec<u32> = (0..64).collect();
    let saved = MockState::new(128, 1024);
    let cps = [CheckpointRecord {
        token_pos: 32,
        payload: vec![1, 2, 3, 4],
    }];
    assert!(
        save(
            &saved,
            &cache,
            fp,
            ComputeProfile::Balanced,
            &tokens[..32],
            &cps
        )
        .unwrap()
    );
    cache.wait_idle();

    // 1. min_tokens >= pos -> NotAttempted (prepare never called).
    let mut s = MockState::new(128, 1024);
    assert_eq!(
        restore(&mut s, &cache, fp, ComputeProfile::Balanced, &tokens, 32).unwrap(),
        RestoreOutcome::NotAttempted
    );
    assert_eq!((s.prepared, s.invalidated), (0, 0));

    // 2. Valid longer restore -> Restored(32).
    let mut s = MockState::new(128, 1024);
    assert_eq!(
        restore(&mut s, &cache, fp, ComputeProfile::Balanced, &tokens, 16).unwrap(),
        RestoreOutcome::Restored(32)
    );
    assert_eq!((s.prepared, s.completed, s.invalidated), (1, 32, 0));
    assert_eq!(s.restored_slices[0].len(), 1024);
    assert_eq!(s.restored_slices[1].len(), 1024);

    // 3. Late failure AFTER slice 0 succeeded (slice 1 returns Ok(false)) -> ResetOnFailure + invalidate once.
    let mut s = MockState::new(128, 1024);
    s.reject_slice_idx = Some(1);
    assert_eq!(
        restore(&mut s, &cache, fp, ComputeProfile::Balanced, &tokens, 16).unwrap(),
        RestoreOutcome::ResetOnFailure
    );
    assert_eq!((s.prepared, s.completed, s.invalidated), (1, 0, 1));
    assert!(
        s.restored_slices[0].is_empty(),
        "invalidate must clear earlier slice 0"
    );

    // Re-save (entry was removed on failure) and test invalid checkpoint payload -> ResetOnFailure.
    assert!(
        save(
            &saved,
            &cache,
            fp,
            ComputeProfile::Balanced,
            &tokens[..32],
            &cps
        )
        .unwrap()
    );
    cache.wait_idle();
    let mut s = MockState::new(128, 1024);
    s.reject_checkpoint = true;
    assert_eq!(
        restore(&mut s, &cache, fp, ComputeProfile::Balanced, &tokens, 16).unwrap(),
        RestoreOutcome::ResetOnFailure
    );
    assert_eq!((s.prepared, s.completed, s.invalidated), (1, 0, 1));

    // 4. Genuine device errors in prepare / slice / checkpoint propagate Err AND invalidate once.
    for mode in 0..3 {
        let mut s = MockState::new(128, 1024);
        match mode {
            0 => s.fail_prepare = true,
            1 => s.fail_slice_idx = Some(1),
            _ => s.fail_checkpoint = true,
        }
        assert!(restore(&mut s, &cache, fp, ComputeProfile::Balanced, &tokens, 16).is_err());
        assert_eq!(
            s.invalidated, 1,
            "device error mode {mode} must invalidate once"
        );
        assert!(s.restored_slices[0].is_empty());
    }

    // 5. Corrupt extent byte on disk -> ResetOnFailure + entry evicted -> next probe is NotAttempted.
    let file = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("infcache"))
        .unwrap();
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&file)
            .unwrap();
        let len = f.metadata().unwrap().len();
        f.seek(SeekFrom::Start(len - 1)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0xff;
        f.seek(SeekFrom::Start(len - 1)).unwrap();
        f.write_all(&b).unwrap();
    }
    let mut s = MockState::new(128, 1024);
    assert_eq!(
        restore(&mut s, &cache, fp, ComputeProfile::Balanced, &tokens, 16).unwrap(),
        RestoreOutcome::ResetOnFailure
    );
    assert_eq!(s.invalidated, 1);
    let mut s2 = MockState::new(128, 1024);
    assert_eq!(
        restore(&mut s2, &cache, fp, ComputeProfile::Balanced, &tokens, 16).unwrap(),
        RestoreOutcome::NotAttempted
    );

    let _ = fs::remove_dir_all(&dir);
}
