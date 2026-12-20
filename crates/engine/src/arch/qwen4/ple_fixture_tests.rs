//! Failure-safe parallel ownership and exclusive directory/file collision
//! regressions for Qwen4 PLE test fixtures.

use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        Arc, Barrier,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use super::{
    super::ple::{PleTable, PleTokenHistory},
    fixtures::{create_unique_ple_file_at, make_ple_table_with_seed, tiny_config},
};

/// Exclusive temporary directory owner created via atomic `fs::create_dir`.
/// Never reuses or deletes a pre-existing directory, and cleans up only its own
/// directory on drop (including unwind/error paths).
struct OwnedTempDir(PathBuf);

impl OwnedTempDir {
    fn create_in(parent: &Path, prefix: &str, start_seq: u64) -> std::io::Result<Self> {
        for attempt in 0..64u64 {
            let seq = start_seq.wrapping_add(attempt);
            let path = parent.join(format!("{prefix}_{}_{seq}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exhausted unique test directory paths",
        ))
    }

    fn create_private(prefix: &str) -> std::io::Result<Self> {
        static NEXT_DIR_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        Self::create_in(&std::env::temp_dir(), prefix, seq)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for OwnedTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Runs concurrent same-shape PLE fixture owners behind a single infallible
/// start gate (before any fallible work). Each worker returns its still-live
/// `PleTable` owner, path, and initial read result to the parent via `join()`,
/// so no failure or panic in one worker can ever strand peer workers on a
/// post-fallible barrier.
fn run_parallel_ple_workers(
    seeds: &[u64],
    tokens: &[u32],
    inject_fail_worker: Option<usize>,
    inject_panic_worker: Option<usize>,
) -> Result<Vec<(PleTable, PathBuf, Vec<f32>)>, String> {
    let cfg = tiny_config();
    let pcfg = cfg.ple.as_ref().unwrap().clone();
    let start_gate = Arc::new(Barrier::new(seeds.len()));

    let handles: Vec<_> = seeds
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, seed)| {
            let cfg_t = cfg.clone();
            let pcfg_t = pcfg.clone();
            let tokens_t = tokens.to_vec();
            let gate = Arc::clone(&start_gate);
            thread::spawn(move || -> Result<(PleTable, PathBuf, Vec<f32>), String> {
                // Single infallible rendezvous before any fallible operation.
                gate.wait();
                if inject_fail_worker == Some(idx) {
                    return Err(format!("injected failure in worker {idx}"));
                }
                if inject_panic_worker == Some(idx) {
                    panic!("injected panic in worker {idx}");
                }
                let (ple, path) = make_ple_table_with_seed(&cfg_t, seed);
                let mut hist = PleTokenHistory::new(pcfg_t.eos_token_id);
                let mut out = vec![0.0_f32; tokens_t.len() * pcfg_t.embed_width()];
                ple.lookup_batch(&mut hist, &tokens_t, &mut out)
                    .map_err(|e| format!("worker {idx} lookup failed: {e}"))?;
                Ok((ple, path, out))
            })
        })
        .collect();

    // Always join every worker before inspecting errors so live handles drop
    // cleanly and no thread is detached or left waiting.
    let mut owners = Vec::with_capacity(handles.len());
    let mut first_err: Option<String> = None;
    for (idx, handle) in handles.into_iter().enumerate() {
        match handle.join() {
            Ok(Ok(item)) => owners.push(item),
            Ok(Err(err)) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some(format!("worker {idx} panicked"));
                }
            }
        }
    }
    if let Some(err) = first_err {
        drop(owners);
        return Err(err);
    }
    Ok(owners)
}

#[test]
fn d8_parallel_ple_fixtures_isolate_same_shape_lifetimes_and_clean_up() {
    let cfg = tiny_config();
    let pcfg = cfg.ple.as_ref().unwrap().clone();
    let seeds = [9901u64, 19901, 29901, 39901];
    let tokens = [1u32, 5, 11, 2];

    // Capture exact independent serial references for each distinct seed.
    let expected: Vec<Vec<f32>> = seeds
        .iter()
        .map(|&seed| {
            let (ple, path) = make_ple_table_with_seed(&cfg, seed);
            let mut hist = PleTokenHistory::new(pcfg.eos_token_id);
            let mut out = vec![0.0_f32; tokens.len() * pcfg.embed_width()];
            ple.lookup_batch(&mut hist, &tokens, &mut out).unwrap();
            drop(ple);
            assert!(
                !path.exists(),
                "PLE fixture must be cleaned up after drop: {}",
                path.display()
            );
            out
        })
        .collect();
    assert_ne!(expected[0], expected[1]);

    // Four concurrent same-shape owners return still-live handles to the parent.
    let owners = run_parallel_ple_workers(&seeds, &tokens, None, None).unwrap();
    let paths: Vec<PathBuf> = owners.iter().map(|(_, p, _)| p.clone()).collect();
    let unique: BTreeSet<_> = paths.iter().collect();
    assert_eq!(
        unique.len(),
        paths.len(),
        "concurrent PLE fixtures must receive distinct paths"
    );

    // Verify initial worker outputs AND perform a second overlapping read while
    // all four PleTable owners are simultaneously alive.
    for ((ple, _, worker_out), exp) in owners.iter().zip(&expected) {
        assert_eq!(worker_out, exp);
        let mut hist = PleTokenHistory::new(pcfg.eos_token_id);
        let mut overlap_out = vec![0.0_f32; tokens.len() * pcfg.embed_width()];
        ple.lookup_batch(&mut hist, &tokens, &mut overlap_out)
            .unwrap();
        assert_eq!(&overlap_out, exp);
    }

    drop(owners);
    for path in &paths {
        assert!(
            !path.exists(),
            "parallel PLE fixture leaked on disk: {}",
            path.display()
        );
    }
}

#[test]
fn d8_parallel_ple_worker_failure_or_panic_terminates_cleanly_without_hanging() {
    let seeds = [9901u64, 19901, 29901, 39901];
    let tokens = [1u32, 5, 11, 2];

    let err_fail = run_parallel_ple_workers(&seeds, &tokens, Some(1), None)
        .err()
        .expect("injected worker failure must return Err");
    assert!(err_fail.contains("injected failure in worker 1"));

    let err_panic = run_parallel_ple_workers(&seeds, &tokens, None, Some(2))
        .err()
        .expect("injected worker panic must return Err without stranding peers");
    assert!(err_panic.contains("worker 2 panicked"));
}

#[test]
fn d8_ple_fixture_and_temp_dir_skip_preexisting_collisions_without_overwriting() {
    // 1. Owned sandbox directory; never removes or reuses any pre-existing dir.
    let sandbox = OwnedTempDir::create_private("inference_qwen4_ple_sandbox").unwrap();

    // 2. Pre-create a colliding child directory + sentinel inside our owned sandbox.
    let collide_seq = 42u64;
    let existing_dir = sandbox.path().join(format!(
        "inference_qwen4_dir_{}_{collide_seq}",
        std::process::id()
    ));
    fs::create_dir(&existing_dir).unwrap();
    let dir_sentinel = existing_dir.join("keep.txt");
    let dir_sentinel_bytes = b"PREEXISTING_DIR_SENTINEL";
    fs::write(&dir_sentinel, dir_sentinel_bytes).unwrap();

    let owned_child =
        OwnedTempDir::create_in(sandbox.path(), "inference_qwen4_dir", collide_seq).unwrap();
    let owned_child_path = owned_child.path().to_path_buf();
    assert_ne!(
        owned_child_path, existing_dir,
        "OwnedTempDir must skip pre-existing colliding directory"
    );

    // 3. Pre-create a colliding PLE file + sentinel inside the newly owned child dir.
    let total_rows = 60usize;
    let file_sentinel_path = owned_child_path.join(format!(
        "inference_qwen4_ple_test_{}_{}_{}.bin",
        std::process::id(),
        total_rows,
        collide_seq
    ));
    let file_sentinel = b"KEEP_EXISTING_FILE_SENTINEL";
    fs::write(&file_sentinel_path, file_sentinel).unwrap();

    let payload = b"NEW_EXCLUSIVE_PAYLOAD_BYTES";
    let (mut file, created_path) =
        create_unique_ple_file_at(&owned_child_path, total_rows, collide_seq, payload).unwrap();
    assert_ne!(
        created_path, file_sentinel_path,
        "PLE fixture must skip pre-existing colliding file"
    );
    assert_eq!(fs::read(&file_sentinel_path).unwrap(), file_sentinel);

    file.seek(SeekFrom::Start(0)).unwrap();
    let mut got = Vec::new();
    file.read_to_end(&mut got).unwrap();
    assert_eq!(got, payload);
    drop(file);
    assert!(
        !created_path.exists(),
        "exclusive PLE fixture must clean up on drop"
    );
    assert_eq!(fs::read(&file_sentinel_path).unwrap(), file_sentinel);

    // Dropping owned_child removes ONLY owned_child_path; pre-existing dir & sentinel survive.
    drop(owned_child);
    assert!(!owned_child_path.exists());
    assert!(existing_dir.is_dir());
    assert_eq!(fs::read(&dir_sentinel).unwrap(), dir_sentinel_bytes);

    let sandbox_path = sandbox.path().to_path_buf();
    drop(sandbox);
    assert!(!sandbox_path.exists());
}
