//! Permanent CUDA regression tests for B-4: Inkling RAM/SSD prefix recovery,
//! truncated checkpoint handling, post-bind fault rollback, retry, and peer isolation.

use super::{
    cuda_pool::{RadixRestoreFault, set_inject_radix_fault},
    test_fixtures::build_synthetic_inkling_gguf_ctx,
};
use crate::{
    CudaCompute, Device, LoadOptions, Model, ops::Ops, runtime::kv::disk_prefix::DiskPrefixState,
};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "inference-r6b1-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn find_infcache_file(cache_dir: &std::path::Path) -> PathBuf {
    fs::read_dir(cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("infcache"))
        .expect("expected persisted .infcache file")
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
#[ignore = "requires a CUDA device"]
fn b4_inkling_prefix_recovery_ram_plus_corrupt_ssd_valid_ssd_miss_and_peer() {
    let dir = temp_dir("b4-green-inkling");
    let gguf_path = dir.join("inkling_synth.gguf");
    let cache_dir = dir.join("cache");
    fs::write(
        &gguf_path,
        build_synthetic_inkling_gguf_ctx(false, false, 1536),
    )
    .unwrap();

    let dev = Device::Cuda {
        ordinal: 0,
        compute: CudaCompute::Balanced,
    };
    let full_prompt: Vec<u32> = (0..1056).map(|i| ((i * 13 + 5) % 60 + 1) as u32).collect();
    let other_prompt: Vec<u32> = (0..64).map(|i| ((i * 7 + 29) % 60 + 1) as u32).collect();

    // 1. Cold controls (no SSD cache).
    let cold_model = Model::load_on_configured(
        &gguf_path,
        dev,
        LoadOptions {
            context: Some(1536),
            disk_cache_mib: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    let mut cold_sess = cold_model.session(1536).unwrap();
    let cold_logits = cold_sess.prefill(&full_prompt).unwrap().to_vec();
    let cold_id = argmax(&cold_logits);
    let mut cold_other = cold_model.session(1536).unwrap();
    let cold_other_logits = cold_other.prefill(&other_prompt).unwrap().to_vec();
    drop(cold_other);
    drop(cold_sess);
    drop(cold_model);

    // 2. Persist a valid 1040-token SSD entry (`65 * 16` blocks).
    let writer_model = Model::load_on_configured(
        &gguf_path,
        dev,
        LoadOptions {
            context: Some(1536),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_write = writer_model.session(1536).unwrap();
    s_write.retain(&full_prompt[..1040]).unwrap();
    s_write.save_prefix(&full_prompt[..1040]).unwrap();
    drop(s_write);
    drop(writer_model);

    // 3. Reload with empty RAM Radix + valid 1040-token SSD entry.
    //    Populate RAM Radix with SHORTER 1024-token prefix only.
    let model = Model::load_on_configured(
        &gguf_path,
        dev,
        LoadOptions {
            context: Some(1536),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_ram = model.session(1536).unwrap();
    s_ram.retain(&full_prompt[..1024]).unwrap();
    s_ram
        .save_prefix_inner(&full_prompt[..1024], false)
        .unwrap();
    drop(s_ram);

    // 3a. Valid longer SSD beats shorter RAM (1040 > 1024) and matches cold control.
    let mut s_valid_ssd = model.session(1536).unwrap();
    assert_eq!(s_valid_ssd.prefill_cached(&full_prompt).unwrap(), 1040);
    let ssd_logits = s_valid_ssd.prefill(&full_prompt[1040..]).unwrap().to_vec();
    assert_eq!(argmax(&ssd_logits), cold_id);
    assert!(max_abs_diff(&cold_logits, &ssd_logits) <= 1e-4);
    drop(s_valid_ssd);

    // 3b. Corrupt the LAST byte of the 1040-token `.infcache` extent (past header + checkpoint)
    //     so `InklingDisk::prepare(1040)` runs `work.reset()`, slice integrity fails, and
    //     `prefill_cached` cleanly reinstalls valid 1024-token RAM prefix.
    let kvcache_file = find_infcache_file(&cache_dir);
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&kvcache_file)
            .unwrap();
        let len = f.metadata().unwrap().len();
        f.seek(SeekFrom::Start(len - 1)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0xff;
        f.seek(SeekFrom::Start(len - 1)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
    }
    let mut s_corrupt = model.session(1536).unwrap();
    let hit = s_corrupt.prefill_cached(&full_prompt).unwrap();
    assert_eq!(
        hit, 1024,
        "must reinstall valid shorter RAM prefix after failed longer SSD"
    );
    let rec_logits = s_corrupt.prefill(&full_prompt[hit..]).unwrap().to_vec();
    assert_eq!(argmax(&rec_logits), cold_id);
    assert!(
        max_abs_diff(&cold_logits, &rec_logits) <= 1e-4,
        "recovered continuation must match cold control"
    );

    // 3c. Fresh miss, RAM-only hit, reset + retry, and healthy peer isolation.
    let mut s_miss = model.session(1536).unwrap();
    assert_eq!(s_miss.prefill_cached(&other_prompt).unwrap(), 0);
    let miss_logits = s_miss.prefill(&other_prompt).unwrap().to_vec();
    assert!(max_abs_diff(&cold_other_logits, &miss_logits) <= 1e-4);

    let mut s_ram_only = model.session(1536).unwrap();
    assert_eq!(s_ram_only.prefill_cached(&full_prompt).unwrap(), 1024);
    let ram_logits = s_ram_only.prefill(&full_prompt[1024..]).unwrap().to_vec();
    assert_eq!(argmax(&ram_logits), cold_id);
    assert!(max_abs_diff(&cold_logits, &ram_logits) <= 1e-4);

    let mut s_retry = model.session(1536).unwrap();
    assert_eq!(s_retry.prefill_cached(&full_prompt).unwrap(), 1024);
    let retry_logits = s_retry.prefill(&full_prompt[1024..]).unwrap().to_vec();
    assert_eq!(argmax(&retry_logits), cold_id);
    assert!(max_abs_diff(&cold_logits, &retry_logits) <= 1e-4);

    drop(s_retry);
    drop(s_corrupt);
    drop(s_miss);
    drop(s_ram_only);
    drop(model);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires a CUDA device"]
fn b4_inkling_truncated_checkpoint_and_radix_post_bind_faults_release_leases_cleanly() {
    let dir = temp_dir("b4-fault-inkling");
    let gguf_path = dir.join("inkling_synth.gguf");
    fs::write(
        &gguf_path,
        build_synthetic_inkling_gguf_ctx(false, false, 128),
    )
    .unwrap();

    let gguf = crate::format::gguf::Gguf::open(&gguf_path).unwrap();
    let cuda = crate::cuda::Cuda::open(0, CudaCompute::Balanced).unwrap();
    let net = super::Network::load_cuda(
        gguf,
        64,
        cuda,
        LoadOptions {
            context: Some(128),
            disk_cache_mib: Some(0),
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Truncated checkpoint payload must return `Ok(false)` (invalid data, not Err)
    //    and `invalidate_restore` releases leased blocks cleanly.
    let mut w = net.workspace(128).unwrap();
    {
        let _g = net.device.enter().unwrap();
        let mut ds = net.disk_state(&mut w);
        assert!(ds.prepare_restore(32).unwrap());
        let mut bad_payload = Vec::new();
        bad_payload.extend_from_slice(&8u64.to_le_bytes());
        bad_payload.extend_from_slice(&[0u8; 8]); // too short for conv + missing window KV
        assert!(
            !ds.apply_checkpoint(32, &bad_payload).unwrap(),
            "truncated Inkling checkpoint must return Ok(false)"
        );
        ds.invalidate_restore();
    }
    assert!(w.global_blocks.is_empty());
    assert_eq!(w.position, 0);
    drop(w);

    // 2. Populate RAM Radix, then inject post-claim window failure AND post-bind conv failure.
    let prompt: Vec<u32> = (0..48).map(|i| ((i * 5 + 3) % 60 + 1) as u32).collect();
    let mut w_pub = net.workspace(128).unwrap();
    net.evaluate_cuda(
        &prompt[..32],
        &mut w_pub,
        crate::runtime::execution::CudaOut::State,
    )
    .unwrap();
    net.publish_radix_prefix(&mut w_pub).unwrap();
    drop(w_pub);

    let baseline_active = net
        .shared_pool
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .global
        .pool
        .active_blocks();

    for fault in [RadixRestoreFault::Window, RadixRestoreFault::Conv] {
        let mut w_fail = net.workspace(128).unwrap();
        set_inject_radix_fault(Some(fault));
        let res = net.try_match_radix_prefix(&mut w_fail, &prompt);
        set_inject_radix_fault(None);
        assert!(res.is_err(), "injected radix fault must propagate Err");
        assert!(
            w_fail.global_blocks.is_empty(),
            "blocks must be released on fault"
        );
        assert_eq!(w_fail.position, 0);
        let active_after = w_fail.pool.lock().unwrap().global.pool.active_blocks();
        assert_eq!(
            active_after, baseline_active,
            "active block count must return to baseline without leak or double-free"
        );
        // Retry after reset must succeed cleanly without panicking in PageLease::bind.
        w_fail.reset();
        assert_eq!(
            net.try_match_radix_prefix(&mut w_fail, &prompt).unwrap(),
            32
        );
        drop(w_fail);
    }

    let _ = fs::remove_dir_all(&dir);
}
