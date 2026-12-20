use super::{count_resident_pages, fadvise_all, interior_range, pick_ext4_dir, warm_range};
use crate::format::gguf::{
    Gguf,
    cache::os_page_size,
    cache_tests::{NEXT_ID, TempDirGuard, TensorSpec, build_gguf, make_f32_bytes, write_synced},
};
use std::{
    fs::{self, File},
    sync::atomic::Ordering,
    time::Instant,
};

#[test]
#[ignore = "requires Linux disk-backed ext4 filesystem"]
fn multi_shard_mixed_gguf_releases_only_dense_pages_on_both_shards() {
    let root = TempDirGuard(pick_ext4_dir().join(format!(
        "inference-r5e2-multi-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir_all(&root.0).unwrap();
    let ps = os_page_size().unwrap();

    let d0 = make_f32_bytes(524_288, 1.0);
    let l0 = make_f32_bytes(524_288, 2.0);
    let d1 = make_f32_bytes(524_288, 3.0);
    let l1 = make_f32_bytes(524_288, 4.0);
    let gap = 2_097_152_u64 + 4096;

    let (b0, ds0) = build_gguf(
        &[("split.no", 0), ("split.count", 2)],
        &[
            TensorSpec {
                name: "dense_s0",
                shape: &[512, 1024],
                kind: 0,
                data: &d0,
                rel_offset: 0,
            },
            TensorSpec {
                name: "lazy_s0",
                shape: &[512, 1024],
                kind: 0,
                data: &l0,
                rel_offset: gap,
            },
        ],
    );
    let (b1, ds1) = build_gguf(
        &[("split.no", 1), ("split.count", 2)],
        &[
            TensorSpec {
                name: "dense_s1",
                shape: &[512, 1024],
                kind: 0,
                data: &d1,
                rel_offset: 0,
            },
            TensorSpec {
                name: "lazy_s1",
                shape: &[512, 1024],
                kind: 0,
                data: &l1,
                rel_offset: gap,
            },
        ],
    );

    let s0 = root.0.join("mix-00001-of-00002.gguf");
    let s1 = root.0.join("mix-00002-of-00002.gguf");
    write_synced(&s0, &b0);
    write_synced(&s1, &b1);
    for (p, len) in [(&s0, b0.len()), (&s1, b1.len())] {
        let mut rf = File::open(p).unwrap();
        fadvise_all(&rf);
        warm_range(&mut rf, 0, len);
    }

    let (stats, lazy0, lazy1) = {
        let mut g = Gguf::open_mapped(&s0).unwrap();
        let t0 = g.take_matrix("dense_s0", 512, 1024).unwrap();
        g.with_matrix_slice(&t0, |s| {
            assert_eq!(s, d0.as_slice());
            Ok(())
        })
        .unwrap();
        let t1 = g.take_matrix("dense_s1", 512, 1024).unwrap();
        g.with_matrix_slice(&t1, |s| {
            assert_eq!(s, d1.as_slice());
            Ok(())
        })
        .unwrap();
        let lz0 = g.take_lazy_matrix("lazy_s0", 512, 1024).unwrap();
        let lz1 = g.take_lazy_matrix("lazy_s1", 512, 1024).unwrap();
        (g.finish_release_read_cache_stats().unwrap(), lz0, lz1)
    };
    assert_eq!(stats.ranges_attempted, 2);
    assert_eq!(stats.ranges_failed, 0);

    for (idx, p, ds, exp_lazy, handle) in [(0, &s0, ds0, &l0, lazy0), (1, &s1, ds1, &l1, lazy1)] {
        let rf = File::open(p).unwrap();
        let (d_s, d_l) = interior_range(ds, 2_097_152, ps);
        let (l_s, l_l) = interior_range(ds + gap, 2_097_152, ps);
        let (d_res, d_tot) = count_resident_pages(&rf, d_s, d_l);
        let (l_res, l_tot) = count_resident_pages(&rf, l_s, l_l);
        eprintln!("R5E2_MULTISHARD[{idx}]: dense={d_res}/{d_tot} lazy={l_res}/{l_tot}");
        assert_eq!(d_res, 0);
        assert!(l_res * 100 >= l_tot * 95);
        let mut scratch = vec![0_u8; 512 * 4];
        let mut out = vec![0.0_f32; 512];
        handle.read_row_f32(10, &mut scratch, &mut out).unwrap();
        let base = 10 * 512 * 4;
        for (i, &v) in out.iter().enumerate() {
            let exp =
                f32::from_le_bytes(exp_lazy[base + i * 4..base + i * 4 + 4].try_into().unwrap());
            assert_eq!(v.to_bits(), exp.to_bits());
        }
    }
}

#[test]
#[ignore = "requires Linux disk-backed ext4 filesystem"]
fn repeated_loads_and_warm_reload_cost_measurement() {
    let root = TempDirGuard(pick_ext4_dir().join(format!(
        "inference-r5e2-repeat-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir_all(&root.0).unwrap();
    let ps = os_page_size().unwrap();

    let payload = make_f32_bytes(2_097_152, 0.5); // 8 MiB
    let (bytes, ds) = build_gguf(
        &[],
        &[TensorSpec {
            name: "w",
            shape: &[1024, 2048],
            kind: 0,
            data: &payload,
            rel_offset: 0,
        }],
    );
    let p_base = root.0.join("rep-base.gguf");
    let p_cand = root.0.join("rep-cand.gguf");
    write_synced(&p_base, &bytes);
    write_synced(&p_cand, &bytes);
    let (in_s, in_l) = interior_range(ds, payload.len(), ps);

    for p in [&p_base, &p_cand] {
        let rf = File::open(p).unwrap();
        fadvise_all(&rf);
        assert_eq!(count_resident_pages(&rf, in_s, in_l).0, 0);
    }

    for cycle in 0..3 {
        let t0 = Instant::now();
        let mut gb = Gguf::open_mapped(&p_base).unwrap();
        let tb = gb.take_matrix("w", 1024, 2048).unwrap();
        let mut sum_b = 0_u64;
        gb.with_matrix_slice(&tb, |s| {
            sum_b = s.iter().step_by(4096).map(|&b| b as u64).sum();
            Ok(())
        })
        .unwrap();
        gb.finish().unwrap();
        let base_us = t0.elapsed().as_micros();

        let t1 = Instant::now();
        let mut gc = Gguf::open_mapped(&p_cand).unwrap();
        let tc = gc.take_matrix("w", 1024, 2048).unwrap();
        let mut sum_c = 0_u64;
        gc.with_matrix_slice(&tc, |s| {
            sum_c = s.iter().step_by(4096).map(|&b| b as u64).sum();
            Ok(())
        })
        .unwrap();
        let st = gc.finish_release_read_cache_stats().unwrap();
        let cand_us = t1.elapsed().as_micros();

        assert_eq!(sum_b, sum_c);
        assert_eq!(st.ranges_failed, 0);
        let (rb, tot) = count_resident_pages(&File::open(&p_base).unwrap(), in_s, in_l);
        let (rc, _) = count_resident_pages(&File::open(&p_cand).unwrap(), in_s, in_l);
        eprintln!(
            "R5E2_REPEAT[cycle={cycle}]: base_us={base_us} base_res={rb}/{tot} | cand_us={cand_us} cand_res={rc}/{tot}"
        );
        assert!(rb * 100 >= tot * 95);
        assert_eq!(rc, 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires Linux disk-backed ext4 filesystem and CUDA"]
fn cuda_model_load_releases_dense_pages_while_cpu_preserves_them_and_matches_logits() {
    use crate::{CpuKernel, CudaCompute, Device, Model, test_support};

    let root = TempDirGuard(pick_ext4_dir().join(format!(
        "inference-r5e2-e2e-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir_all(&root.0).unwrap();
    let ps = os_page_size().unwrap();
    let ckpt = test_support::Checkpoint::new(test_support::Encoding::F32, None);
    let p_cpu = root.0.join("lfm3-cpu.gguf");
    let p_cuda = root.0.join("lfm3-cuda.gguf");
    let ckpt_bytes = ckpt.bytes();
    write_synced(&p_cpu, &ckpt_bytes);
    write_synced(&p_cuda, &ckpt_bytes);
    let file_len = fs::metadata(&p_cpu).unwrap().len() as usize;

    // Check interior pages of the largest dense tensor (token_embd / weights region).
    // Header is < 8 KiB; check `[16 KiB .. align_down(file_len - 4096)]` where dense weights live.
    let probe_start = 16_384_u64;
    let probe_end = ((file_len as u64).saturating_sub(ps)) & !(ps - 1);
    let probe_len = (probe_end - probe_start) as usize;
    assert!(probe_len >= 16 * ps as usize);

    for p in [&p_cpu, &p_cuda] {
        let mut rf = File::open(p).unwrap();
        fadvise_all(&rf);
        warm_range(&mut rf, 0, file_len);
        assert_eq!(
            count_resident_pages(&File::open(p).unwrap(), probe_start, probe_len).0,
            probe_len / ps as usize
        );
    }

    let cpu_model = Model::load_on(&p_cpu, Device::Cpu(CpuKernel::Scalar)).unwrap();
    let cuda_model = Model::load_on(
        &p_cuda,
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::F32,
        },
    )
    .unwrap();

    let (cpu_res, tot) = count_resident_pages(&File::open(&p_cpu).unwrap(), probe_start, probe_len);
    let (cuda_res, _) = count_resident_pages(&File::open(&p_cuda).unwrap(), probe_start, probe_len);
    eprintln!("R5E2_CUDA_E2E: cpu_res={cpu_res}/{tot} cuda_res={cuda_res}/{tot}");
    assert!(
        cpu_res * 100 >= tot * 95,
        "CPU load must preserve warm cache: {cpu_res}/{tot}"
    );
    assert!(
        cuda_res * 100 <= tot * 15,
        "CUDA load must drop dense interior pages (leaving at most shared tensor edges): {cuda_res}/{tot}"
    );

    // Exact forward parity on both models.
    let mut s_cpu = cpu_model.session(32).unwrap();
    let mut s_cuda = cuda_model.session(32).unwrap();
    let prompt = [65_u32, 66, 67, 68];
    let l_cpu = s_cpu.prefill(&prompt).unwrap().to_vec();
    let l_cuda = s_cuda.prefill(&prompt).unwrap().to_vec();
    let max_diff = l_cpu
        .iter()
        .zip(&l_cuda)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "R5E2_CUDA_E2E_PARITY: vocab={} max_abs_diff={max_diff:.3e}",
        l_cpu.len()
    );
    assert!(max_diff <= 1e-4, "logit mismatch: {max_diff}");
    drop(s_cpu);
    drop(s_cuda);
    drop(cpu_model);
    drop(cuda_model);
    // Verify zero GGUF descriptors or memory mappings remain for either checkpoint file.
    for target in [&p_cpu, &p_cuda] {
        let leaked_fd = fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| fs::read_link(e.path()).ok())
            .any(|link| link == *target);
        assert!(
            !leaked_fd,
            "leaked file descriptor for {}",
            target.display()
        );
    }
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    assert!(
        !maps.contains("lfm3-cpu.gguf"),
        "leaked mmap for lfm3-cpu.gguf"
    );
    assert!(
        !maps.contains("lfm3-cuda.gguf"),
        "leaked mmap for lfm3-cuda.gguf"
    );
}
