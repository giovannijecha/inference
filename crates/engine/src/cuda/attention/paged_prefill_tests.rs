use super::*;
use crate::{CudaCompute, ops::Ops};

#[test]
#[ignore = "requires a CUDA device"]
fn paged_prefill_q8_and_q4_match_f16() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _guard = cuda.enter().unwrap();
    let heads = Heads {
        query: 4,
        kv: 2,
        width: 128,
    };
    let count = 40usize;
    let max_blocks = count.div_ceil(16);
    let make_vec = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 13) % 97) as f32 - 48.0) * 0.025)
            .collect()
    };
    let q_dev = cuda
        .vector(make_vec(count * heads.query_width(), 11))
        .unwrap();
    let g_dev = cuda
        .vector(make_vec(count * heads.query_width(), 17))
        .unwrap();
    let k_dev = cuda.vector(make_vec(count * heads.kv_width(), 23)).unwrap();
    let v_dev = cuda.vector(make_vec(count * heads.kv_width(), 29)).unwrap();
    let bt = cuda.allocate(max_blocks, false).unwrap();
    bt.upload_ids(&(0..max_blocks as u32).collect::<Vec<_>>())
        .unwrap();
    let sids = cuda.allocate(count, true).unwrap();
    sids.upload_ids(&vec![0u32; count]).unwrap();
    let pos = cuda.allocate(count, false).unwrap();
    pos.upload_ids(&(0..count as u32).collect::<Vec<_>>())
        .unwrap();

    let run = |prec: KvPrecision| -> Vec<f32> {
        let mut arena = PagedKvArena::allocate(&cuda, max_blocks, heads, prec).unwrap();
        cuda.run_paged_kv_write(
            &mut arena, &k_dev, &v_dev, &sids, &pos, &bt, max_blocks, count,
        )
        .unwrap();
        let mut out = cuda.scratch(count * heads.query_width()).unwrap();
        cuda.run_paged_prefill(
            &arena,
            PagedPrefillArgs {
                q: &q_dev,
                gate: Some(&g_dev),
                gate_mode: PagedGateMode::Elementwise,
                output: &mut out,
                block_table: &bt,
                start_pos: 0,
                count,
                window: None,
            },
        )
        .unwrap();
        let mut host = vec![0.0f32; count * heads.query_width()];
        out.download_f32(&mut host).unwrap();
        host
    };
    let ref_f16 = run(KvPrecision::F16);
    for (prec, tol) in [(KvPrecision::Q8_0, 0.02f32), (KvPrecision::Q4_0, 0.12f32)] {
        let got = run(prec);
        let max_err = ref_f16
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= tol,
            "{prec:?} paged prefill max_err={max_err} > {tol}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn paged_prefill_tc_matches_strict_d256_continuation_and_window() {
    let strict = Cuda::open(0, CudaCompute::F32).unwrap();
    let balanced = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let total = 72usize;
    let start_pos = 37usize;
    let count = total - start_pos;
    let max_blocks = total.div_ceil(16);
    let make_vec = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 41 + seed * 19) % 101) as f32 - 50.0) * 0.02)
            .collect()
    };

    for kv in [2usize, 1usize] {
        let heads = Heads {
            query: 4,
            kv,
            width: 256,
        };
        let k_host = make_vec(total * heads.kv_width(), 23);
        let v_host = make_vec(total * heads.kv_width(), 29);
        let q_host = make_vec(count * heads.query_width(), 11);
        let g_host = make_vec(count * heads.query_width(), 17);

        let run = |cuda: &Cuda, prec: KvPrecision, window: Option<usize>| -> Vec<f32> {
            let _guard = cuda.enter().unwrap();
            let k_dev = cuda.vector(k_host.clone()).unwrap();
            let v_dev = cuda.vector(v_host.clone()).unwrap();
            let q_dev = cuda.vector(q_host.clone()).unwrap();
            let g_dev = cuda.vector(g_host.clone()).unwrap();
            let bt = cuda.allocate(max_blocks, false).unwrap();
            bt.upload_ids(&(0..max_blocks as u32).collect::<Vec<_>>())
                .unwrap();
            let sids = cuda.allocate(total, true).unwrap();
            sids.upload_ids(&vec![0u32; total]).unwrap();
            let pos = cuda.allocate(total, false).unwrap();
            pos.upload_ids(&(0..total as u32).collect::<Vec<_>>())
                .unwrap();
            let mut arena = PagedKvArena::allocate(cuda, max_blocks, heads, prec).unwrap();
            cuda.run_paged_kv_write(
                &mut arena, &k_dev, &v_dev, &sids, &pos, &bt, max_blocks, total,
            )
            .unwrap();
            let mut out = cuda.scratch(count * heads.query_width()).unwrap();
            cuda.run_paged_prefill(
                &arena,
                PagedPrefillArgs {
                    q: &q_dev,
                    gate: Some(&g_dev),
                    gate_mode: PagedGateMode::Elementwise,
                    output: &mut out,
                    block_table: &bt,
                    start_pos,
                    count,
                    window,
                },
            )
            .unwrap();
            let mut host = vec![0.0f32; count * heads.query_width()];
            out.download_f32(&mut host).unwrap();
            host
        };

        for prec in [KvPrecision::Q8_0, KvPrecision::Q4_0] {
            for window in [None, Some(24)] {
                let ref_s = run(&strict, prec, window);
                let got_b = run(&balanced, prec, window);
                let max_err = ref_s
                    .iter()
                    .zip(&got_b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= 2e-3,
                    "kv={kv} {prec:?} window={window:?} TC vs strict max_err={max_err}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU"]
fn paged_decode_gqa4_d256_dynamic_splits_matches_f32_oracle() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).expect("open cuda:0");
    let _guard = cuda.enter().unwrap();
    let heads = Heads {
        query: 8,
        kv: 2,
        width: 256,
    };
    let seq_len = 523usize;
    let max_blocks = seq_len.div_ceil(BLOCK_TOKENS);
    let q_host = super::tests::det_vec(11, heads.query_width(), 0.7);
    let gate_host = super::tests::det_vec(23, heads.query_width(), 0.5);
    let k_host = super::tests::det_vec(37, seq_len * heads.kv_width(), 0.6);
    let v_host = super::tests::det_vec(53, seq_len * heads.kv_width(), 0.6);
    let bt_host: Vec<u32> = (0..max_blocks as u32).rev().collect();

    let q_dev = cuda.vector(q_host).unwrap();
    let g_dev = cuda.vector(gate_host).unwrap();
    let k_dev = cuda.vector(k_host).unwrap();
    let v_dev = cuda.vector(v_host).unwrap();
    let bt_dev = cuda.allocate(max_blocks, false).unwrap();
    bt_dev.upload_ids(&bt_host).unwrap();
    let seq_ids = cuda.allocate(seq_len, true).unwrap();
    let pos_dev = cuda.allocate(seq_len, false).unwrap();
    pos_dev
        .upload_ids(&(0..seq_len as u32).collect::<Vec<_>>())
        .unwrap();
    let lens_dev = cuda.allocate(1, false).unwrap();
    lens_dev.upload_ids(&[seq_len as u32]).unwrap();
    let mut ref_out = cuda.scratch(heads.query_width()).unwrap();
    let mut ref_partials = cuda.scratch(heads.query * 4 * (heads.width + 2)).unwrap();
    let mut f32_arena = PagedKvArena::allocate(&cuda, max_blocks, heads, KvPrecision::F32).unwrap();
    cuda.run_paged_kv_write(
        &mut f32_arena,
        &k_dev,
        &v_dev,
        &seq_ids,
        &pos_dev,
        &bt_dev,
        max_blocks,
        seq_len,
    )
    .unwrap();
    cuda.run_paged_decode(
        &f32_arena,
        PagedDecodeArgs {
            q: &q_dev,
            gate: Some(&g_dev),
            gate_mode: PagedGateMode::Elementwise,
            partials: &mut ref_partials,
            output: &mut ref_out,
            seq_lens: &lens_dev,
            block_tables: &bt_dev,
            max_blocks,
            batch: 1,
            window: None,
            num_splits: 4,
        },
    )
    .unwrap();
    let mut expected = vec![0.0f32; heads.query_width()];
    ref_out.download_f32(&mut expected).unwrap();

    let mut out_dev = cuda.scratch(heads.query_width()).unwrap();
    for (prec, num_splits, tol) in [
        (KvPrecision::Q8_0, 32usize, 2.5e-2_f32),
        (KvPrecision::Q8_0, 64usize, 2.5e-2_f32),
        (KvPrecision::Q4_0, 64usize, 1.2e-1_f32),
    ] {
        let mut arena = PagedKvArena::allocate(&cuda, max_blocks, heads, prec).unwrap();
        cuda.run_paged_kv_write(
            &mut arena, &k_dev, &v_dev, &seq_ids, &pos_dev, &bt_dev, max_blocks, seq_len,
        )
        .unwrap();
        let mut partials = cuda
            .scratch(heads.query * num_splits * (heads.width + 2))
            .unwrap();
        cuda.run_paged_decode(
            &arena,
            PagedDecodeArgs {
                q: &q_dev,
                gate: Some(&g_dev),
                gate_mode: PagedGateMode::Elementwise,
                partials: &mut partials,
                output: &mut out_dev,
                seq_lens: &lens_dev,
                block_tables: &bt_dev,
                max_blocks,
                batch: 1,
                window: None,
                num_splits,
            },
        )
        .unwrap();
        let mut got = vec![0.0f32; heads.query_width()];
        out_dev.download_f32(&mut got).unwrap();
        let max_err = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < tol,
            "prec={prec:?} splits={num_splits} max_err={max_err} >= {tol}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn paged_gqa_d128_prefill_and_decode_match_f32_oracle() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _guard = cuda.enter().unwrap();
    for (num_q, num_kv) in [(12usize, 2usize), (6, 2)] {
        let heads = Heads {
            query: num_q,
            kv: num_kv,
            width: 128,
        };
        let total_len = 277usize;
        let prefix = 131usize;
        let count = total_len - prefix;
        let max_blocks = total_len.div_ceil(BLOCK_TOKENS);
        let q_host = super::tests::det_vec(17, count * heads.query_width(), 0.7);
        let k_host = super::tests::det_vec(29, total_len * heads.kv_width(), 0.6);
        let v_host = super::tests::det_vec(41, total_len * heads.kv_width(), 0.6);
        let bt_host: Vec<u32> = (0..max_blocks as u32).rev().collect();

        let q_dev = cuda.vector(q_host).unwrap();
        let k_dev = cuda.vector(k_host).unwrap();
        let v_dev = cuda.vector(v_host).unwrap();
        let bt_dev = cuda.allocate(max_blocks, false).unwrap();
        bt_dev.upload_ids(&bt_host).unwrap();
        let seq_ids = cuda.allocate(total_len, true).unwrap();
        let pos_dev = cuda.allocate(total_len, false).unwrap();
        pos_dev
            .upload_ids(&(0..total_len as u32).collect::<Vec<_>>())
            .unwrap();
        let lens_dev = cuda.allocate(1, false).unwrap();
        lens_dev.upload_ids(&[total_len as u32]).unwrap();

        let mut f32_arena =
            PagedKvArena::allocate(&cuda, max_blocks, heads, KvPrecision::F32).unwrap();
        cuda.run_paged_kv_write(
            &mut f32_arena,
            &k_dev,
            &v_dev,
            &seq_ids,
            &pos_dev,
            &bt_dev,
            max_blocks,
            total_len,
        )
        .unwrap();
        let mut ref_pre_dev = cuda.scratch(count * heads.query_width()).unwrap();
        cuda.run_paged_prefill(
            &f32_arena,
            PagedPrefillArgs {
                q: &q_dev,
                gate: None,
                gate_mode: PagedGateMode::None,
                output: &mut ref_pre_dev,
                block_table: &bt_dev,
                start_pos: prefix,
                count,
                window: None,
            },
        )
        .unwrap();
        let mut ref_pre = vec![0.0f32; count * heads.query_width()];
        ref_pre_dev.download_f32(&mut ref_pre).unwrap();

        let last_q = q_dev
            .slice_words((count - 1) * heads.query_width(), heads.query_width())
            .unwrap();
        let mut ref_dec_dev = cuda.scratch(heads.query_width()).unwrap();
        let mut ref_partials = cuda.scratch(heads.query * 4 * (heads.width + 2)).unwrap();
        cuda.run_paged_decode(
            &f32_arena,
            PagedDecodeArgs {
                q: &last_q,
                gate: None,
                gate_mode: PagedGateMode::None,
                partials: &mut ref_partials,
                output: &mut ref_dec_dev,
                seq_lens: &lens_dev,
                block_tables: &bt_dev,
                max_blocks,
                batch: 1,
                window: None,
                num_splits: 4,
            },
        )
        .unwrap();
        let mut ref_dec = vec![0.0f32; heads.query_width()];
        ref_dec_dev.download_f32(&mut ref_dec).unwrap();

        for (prec, pre_tol, dec_tol) in [
            (KvPrecision::F16, 4e-3_f32, 4e-3_f32),
            (KvPrecision::Q8_0, 2e-2_f32, 2e-2_f32),
            (KvPrecision::Q4_0, 1.2e-1_f32, 1.2e-1_f32),
        ] {
            let mut arena = PagedKvArena::allocate(&cuda, max_blocks, heads, prec).unwrap();
            cuda.run_paged_kv_write(
                &mut arena, &k_dev, &v_dev, &seq_ids, &pos_dev, &bt_dev, max_blocks, total_len,
            )
            .unwrap();
            let mut got_pre_dev = cuda.scratch(count * heads.query_width()).unwrap();
            cuda.run_paged_prefill(
                &arena,
                PagedPrefillArgs {
                    q: &q_dev,
                    gate: None,
                    gate_mode: PagedGateMode::None,
                    output: &mut got_pre_dev,
                    block_table: &bt_dev,
                    start_pos: prefix,
                    count,
                    window: None,
                },
            )
            .unwrap();
            let mut got_pre = vec![0.0f32; count * heads.query_width()];
            got_pre_dev.download_f32(&mut got_pre).unwrap();
            let pre_err = got_pre
                .iter()
                .zip(&ref_pre)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                pre_err < pre_tol,
                "d128 prefill {num_q}/{num_kv} {prec:?} err={pre_err} >= {pre_tol}"
            );

            let mut got_dec_dev = cuda.scratch(heads.query_width()).unwrap();
            let mut partials = cuda.scratch(heads.query * 16 * (heads.width + 2)).unwrap();
            cuda.run_paged_decode(
                &arena,
                PagedDecodeArgs {
                    q: &last_q,
                    gate: None,
                    gate_mode: PagedGateMode::None,
                    partials: &mut partials,
                    output: &mut got_dec_dev,
                    seq_lens: &lens_dev,
                    block_tables: &bt_dev,
                    max_blocks,
                    batch: 1,
                    window: None,
                    num_splits: 16,
                },
            )
            .unwrap();
            let mut got_dec = vec![0.0f32; heads.query_width()];
            got_dec_dev.download_f32(&mut got_dec).unwrap();
            let dec_err = got_dec
                .iter()
                .zip(&ref_dec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                dec_err < dec_tol,
                "d128 decode {num_q}/{num_kv} {prec:?} err={dec_err} >= {dec_tol}"
            );
        }
    }
}
