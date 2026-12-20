//! CUDA vs CPU scalar parity tests for Q4_0/F32 paged KV caches, block-compressed
//! sparse attention indexer (compress K, score Q, exact radix top-K), and
//! selected-row causal gated GQA.

use super::{close, download, gpu, values};
use crate::{
    cpu::attention::sparse_indexer::{
        CpuSparseIndexerState, SparseIndexConfig, attend_selected_gated, dequantize_q4_0_group,
        quantize_q4_0_group,
    },
    cuda::attention::{
        paged::{PagedDecodeArgs, PagedGateMode, PagedKvArena},
        sparse_indexer::{CudaSparseIndexerCache, PagedSparseAttnArgs, SparseSelectScratch},
    },
    ops::{Heads, Ops},
    runtime::kv::{BLOCK_TOKENS, KvPrecision},
};

fn download_u32(buf: &crate::cuda::device::buffer::Buffer, len: usize) -> Vec<u32> {
    let mut raw = vec![0.0_f32; len];
    buf.download_f32(&mut raw).unwrap();
    raw.into_iter().map(f32::to_bits).collect()
}

#[test]
#[ignore = "requires a CUDA device"]
fn paged_kv_f32_and_q4_decode_match_cpu_oracle() {
    let d = gpu();
    let _guard = d.enter().unwrap();

    let heads = Heads {
        query: 8,
        kv: 2,
        width: 128,
    };
    let seq_lens = [19_usize, 37];
    let batch = seq_lens.len();
    let max_blocks = 4_usize;
    let num_blocks = 12_usize;
    let block_tables: Vec<u32> = vec![
        5, 1, 9, 0, // seq 0
        3, 11, 2, 7, // seq 1
    ];
    let bt_dev = d.allocate(block_tables.len(), false).unwrap();
    bt_dev.upload_ids(&block_tables).unwrap();

    let mut ks_host = Vec::new();
    let mut vs_host = Vec::new();
    let mut qs_host = Vec::new();
    let mut gates_host = Vec::new();
    for (b, &len) in seq_lens.iter().enumerate() {
        ks_host.push(values(len * heads.kv_width(), 10 + b * 7));
        vs_host.push(values(len * heads.kv_width(), 30 + b * 11));
        qs_host.extend_from_slice(&values(heads.query_width(), 50 + b * 13));
        gates_host.extend_from_slice(&values(heads.query_width(), 70 + b * 17));
    }

    let q_dev = d.vector(qs_host.clone()).unwrap();
    let gate_dev = d.vector(gates_host.clone()).unwrap();
    let lens_u32: Vec<u32> = seq_lens.iter().map(|&x| x as u32).collect();
    let lens_dev = d.allocate(batch, false).unwrap();
    lens_dev.upload_ids(&lens_u32).unwrap();
    let mut partials = d
        .scratch(batch * heads.query * 4 * (heads.width + 2))
        .unwrap();
    let mut out_dev = d.scratch(batch * heads.query_width()).unwrap();

    for (precision, quantize_ref, tol) in [
        (KvPrecision::F32, false, 2e-5_f32),
        (KvPrecision::Q4_0, true, 1e-4_f32),
    ] {
        let mut arena = PagedKvArena::allocate(&d, num_blocks, heads, precision).unwrap();
        for (b, &len) in seq_lens.iter().enumerate() {
            let k_dev = d.vector(ks_host[b].clone()).unwrap();
            let v_dev = d.vector(vs_host[b].clone()).unwrap();
            let s_ids = vec![b as u32; len];
            let pos: Vec<u32> = (0..len as u32).collect();
            let s_dev = d.allocate(len, false).unwrap();
            let p_dev = d.allocate(len, false).unwrap();
            s_dev.upload_ids(&s_ids).unwrap();
            p_dev.upload_ids(&pos).unwrap();
            d.run_paged_kv_write(
                &mut arena, &k_dev, &v_dev, &s_dev, &p_dev, &bt_dev, max_blocks, len,
            )
            .unwrap();
        }
        d.run_paged_decode(
            &arena,
            PagedDecodeArgs {
                q: &q_dev,
                gate: Some(&gate_dev),
                gate_mode: PagedGateMode::Elementwise,
                partials: &mut partials,
                output: &mut out_dev,
                seq_lens: &lens_dev,
                block_tables: &bt_dev,
                max_blocks,
                batch,
                window: None,
                num_splits: 4,
            },
        )
        .unwrap();

        let actual = download(&out_dev, batch * heads.query_width());
        let mut expected = vec![0.0_f32; batch * heads.query_width()];
        for (b, &len) in seq_lens.iter().enumerate() {
            let mut k_ref = ks_host[b].clone();
            let mut v_ref = vs_host[b].clone();
            if quantize_ref {
                for slice in [&mut k_ref, &mut v_ref] {
                    for chunk in slice.chunks_exact_mut(32) {
                        let arr: [f32; 32] = chunk.try_into().unwrap();
                        let mut packed = [0_u8; 16];
                        let sc = quantize_q4_0_group(&arr, &mut packed);
                        let mut deq = [0.0_f32; 32];
                        dequantize_q4_0_group(&packed, sc, &mut deq);
                        chunk.copy_from_slice(&deq);
                    }
                }
            }
            let all_blocks: Vec<u32> = (0..(len / 4) as u32).collect();
            attend_selected_gated(
                heads,
                &qs_host[b * heads.query_width()..(b + 1) * heads.query_width()],
                Some(&gates_host[b * heads.query_width()..(b + 1) * heads.query_width()]),
                &k_ref,
                &v_ref,
                len - 1,
                4,
                &all_blocks,
                &mut expected[b * heads.query_width()..(b + 1) * heads.query_width()],
            );
        }
        close(&actual, &expected, tol);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn sparse_indexer_and_selected_attention_match_cpu_scalar() {
    let d = gpu();
    let _guard = d.enter().unwrap();

    let cfg = SparseIndexConfig {
        num_q_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        compress_ratio: 4,
        top_k_tokens: 32, // top_blocks = 8 -> exercises dense (<=32) and sparse (>32)
    };
    let top_blocks = cfg.top_blocks();
    let total_tokens = 130_usize; // 32 complete blocks + 2 tail tokens
    let max_tokens = 160_usize;
    let eps = 1e-6_f32;

    let freqs: Vec<f32> = (0..cfg.rotary_dim / 2)
        .map(|i| 10_000_000.0_f32.powf(-(2.0 * i as f32) / cfg.rotary_dim as f32))
        .collect();
    let k_norm: Vec<f32> = values(cfg.head_dim, 3)
        .into_iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let q_norm: Vec<f32> = values(cfg.head_dim, 5)
        .into_iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let raw_k = values(total_tokens * cfg.head_dim, 7);

    let gpu_freqs = d.vector(freqs.clone()).unwrap();
    let gpu_knorm = d.vector(k_norm.clone()).unwrap();
    let gpu_qnorm = d.vector(q_norm.clone()).unwrap();

    // Incremental append across irregular chunk sizes + snapshot/restore check
    let mut cpu_idx = CpuSparseIndexerState::new(cfg, max_tokens).unwrap();
    let mut gpu_idx = CudaSparseIndexerCache::allocate(&d, cfg, max_tokens).unwrap();
    let mut gpu_snap = CudaSparseIndexerCache::alloc_snapshot(&d, cfg).unwrap();
    let mut cur = 0;
    for chunk in [3, 5, 2, 17, 41, 62] {
        let cpu_snap = cpu_idx.snapshot();
        gpu_idx.snapshot_into(&mut gpu_snap).unwrap();
        let k_slice = &raw_k[cur * cfg.head_dim..(cur + chunk) * cfg.head_dim];
        let gpu_k = d.vector(k_slice.to_vec()).unwrap();

        cpu_idx
            .append_keys(k_slice, &k_norm, &freqs, chunk, eps)
            .unwrap();
        d.sparse_index_append_k(&mut gpu_idx, &gpu_k, &gpu_knorm, &gpu_freqs, chunk, eps)
            .unwrap();

        // Rollback and replay
        cpu_idx.restore(&cpu_snap).unwrap();
        gpu_idx.restore(&gpu_snap).unwrap();
        cpu_idx
            .append_keys(k_slice, &k_norm, &freqs, chunk, eps)
            .unwrap();
        d.sparse_index_append_k(&mut gpu_idx, &gpu_k, &gpu_knorm, &gpu_freqs, chunk, eps)
            .unwrap();
        cur += chunk;
    }
    assert_eq!(cur, total_tokens);
    let complete_blocks = total_tokens / cfg.compress_ratio;
    let gpu_comp_k = download(&gpu_idx.comp_k, complete_blocks * cfg.head_dim);
    close(&gpu_comp_k, &cpu_idx.comp_k, 1e-5);

    // Select blocks for 4 query tokens at the end (start_pos = 126..130, sparse regime)
    // and also test a tie-heavy zero query row!
    let q_count = 4_usize;
    let start_pos = total_tokens - q_count;
    let mut raw_q = values(q_count * cfg.num_q_heads * cfg.head_dim, 13);
    // Make token 2 all-zero to test deterministic tie-breaking on equal scores!
    let q_stride = cfg.num_q_heads * cfg.head_dim;
    raw_q[2 * q_stride..3 * q_stride].fill(0.0);
    let gpu_q_raw = d.vector(raw_q.clone()).unwrap();

    let mut q_prepped = d.scratch(q_count * q_stride).unwrap();
    let score_stride = complete_blocks;
    let mut scores = d.scratch(q_count * score_stride).unwrap();
    let mut sel_blocks = d.allocate(q_count * top_blocks, false).unwrap();
    let mut sel_counts = d.allocate(q_count, false).unwrap();
    d.sparse_index_select_blocks(
        &gpu_idx,
        &gpu_q_raw,
        &gpu_qnorm,
        &gpu_freqs,
        start_pos,
        q_count,
        eps,
        SparseSelectScratch {
            q_prepped: &mut q_prepped,
            scores: &mut scores,
            selected_blocks: &mut sel_blocks,
            selected_counts: &mut sel_counts,
            score_stride,
        },
    )
    .unwrap();

    let gpu_sel_blocks = download_u32(&sel_blocks, q_count * top_blocks);
    let gpu_sel_counts = download_u32(&sel_counts, q_count);
    let mut cpu_selected = Vec::new();
    for t in 0..q_count {
        let expected_blocks = cpu_idx
            .select_blocks(
                &raw_q[t * q_stride..(t + 1) * q_stride],
                &q_norm,
                &freqs,
                start_pos + t,
                eps,
            )
            .unwrap();
        assert_eq!(gpu_sel_counts[t] as usize, expected_blocks.len());
        let actual_row = &gpu_sel_blocks[t * top_blocks..t * top_blocks + expected_blocks.len()];
        assert_eq!(
            actual_row,
            expected_blocks.as_slice(),
            "query {t} block mismatch"
        );
        cpu_selected.push(expected_blocks);
    }

    // Selected-row causal gated GQA over F32, F16, and Q4_0 paged KV
    let attn_heads = Heads {
        query: 16,
        kv: 2,
        width: 256,
    };
    let num_blocks = total_tokens.div_ceil(BLOCK_TOKENS);
    let block_table: Vec<u32> = (0..num_blocks as u32).rev().collect(); // scrambled physical order
    let bt_dev = d.allocate(num_blocks, false).unwrap();
    bt_dev.upload_ids(&block_table).unwrap();

    let kv_keys = values(total_tokens * attn_heads.kv_width(), 21);
    let kv_vals = values(total_tokens * attn_heads.kv_width(), 29);
    let attn_q = values(q_count * attn_heads.query_width(), 31);
    let attn_gate = values(q_count * attn_heads.query_width(), 37);

    let gpu_aq = d.vector(attn_q.clone()).unwrap();
    let gpu_agate = d.vector(attn_gate.clone()).unwrap();
    let mut gpu_out = d.scratch(q_count * attn_heads.query_width()).unwrap();

    let seq_ids = vec![0_u32; total_tokens];
    let positions: Vec<u32> = (0..total_tokens as u32).collect();
    let s_dev = d.allocate(total_tokens, false).unwrap();
    let p_dev = d.allocate(total_tokens, false).unwrap();
    s_dev.upload_ids(&seq_ids).unwrap();
    p_dev.upload_ids(&positions).unwrap();
    let gpu_kv_k = d.vector(kv_keys.clone()).unwrap();
    let gpu_kv_v = d.vector(kv_vals.clone()).unwrap();

    for (precision, tol) in [
        (KvPrecision::F32, 2e-5_f32),
        (KvPrecision::F16, 4e-3_f32),
        (KvPrecision::Q4_0, 0.12_f32),
    ] {
        let mut arena = PagedKvArena::allocate(&d, num_blocks, attn_heads, precision).unwrap();
        d.run_paged_kv_write(
            &mut arena,
            &gpu_kv_k,
            &gpu_kv_v,
            &s_dev,
            &p_dev,
            &bt_dev,
            num_blocks,
            total_tokens,
        )
        .unwrap();
        d.run_paged_sparse_attention(
            &arena,
            PagedSparseAttnArgs {
                q: &gpu_aq,
                gate: Some(&gpu_agate),
                output: &mut gpu_out,
                block_table: &bt_dev,
                selected_blocks: &sel_blocks,
                selected_counts: &sel_counts,
                start_pos,
                count: q_count,
                top_blocks,
                compress_ratio: cfg.compress_ratio,
                split_partials: None,
            },
        )
        .unwrap();

        let actual = download(&gpu_out, q_count * attn_heads.query_width());
        let mut expected = vec![0.0_f32; q_count * attn_heads.query_width()];
        for (t, sel) in cpu_selected.iter().enumerate() {
            attend_selected_gated(
                attn_heads,
                &attn_q[t * attn_heads.query_width()..(t + 1) * attn_heads.query_width()],
                Some(&attn_gate[t * attn_heads.query_width()..(t + 1) * attn_heads.query_width()]),
                &kv_keys,
                &kv_vals,
                start_pos + t,
                cfg.compress_ratio,
                sel,
                &mut expected[t * attn_heads.query_width()..(t + 1) * attn_heads.query_width()],
            );
        }
        close(&actual, &expected, tol);

        // Verify split-K Q4_0 sparse attention matches single-CTA Q4_0 to 1e-5.
        if precision == KvPrecision::Q4_0 {
            let mut partials = d
                .scratch(attn_heads.query * 8 * (attn_heads.width + 2))
                .unwrap();
            let mut out_single = d.scratch(attn_heads.query_width()).unwrap();
            let mut out_split = d.scratch(attn_heads.query_width()).unwrap();
            let q1 = d
                .vector(attn_q[..attn_heads.query_width()].to_vec())
                .unwrap();
            let g1 = d
                .vector(attn_gate[..attn_heads.query_width()].to_vec())
                .unwrap();
            let pos1 = total_tokens - 1;
            d.run_paged_sparse_attention(
                &arena,
                PagedSparseAttnArgs {
                    q: &q1,
                    gate: Some(&g1),
                    output: &mut out_single,
                    block_table: &bt_dev,
                    selected_blocks: &sel_blocks,
                    selected_counts: &sel_counts,
                    start_pos: pos1,
                    count: 1,
                    top_blocks,
                    compress_ratio: cfg.compress_ratio,
                    split_partials: None,
                },
            )
            .unwrap();
            d.run_paged_sparse_attention(
                &arena,
                PagedSparseAttnArgs {
                    q: &q1,
                    gate: Some(&g1),
                    output: &mut out_split,
                    block_table: &bt_dev,
                    selected_blocks: &sel_blocks,
                    selected_counts: &sel_counts,
                    start_pos: pos1,
                    count: 1,
                    top_blocks,
                    compress_ratio: cfg.compress_ratio,
                    split_partials: Some(&mut partials),
                },
            )
            .unwrap();
            close(
                &download(&out_split, attn_heads.query_width()),
                &download(&out_single, attn_heads.query_width()),
                1e-5,
            );
        }
    }
}

#[test]
#[ignore = "requires a native CUDA device"]
fn sparse_q4_131k_boundary_runs_cleanly_with_ties_and_split_k() {
    let d = super::Cuda::open(0, crate::CudaCompute::Balanced).unwrap();
    let _g = d.enter().unwrap();
    let context = 131_072_usize;
    let cfg = SparseIndexConfig {
        num_q_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        compress_ratio: 4,
        top_k_tokens: 2048,
    };
    let heads = Heads {
        query: 16,
        kv: 2,
        width: 256,
    };
    let num_blocks = context / BLOCK_TOKENS;
    let arena = PagedKvArena::allocate(&d, num_blocks, heads, KvPrecision::Q4_0).unwrap();
    let bt_dev = d.allocate(num_blocks, false).unwrap();
    let bt_host: Vec<u32> = (0..num_blocks as u32).collect();
    bt_dev.upload_ids(&bt_host).unwrap();

    let mut idx_cache = CudaSparseIndexerCache::allocate(&d, cfg, context).unwrap();
    let max_complete = context / cfg.compress_ratio;
    let comp_host: Vec<u32> = (0..(max_complete * cfg.head_dim) / 2)
        .map(|i| {
            let a = (((i * 2 * 37 + 13) % 101) as f32 - 50.0) * 0.02;
            let b = ((((i * 2 + 1) * 37 + 13) % 101) as f32 - 50.0) * 0.02;
            u32::from(crate::cpu::attention::sparse_indexer::f32_to_f16(a))
                | (u32::from(crate::cpu::attention::sparse_indexer::f32_to_f16(b)) << 16)
        })
        .collect();
    idx_cache.comp_k.upload_ids(&comp_host).unwrap();
    idx_cache.len = context;

    let (count, start_pos, top_blocks) = (256_usize, context - 256, cfg.top_blocks());
    let q_raw_host: Vec<f32> = (0..count * cfg.num_q_heads * cfg.head_dim)
        .map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let q_raw = d.vector(q_raw_host).unwrap();
    let q_norm = d.vector(vec![1.0_f32; cfg.head_dim]).unwrap();
    let freqs = d.vector(vec![0.01_f32; cfg.rotary_dim / 2]).unwrap();
    let mut q_prepped = d.scratch(count * cfg.num_q_heads * cfg.head_dim).unwrap();
    let mut scores = d.scratch(count * max_complete).unwrap();
    let mut sel_blocks = d.allocate(count * top_blocks, false).unwrap();
    let mut sel_counts = d.allocate(count, false).unwrap();
    d.sparse_index_select_blocks(
        &idx_cache,
        &q_raw,
        &q_norm,
        &freqs,
        start_pos,
        count,
        1e-6,
        SparseSelectScratch {
            q_prepped: &mut q_prepped,
            scores: &mut scores,
            selected_blocks: &mut sel_blocks,
            selected_counts: &mut sel_counts,
            score_stride: max_complete,
        },
    )
    .unwrap();
    d.synchronize().unwrap();
    let mut got_blocks = vec![0_u32; count * top_blocks];
    sel_blocks.download_ids(&mut got_blocks).unwrap();
    assert!(got_blocks.iter().all(|&b| (b as usize) < max_complete));

    let q_attn = d.scratch(count * heads.query_width()).unwrap();
    q_attn.clear().unwrap();
    let mut out = d.scratch(count * heads.query_width()).unwrap();
    let mut partials = d.scratch(heads.query * 8 * (heads.width + 2)).unwrap();
    for (sp, cnt, part) in [
        (start_pos, count, None),
        (context - 1, 1, Some(&mut partials)),
    ] {
        d.run_paged_sparse_attention(
            &arena,
            PagedSparseAttnArgs {
                q: &q_attn,
                gate: None,
                output: &mut out,
                block_table: &bt_dev,
                selected_blocks: &sel_blocks,
                selected_counts: &sel_counts,
                start_pos: sp,
                count: cnt,
                top_blocks,
                compress_ratio: cfg.compress_ratio,
                split_partials: part,
            },
        )
        .unwrap();
    }
    d.synchronize().unwrap();
}
