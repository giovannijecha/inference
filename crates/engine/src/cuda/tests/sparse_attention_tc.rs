//! Balanced F16 Tensor-Core parity tests for block-compressed sparse indexer
//! (`sparse_index_compress_k_f16`, `sparse_index_score_q_tc`, `sparse_index_score_q_f16`)
//! and GQA-8 Tensor-Core Q4_0 sparse attention (`paged_sparse_attn_q4_gqa8`).

use super::{Cuda, close, download, values};
use crate::{
    CudaCompute,
    cpu::attention::sparse_indexer::SparseIndexConfig,
    cuda::attention::{
        paged::PagedKvArena,
        sparse_indexer::{CudaSparseIndexerCache, PagedSparseAttnArgs, SparseSelectScratch},
    },
    ops::{Heads, Ops},
    runtime::kv::{BLOCK_TOKENS, KvPrecision},
};

#[test]
#[ignore = "requires a CUDA device"]
fn sparse_indexer_f16_tc_and_gqa8_q4_match_f32_strict() {
    let d_strict = Cuda::open(0, CudaCompute::F32).expect("strict CUDA");
    let d_bal = Cuda::open(0, CudaCompute::Balanced).expect("balanced CUDA");

    let cfg = SparseIndexConfig {
        num_q_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        compress_ratio: 4,
        top_k_tokens: 32, // top_blocks = 8
    };
    let top_blocks = cfg.top_blocks();
    // 97 complete blocks + 3 tail = 391 tokens (non-multiple of 64 blocks!)
    let total_tokens = 391_usize;
    let complete_blocks = total_tokens / cfg.compress_ratio;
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

    // 80 queries (non-multiple of 64) for TC prefill + 3 queries for F16 decode path.
    let q_count_tc = 80_usize;
    let start_tc = total_tokens - q_count_tc;
    let q_raw_tc = values(q_count_tc * cfg.num_q_heads * cfg.head_dim, 17);

    let q_count_dec = 3_usize;
    let start_dec = total_tokens - q_count_dec;
    let q_raw_dec = values(q_count_dec * cfg.num_q_heads * cfg.head_dim, 23);

    // 1. Strict F32 reference scores and selected blocks.
    let (ref_scores_tc, ref_scores_dec, ref_blocks_tc) = {
        let _g = d_strict.enter().unwrap();
        let gf = d_strict.vector(freqs.clone()).unwrap();
        let gkn = d_strict.vector(k_norm.clone()).unwrap();
        let gqn = d_strict.vector(q_norm.clone()).unwrap();
        let gk = d_strict.vector(raw_k.clone()).unwrap();
        let mut idx = CudaSparseIndexerCache::allocate(&d_strict, cfg, total_tokens).unwrap();
        assert!(!idx.comp_k_f16);
        d_strict
            .sparse_index_append_k(&mut idx, &gk, &gkn, &gf, total_tokens, eps)
            .unwrap();

        let gq_tc = d_strict.vector(q_raw_tc.clone()).unwrap();
        let mut qp = d_strict
            .scratch(q_count_tc * cfg.num_q_heads * cfg.head_dim)
            .unwrap();
        let mut sc = d_strict.scratch(q_count_tc * complete_blocks).unwrap();
        sc.clear().unwrap();
        let mut sb = d_strict.allocate(q_count_tc * top_blocks, false).unwrap();
        let mut sct = d_strict.allocate(q_count_tc, false).unwrap();
        d_strict
            .sparse_index_select_blocks(
                &idx,
                &gq_tc,
                &gqn,
                &gf,
                start_tc,
                q_count_tc,
                eps,
                SparseSelectScratch {
                    q_prepped: &mut qp,
                    scores: &mut sc,
                    selected_blocks: &mut sb,
                    selected_counts: &mut sct,
                    score_stride: complete_blocks,
                },
            )
            .unwrap();
        let ref_sc_tc = download(&sc, q_count_tc * complete_blocks);
        let mut ref_blk_tc = vec![0_u32; q_count_tc * top_blocks];
        sb.download_ids(&mut ref_blk_tc).unwrap();

        let gq_dec = d_strict.vector(q_raw_dec.clone()).unwrap();
        sc.clear().unwrap();
        d_strict
            .sparse_index_select_blocks(
                &idx,
                &gq_dec,
                &gqn,
                &gf,
                start_dec,
                q_count_dec,
                eps,
                SparseSelectScratch {
                    q_prepped: &mut qp,
                    scores: &mut sc,
                    selected_blocks: &mut sb,
                    selected_counts: &mut sct,
                    score_stride: complete_blocks,
                },
            )
            .unwrap();
        let ref_sc_dec = download(&sc, q_count_dec * complete_blocks);
        (ref_sc_tc, ref_sc_dec, ref_blk_tc)
    };

    // 2. Balanced F16 compressed indexer + TC prefill scorer + F16 decode scorer.
    {
        let _g = d_bal.enter().unwrap();
        let gf = d_bal.vector(freqs.clone()).unwrap();
        let gkn = d_bal.vector(k_norm.clone()).unwrap();
        let gqn = d_bal.vector(q_norm.clone()).unwrap();
        let gk = d_bal.vector(raw_k.clone()).unwrap();
        let mut idx = CudaSparseIndexerCache::allocate(&d_bal, cfg, total_tokens).unwrap();
        assert!(idx.comp_k_f16);
        d_bal
            .sparse_index_append_k(&mut idx, &gk, &gkn, &gf, total_tokens, eps)
            .unwrap();

        let gq_tc = d_bal.vector(q_raw_tc.clone()).unwrap();
        let mut qp = d_bal
            .scratch(q_count_tc * cfg.num_q_heads * cfg.head_dim)
            .unwrap();
        let mut sc = d_bal.scratch(q_count_tc * complete_blocks).unwrap();
        sc.clear().unwrap();
        let mut sb = d_bal.allocate(q_count_tc * top_blocks, false).unwrap();
        let mut sct = d_bal.allocate(q_count_tc, false).unwrap();
        d_bal
            .sparse_index_select_blocks(
                &idx,
                &gq_tc,
                &gqn,
                &gf,
                start_tc,
                q_count_tc,
                eps,
                SparseSelectScratch {
                    q_prepped: &mut qp,
                    scores: &mut sc,
                    selected_blocks: &mut sb,
                    selected_counts: &mut sct,
                    score_stride: complete_blocks,
                },
            )
            .unwrap();
        let got_sc_tc = download(&sc, q_count_tc * complete_blocks);
        // Compare all valid causal entries within F16 precision.
        let mut max_diff = 0.0_f32;
        for t in 0..q_count_tc {
            let cb = (start_tc + t + 1) / cfg.compress_ratio;
            for g in 0..cb {
                let a = got_sc_tc[t * complete_blocks + g];
                let b = ref_scores_tc[t * complete_blocks + g];
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(
            max_diff <= 1.5e-2,
            "sparse_index_score_q_tc max_diff {max_diff} exceeds F16 tolerance"
        );

        let gq_dec = d_bal.vector(q_raw_dec.clone()).unwrap();
        sc.clear().unwrap();
        d_bal
            .sparse_index_select_blocks(
                &idx,
                &gq_dec,
                &gqn,
                &gf,
                start_dec,
                q_count_dec,
                eps,
                SparseSelectScratch {
                    q_prepped: &mut qp,
                    scores: &mut sc,
                    selected_blocks: &mut sb,
                    selected_counts: &mut sct,
                    score_stride: complete_blocks,
                },
            )
            .unwrap();
        let got_sc_dec = download(&sc, q_count_dec * complete_blocks);
        for t in 0..q_count_dec {
            let cb = (start_dec + t + 1) / cfg.compress_ratio;
            for g in 0..cb {
                let a = got_sc_dec[t * complete_blocks + g];
                let b = ref_scores_dec[t * complete_blocks + g];
                assert!(
                    (a - b).abs() <= 1.5e-2,
                    "sparse_index_score_q_f16 ({t},{g}): {a} vs {b}"
                );
            }
        }
    }

    // 3. Compare `paged_sparse_attn_q4_gqa8` (balanced, count=20) vs `paged_sparse_attn_q4` (strict).
    let heads = Heads {
        query: 16,
        kv: 2,
        width: 256,
    };
    let attn_count = 20_usize;
    let attn_start = total_tokens - attn_count;
    let num_blocks = total_tokens.div_ceil(BLOCK_TOKENS);
    let block_table: Vec<u32> = (0..num_blocks as u32).rev().collect();
    let kv_k = values(total_tokens * heads.kv_width(), 31);
    let kv_v = values(total_tokens * heads.kv_width(), 37);
    let q_host = values(attn_count * heads.query_width(), 41);
    let gate_host = values(attn_count * heads.query_width(), 43);
    let sel_slice = &ref_blocks_tc[(q_count_tc - attn_count) * top_blocks..];
    let sel_counts_host = vec![top_blocks as u32; attn_count];

    for with_gate in [false, true] {
        let run_attn = |dev: &Cuda| -> Vec<f32> {
            let _g = dev.enter().unwrap();
            let bt = dev.allocate(num_blocks, false).unwrap();
            bt.upload_ids(&block_table).unwrap();
            let mut arena =
                PagedKvArena::allocate(dev, num_blocks, heads, KvPrecision::Q4_0).unwrap();
            let seq = dev.allocate(total_tokens, true).unwrap();
            let pos = dev.allocate(total_tokens, false).unwrap();
            let pos_host: Vec<u32> = (0..total_tokens as u32).collect();
            pos.upload_ids(&pos_host).unwrap();
            let gk = dev.vector(kv_k.clone()).unwrap();
            let gv = dev.vector(kv_v.clone()).unwrap();
            dev.run_paged_kv_write(
                &mut arena,
                &gk,
                &gv,
                &seq,
                &pos,
                &bt,
                num_blocks,
                total_tokens,
            )
            .unwrap();

            let gq = dev.vector(q_host.clone()).unwrap();
            let ggate = dev.vector(gate_host.clone()).unwrap();
            let sb = dev.allocate(sel_slice.len(), false).unwrap();
            sb.upload_ids(sel_slice).unwrap();
            let sct = dev.allocate(attn_count, false).unwrap();
            sct.upload_ids(&sel_counts_host).unwrap();
            let mut out = dev.scratch(attn_count * heads.query_width()).unwrap();
            dev.run_paged_sparse_attention(
                &arena,
                PagedSparseAttnArgs {
                    q: &gq,
                    gate: with_gate.then_some(&ggate),
                    output: &mut out,
                    block_table: &bt,
                    selected_blocks: &sb,
                    selected_counts: &sct,
                    start_pos: attn_start,
                    count: attn_count,
                    top_blocks,
                    compress_ratio: cfg.compress_ratio,
                    split_partials: None,
                },
            )
            .unwrap();
            download(&out, attn_count * heads.query_width())
        };
        let strict_out = run_attn(&d_strict);
        let bal_out = run_attn(&d_bal);
        close(&bal_out, &strict_out, 1e-5);
    }

    // 4. Also test start_pos=0, count=40, compress_ratio=16, top_blocks=128 (exact sparse MoE shape!).
    let q4_cfg = SparseIndexConfig {
        num_q_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        compress_ratio: 16,
        top_k_tokens: 2048,
    };
    let q4_cnt = 40_usize;
    let q4_tb = q4_cfg.top_blocks();
    let q4_nb = q4_cnt.div_ceil(BLOCK_TOKENS);
    let q4_bt: Vec<u32> = (0..q4_nb as u32).collect();
    let q4_k = values(q4_cnt * heads.kv_width(), 51);
    let q4_v = values(q4_cnt * heads.kv_width(), 53);
    let q4_q = values(q4_cnt * heads.query_width(), 59);
    let q4_g = values(q4_cnt * heads.query_width(), 61);
    let mut q4_sel = vec![0_u32; q4_cnt * q4_tb];
    let mut q4_sc = vec![0_u32; q4_cnt];
    for t in 0..q4_cnt {
        let cb = (t + 1) / q4_cfg.compress_ratio;
        q4_sc[t] = cb as u32;
        for b in 0..cb {
            q4_sel[t * q4_tb + b] = b as u32;
        }
    }
    let run_q4 = |dev: &Cuda| -> Vec<f32> {
        let _g = dev.enter().unwrap();
        let bt = dev.allocate(q4_nb, false).unwrap();
        bt.upload_ids(&q4_bt).unwrap();
        let mut arena = PagedKvArena::allocate(dev, q4_nb, heads, KvPrecision::Q4_0).unwrap();
        let seq = dev.allocate(q4_cnt, true).unwrap();
        let pos = dev.allocate(q4_cnt, false).unwrap();
        let pos_host: Vec<u32> = (0..q4_cnt as u32).collect();
        pos.upload_ids(&pos_host).unwrap();
        let gk = dev.vector(q4_k.clone()).unwrap();
        let gv = dev.vector(q4_v.clone()).unwrap();
        dev.run_paged_kv_write(&mut arena, &gk, &gv, &seq, &pos, &bt, q4_nb, q4_cnt)
            .unwrap();
        let gq = dev.vector(q4_q.clone()).unwrap();
        let gg = dev.vector(q4_g.clone()).unwrap();
        let sb = dev.allocate(q4_sel.len(), false).unwrap();
        sb.upload_ids(&q4_sel).unwrap();
        let sct = dev.allocate(q4_cnt, false).unwrap();
        sct.upload_ids(&q4_sc).unwrap();
        let mut out = dev.scratch(q4_cnt * heads.query_width()).unwrap();
        dev.run_paged_sparse_attention(
            &arena,
            PagedSparseAttnArgs {
                q: &gq,
                gate: Some(&gg),
                output: &mut out,
                block_table: &bt,
                selected_blocks: &sb,
                selected_counts: &sct,
                start_pos: 0,
                count: q4_cnt,
                top_blocks: q4_tb,
                compress_ratio: q4_cfg.compress_ratio,
                split_partials: None,
            },
        )
        .unwrap();
        download(&out, q4_cnt * heads.query_width())
    };
    close(&run_q4(&d_bal), &run_q4(&d_strict), 1e-5);

    // 5. Verify split-K GQA-4 Q4_0 sparse decode & MTP verify (`count = 1` & `count = 3`,
    // `start_pos >= 128`) match strict `paged_sparse_attn_q4` within 1e-5.
    for test_cnt in [1_usize, 3_usize] {
        let start = total_tokens - test_cnt;
        let q_h = values(test_cnt * heads.query_width(), 71 + test_cnt);
        let g_h = values(test_cnt * heads.query_width(), 79 + test_cnt);
        let mut sb_h = vec![0_u32; test_cnt * top_blocks];
        let mut sc_h = vec![0_u32; test_cnt];
        for t in 0..test_cnt {
            sc_h[t] = top_blocks as u32;
            for b in 0..top_blocks {
                sb_h[t * top_blocks + b] = ((b * 9 + t * 5) % complete_blocks) as u32;
            }
        }
        let run_split = |dev: &Cuda| -> Vec<f32> {
            let _g = dev.enter().unwrap();
            let bt = dev.allocate(num_blocks, false).unwrap();
            bt.upload_ids(&block_table).unwrap();
            let mut arena =
                PagedKvArena::allocate(dev, num_blocks, heads, KvPrecision::Q4_0).unwrap();
            let seq = dev.allocate(total_tokens, true).unwrap();
            let pos = dev.allocate(total_tokens, false).unwrap();
            let pos_host: Vec<u32> = (0..total_tokens as u32).collect();
            pos.upload_ids(&pos_host).unwrap();
            let gk = dev.vector(kv_k.clone()).unwrap();
            let gv = dev.vector(kv_v.clone()).unwrap();
            dev.run_paged_kv_write(
                &mut arena,
                &gk,
                &gv,
                &seq,
                &pos,
                &bt,
                num_blocks,
                total_tokens,
            )
            .unwrap();
            let gq = dev.vector(q_h.clone()).unwrap();
            let gg = dev.vector(g_h.clone()).unwrap();
            let sb = dev.allocate(sb_h.len(), false).unwrap();
            sb.upload_ids(&sb_h).unwrap();
            let sct = dev.allocate(test_cnt, false).unwrap();
            sct.upload_ids(&sc_h).unwrap();
            let mut partials = dev
                .scratch(4 * heads.query * 8 * (heads.width + 2))
                .unwrap();
            let mut out = dev.scratch(test_cnt * heads.query_width()).unwrap();
            dev.run_paged_sparse_attention(
                &arena,
                PagedSparseAttnArgs {
                    q: &gq,
                    gate: Some(&gg),
                    output: &mut out,
                    block_table: &bt,
                    selected_blocks: &sb,
                    selected_counts: &sct,
                    start_pos: start,
                    count: test_cnt,
                    top_blocks,
                    compress_ratio: cfg.compress_ratio,
                    split_partials: Some(&mut partials),
                },
            )
            .unwrap();
            download(&out, test_cnt * heads.query_width())
        };
        close(&run_split(&d_bal), &run_split(&d_strict), 1e-5);
    }
}
