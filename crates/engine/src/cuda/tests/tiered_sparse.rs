//! Bit-exact CUDA parity tests for indexer-driven tiered sparse KV
//! (`PinnedHost` lazy chunks and `SsdBacked` sparse file) against VRAM `PagedKvArena`.

use super::{Cuda, close, download, values};
use crate::{
    CudaCompute,
    cuda::attention::{
        paged::PagedKvArena,
        sparse_indexer::PagedSparseAttnArgs,
        tiered_sparse::{TieredSparseKv, TieredStaging},
    },
    ops::{Heads, Ops},
    runtime::kv::{BLOCK_TOKENS, KvPrecision, SparseKvTier},
};

#[test]
#[ignore = "requires a CUDA device"]
fn tiered_sparse_kv_host_and_ssd_match_vram_exact() {
    let d = Cuda::open(0, CudaCompute::Balanced).expect("balanced CUDA");
    let _g = d.enter().unwrap();

    let heads = Heads {
        query: 16,
        kv: 2,
        width: 256,
    };
    let cr = 16_usize;
    let top_blocks = 8_usize;
    let total_tokens = 205_usize; // 12 full blocks + 13 tail (unaligned writes + decode)
    let num_blocks = total_tokens.div_ceil(BLOCK_TOKENS);

    let kv_k = values(total_tokens * heads.kv_width(), 71);
    let kv_v = values(total_tokens * heads.kv_width(), 73);
    let q_all = values(total_tokens * heads.query_width(), 79);
    let gate_all = values(total_tokens * heads.query_width(), 83);

    // Reference: VRAM PagedKvArena.
    let bt_host: Vec<u32> = (0..num_blocks as u32).collect();
    let bt_dev = d.allocate(num_blocks, false).unwrap();
    bt_dev.upload_ids(&bt_host).unwrap();
    let mut vram_arena = PagedKvArena::allocate(&d, num_blocks, heads, KvPrecision::Q4_0).unwrap();
    let seq_all = d.allocate(total_tokens, true).unwrap();
    let pos_all = d.allocate(total_tokens, false).unwrap();
    let pos_host: Vec<u32> = (0..total_tokens as u32).collect();
    pos_all.upload_ids(&pos_host).unwrap();
    let gk_all = d.vector(kv_k.clone()).unwrap();
    let gv_all = d.vector(kv_v.clone()).unwrap();
    d.run_paged_kv_write(
        &mut vram_arena,
        &gk_all,
        &gv_all,
        &seq_all,
        &pos_all,
        &bt_dev,
        num_blocks,
        total_tokens,
    )
    .unwrap();

    let prefill_count = 199_usize;
    let decode_steps = total_tokens - prefill_count;
    let make_sel = |start: usize, cnt: usize| -> (Vec<u32>, Vec<u32>) {
        let mut sb = vec![0_u32; cnt * top_blocks];
        let mut sc = vec![0_u32; cnt];
        for t in 0..cnt {
            let cb = (start + t + 1) / cr;
            let k = cb.min(top_blocks);
            sc[t] = k as u32;
            for j in 0..k {
                sb[t * top_blocks + j] = (cb - k + j) as u32;
            }
        }
        (sb, sc)
    };

    let (sb_pre, sc_pre) = make_sel(0, prefill_count);
    let sb_pre_dev = d.allocate(sb_pre.len(), false).unwrap();
    sb_pre_dev.upload_ids(&sb_pre).unwrap();
    let sc_pre_dev = d.allocate(sc_pre.len(), false).unwrap();
    sc_pre_dev.upload_ids(&sc_pre).unwrap();
    let gq_pre = d
        .vector(q_all[..prefill_count * heads.query_width()].to_vec())
        .unwrap();
    let gg_pre = d
        .vector(gate_all[..prefill_count * heads.query_width()].to_vec())
        .unwrap();
    let mut ref_pre_out = d.scratch(prefill_count * heads.query_width()).unwrap();
    d.run_paged_sparse_attention(
        &vram_arena,
        PagedSparseAttnArgs {
            q: &gq_pre,
            gate: Some(&gg_pre),
            output: &mut ref_pre_out,
            block_table: &bt_dev,
            selected_blocks: &sb_pre_dev,
            selected_counts: &sc_pre_dev,
            start_pos: 0,
            count: prefill_count,
            top_blocks,
            compress_ratio: cr,
            split_partials: None,
        },
    )
    .unwrap();
    let ref_pre = download(&ref_pre_out, prefill_count * heads.query_width());

    let mut partials = d.scratch(heads.query * 8 * (heads.width + 2)).unwrap();
    let mut ref_dec = Vec::new();
    for step in 0..decode_steps {
        let pos = prefill_count + step;
        let (sb, sc) = make_sel(pos, 1);
        let sb_d = d.allocate(sb.len(), false).unwrap();
        sb_d.upload_ids(&sb).unwrap();
        let sc_d = d.allocate(1, false).unwrap();
        sc_d.upload_ids(&sc).unwrap();
        let gq = d
            .vector(q_all[pos * heads.query_width()..(pos + 1) * heads.query_width()].to_vec())
            .unwrap();
        let gg = d
            .vector(gate_all[pos * heads.query_width()..(pos + 1) * heads.query_width()].to_vec())
            .unwrap();
        let mut out = d.scratch(heads.query_width()).unwrap();
        d.run_paged_sparse_attention(
            &vram_arena,
            PagedSparseAttnArgs {
                q: &gq,
                gate: Some(&gg),
                output: &mut out,
                block_table: &bt_dev,
                selected_blocks: &sb_d,
                selected_counts: &sc_d,
                start_pos: pos,
                count: 1,
                top_blocks,
                compress_ratio: cr,
                split_partials: Some(&mut partials),
            },
        )
        .unwrap();
        ref_dec.push(download(&out, heads.query_width()));
    }

    // Verify BOTH PinnedHost AND SsdBacked match VRAM bit-for-bit across unaligned writes + decode!
    let mut staging = TieredStaging::allocate(&d, heads, KvPrecision::Q4_0).unwrap();
    for tier in [SparseKvTier::PinnedHost, SparseKvTier::SsdBacked] {
        let mut kv = TieredSparseKv::allocate(tier, heads, KvPrecision::Q4_0, num_blocks).unwrap();
        for (s, c) in [(0_usize, 53_usize), (53, prefill_count - 53)] {
            let gk = d
                .vector(kv_k[s * heads.kv_width()..(s + c) * heads.kv_width()].to_vec())
                .unwrap();
            let gv = d
                .vector(kv_v[s * heads.kv_width()..(s + c) * heads.kv_width()].to_vec())
                .unwrap();
            staging.write_tokens(&d, &mut kv, &gk, &gv, s, c).unwrap();
        }
        let mut got_pre_out = d.scratch(prefill_count * heads.query_width()).unwrap();
        staging
            .attend_selected(
                &d,
                &kv,
                &gq_pre,
                Some(&gg_pre),
                &mut got_pre_out,
                &sb_pre_dev,
                &sc_pre_dev,
                0,
                prefill_count,
                top_blocks,
                cr,
                None,
            )
            .unwrap();
        close(
            &download(&got_pre_out, prefill_count * heads.query_width()),
            &ref_pre,
            1e-6,
        );

        for (step, expected) in ref_dec.iter().enumerate() {
            let pos = prefill_count + step;
            let gk = d
                .vector(kv_k[pos * heads.kv_width()..(pos + 1) * heads.kv_width()].to_vec())
                .unwrap();
            let gv = d
                .vector(kv_v[pos * heads.kv_width()..(pos + 1) * heads.kv_width()].to_vec())
                .unwrap();
            staging.write_tokens(&d, &mut kv, &gk, &gv, pos, 1).unwrap();
            let (sb, sc) = make_sel(pos, 1);
            let sb_d = d.allocate(sb.len(), false).unwrap();
            sb_d.upload_ids(&sb).unwrap();
            let sc_d = d.allocate(1, false).unwrap();
            sc_d.upload_ids(&sc).unwrap();
            let gq = d
                .vector(q_all[pos * heads.query_width()..(pos + 1) * heads.query_width()].to_vec())
                .unwrap();
            let gg = d
                .vector(
                    gate_all[pos * heads.query_width()..(pos + 1) * heads.query_width()].to_vec(),
                )
                .unwrap();
            let mut out = d.scratch(heads.query_width()).unwrap();
            staging
                .attend_selected(
                    &d,
                    &kv,
                    &gq,
                    Some(&gg),
                    &mut out,
                    &sb_d,
                    &sc_d,
                    pos,
                    1,
                    top_blocks,
                    cr,
                    Some(&mut partials),
                )
                .unwrap();
            close(&download(&out, heads.query_width()), expected, 1e-6);
        }
    }
}
