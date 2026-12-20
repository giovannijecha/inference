//! CUDA-vs-CPU scalar parity tests for relative-position + attention-sink paged
//! GQA decode & prefill across F32, F16, Q8_0, and Q4_0 precisions and ring wrap.

use super::*;
use crate::{
    CudaCompute,
    cuda::Cuda,
    ops::{Heads, Ops},
    runtime::kv::KvPrecision,
};

fn det(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn cpu_rel_attn(
    q: &[f32],
    rel_q: &[f32],
    rel_bias: &[f32],
    sink: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    heads: Heads,
    d_rel: usize,
    rel_extent: usize,
    q_pos: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let hd = heads.width;
    let first = window.map_or(0, |w| (q_pos + 1).saturating_sub(w));
    let scale = (hd as f32).sqrt().recip();
    let mut out = vec![0.0f32; heads.query_width()];
    for h in 0..heads.query {
        let kv_h = h / (heads.query / heads.kv);
        let qh = &q[h * hd..(h + 1) * hd];
        let rh = &rel_q[h * d_rel..(h + 1) * d_rel];
        let mut mx = sink[h];
        let mut scores = Vec::with_capacity(q_pos + 1 - first);
        for p in first..=q_pos {
            let kh = &k_all[(p * heads.kv + kv_h) * hd..(p * heads.kv + kv_h + 1) * hd];
            let mut s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
            let dist = q_pos - p;
            if dist < rel_extent {
                let rb = &rel_bias[dist * d_rel..(dist + 1) * d_rel];
                s += rh.iter().zip(rb).map(|(a, b)| a * b).sum::<f32>();
            }
            mx = mx.max(s);
            scores.push(s);
        }
        let mut denom = (sink[h] - mx).exp();
        let exps: Vec<f32> = scores
            .iter()
            .map(|&s| {
                let e = (s - mx).exp();
                denom += e;
                e
            })
            .collect();
        for (idx, &e) in exps.iter().enumerate() {
            let p = first + idx;
            let vh = &v_all[(p * heads.kv + kv_h) * hd..(p * heads.kv + kv_h + 1) * hd];
            let w = e / denom;
            for d in 0..hd {
                out[h * hd + d] += w * vh[d];
            }
        }
    }
    out
}

#[test]
#[ignore = "requires a CUDA device"]
fn rel_paged_attn_decode_and_prefill_match_cpu_across_precisions_and_ring() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _g = cuda.enter().unwrap();

    let heads = Heads {
        query: 6,
        kv: 2,
        width: 128,
    };
    let (d_rel, rel_extent, seq_len) = (16, 32, 50);
    let q_all = det(1, seq_len * heads.query_width(), 0.7);
    let rq_all = det(2, seq_len * heads.query * d_rel, 0.5);
    let rb = det(3, rel_extent * d_rel, 0.4);
    let sinks = det(4, seq_len * heads.query, 0.6);
    let k_all = det(5, seq_len * heads.kv_width(), 0.7);
    let v_all = det(6, seq_len * heads.kv_width(), 0.7);

    let d_q = cuda.scratch(q_all.len()).unwrap();
    let d_rq = cuda.scratch(rq_all.len()).unwrap();
    let d_rb = cuda.scratch(rb.len()).unwrap();
    let d_sinks = cuda.scratch(sinks.len()).unwrap();
    let d_k = cuda.scratch(k_all.len()).unwrap();
    let d_v = cuda.scratch(v_all.len()).unwrap();
    d_q.upload_f32(&q_all).unwrap();
    d_rq.upload_f32(&rq_all).unwrap();
    d_rb.upload_f32(&rb).unwrap();
    d_sinks.upload_f32(&sinks).unwrap();
    d_k.upload_f32(&k_all).unwrap();
    d_v.upload_f32(&v_all).unwrap();

    let seq_ids: Vec<u8> = vec![0u32; seq_len]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let positions: Vec<u8> = (0..seq_len as u32).flat_map(|v| v.to_ne_bytes()).collect();
    let d_sids = cuda.allocate(seq_len, false).unwrap();
    let d_pos = cuda.allocate(seq_len, false).unwrap();
    d_sids.upload_bytes(&seq_ids).unwrap();
    d_pos.upload_bytes(&positions).unwrap();

    for (window, ring_len, num_blocks) in [(None, 0usize, 4usize), (Some(32), 32usize, 2usize)] {
        let bt: Vec<u8> = (0..num_blocks as u32)
            .rev()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let d_bt = cuda.allocate(num_blocks, false).unwrap();
        d_bt.upload_bytes(&bt).unwrap();

        for (prec, tol) in [
            (KvPrecision::F32, 1e-5_f32),
            (KvPrecision::F16, 2e-3_f32),
            (KvPrecision::Q8_0, 8e-3_f32),
            (KvPrecision::Q4_0, 8e-2_f32),
        ] {
            let mut arena = PagedKvArena::allocate(&cuda, num_blocks, heads, prec).unwrap();
            if ring_len == 0 {
                // Global: write all 50 positions at once, verify full causal prefill + decode at last pos
                cuda.run_rel_paged_kv_write(
                    &mut arena, &d_k, &d_v, &d_sids, &d_pos, &d_bt, num_blocks, seq_len, 0,
                )
                .unwrap();
                let mut d_pref = cuda.scratch(seq_len * heads.query_width()).unwrap();
                cuda.run_rel_paged_attn_prefill(
                    &arena,
                    RelPagedPrefillArgs {
                        q: &d_q,
                        rel_q: &d_rq,
                        rel_bias: &d_rb,
                        sinks: &d_sinks,
                        output: &mut d_pref,
                        seq_ids: &d_sids,
                        positions: &d_pos,
                        block_tables: &d_bt,
                        max_blocks: num_blocks,
                        count: seq_len,
                        d_rel,
                        rel_extent,
                        window,
                        ring_len,
                        contiguous_start: None,
                    },
                )
                .unwrap();
                let mut got_pref = vec![0.0f32; seq_len * heads.query_width()];
                d_pref.download_f32(&mut got_pref).unwrap();
                for t in [0usize, 15, 31, 49] {
                    let ref_t = cpu_rel_attn(
                        &q_all[t * heads.query_width()..(t + 1) * heads.query_width()],
                        &rq_all[t * heads.query * d_rel..(t + 1) * heads.query * d_rel],
                        &rb,
                        &sinks[t * heads.query..(t + 1) * heads.query],
                        &k_all,
                        &v_all,
                        heads,
                        d_rel,
                        rel_extent,
                        t,
                        window,
                    );
                    let max_e = got_pref[t * heads.query_width()..(t + 1) * heads.query_width()]
                        .iter()
                        .zip(&ref_t)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(max_e < tol, "prefill prec={prec:?} t={t} max_e={max_e}");
                }
            } else {
                // Ring-wrapped window: write token-by-token so slots wrap cleanly 0..32 -> 0..18
                let d_one_k = cuda.scratch(heads.kv_width()).unwrap();
                let d_one_v = cuda.scratch(heads.kv_width()).unwrap();
                let d_one_s = cuda.allocate(1, false).unwrap();
                let d_one_p = cuda.allocate(1, false).unwrap();
                d_one_s.upload_bytes(&0u32.to_ne_bytes()).unwrap();
                for t in 0..seq_len {
                    d_one_k
                        .upload_f32(&k_all[t * heads.kv_width()..(t + 1) * heads.kv_width()])
                        .unwrap();
                    d_one_v
                        .upload_f32(&v_all[t * heads.kv_width()..(t + 1) * heads.kv_width()])
                        .unwrap();
                    d_one_p.upload_bytes(&(t as u32).to_ne_bytes()).unwrap();
                    cuda.run_rel_paged_kv_write(
                        &mut arena, &d_one_k, &d_one_v, &d_one_s, &d_one_p, &d_bt, num_blocks, 1,
                        ring_len,
                    )
                    .unwrap();
                }
            }

            // Decode at pos = 49 (with 1 split and 4 splits)
            let last = seq_len - 1;
            let d_ql = cuda.scratch(heads.query_width()).unwrap();
            let d_rql = cuda.scratch(heads.query * d_rel).unwrap();
            let d_sl = cuda.scratch(heads.query).unwrap();
            let d_lens = cuda.allocate(1, false).unwrap();
            d_ql.upload_f32(&q_all[last * heads.query_width()..])
                .unwrap();
            d_rql
                .upload_f32(&rq_all[last * heads.query * d_rel..])
                .unwrap();
            d_sl.upload_f32(&sinks[last * heads.query..]).unwrap();
            d_lens
                .upload_bytes(&(seq_len as u32).to_ne_bytes())
                .unwrap();

            let ref_last = cpu_rel_attn(
                &q_all[last * heads.query_width()..],
                &rq_all[last * heads.query * d_rel..],
                &rb,
                &sinks[last * heads.query..],
                &k_all,
                &v_all,
                heads,
                d_rel,
                rel_extent,
                last,
                window,
            );
            for splits in [1usize, 4] {
                let mut d_part = cuda
                    .scratch(heads.query * splits * (heads.width + 2))
                    .unwrap();
                let mut d_out = cuda.scratch(heads.query_width()).unwrap();
                cuda.run_rel_paged_attn_decode(
                    &arena,
                    RelPagedDecodeArgs {
                        q: &d_ql,
                        rel_q: &d_rql,
                        rel_bias: &d_rb,
                        sinks: &d_sl,
                        partials: &mut d_part,
                        output: &mut d_out,
                        seq_lens: &d_lens,
                        block_tables: &d_bt,
                        max_blocks: num_blocks,
                        batch: 1,
                        d_rel,
                        rel_extent,
                        window,
                        ring_len,
                        num_splits: splits,
                    },
                )
                .unwrap();
                let mut got = vec![0.0f32; heads.query_width()];
                d_out.download_f32(&mut got).unwrap();
                let max_e = got
                    .iter()
                    .zip(&ref_last)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_e < tol,
                    "decode prec={prec:?} ring={ring_len} splits={splits} max_e={max_e}"
                );
            }
        }
    }
}

fn upload_u32(cuda: &Cuda, vals: &[u32]) -> Buffer {
    let b = cuda.allocate(vals.len().max(1), false).unwrap();
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    b.upload_bytes_at(0, &bytes).unwrap();
    b
}

#[test]
#[ignore = "requires a CUDA device"]
fn rel_paged_d128_gqa3_fast_path_matches_cpu_reference() {
    let cuda = Cuda::open(0, CudaCompute::Balanced).expect("CUDA device 0");
    let _g = cuda.enter().unwrap();
    let heads = Heads {
        query: 6,
        kv: 2,
        width: 128,
    };
    let d_rel = 16usize;
    let rel_extent = 48usize;
    let seq_len = 80usize;
    let q_all = det(11, seq_len * heads.query_width(), 0.25);
    let k_all = det(12, seq_len * heads.kv_width(), 0.2);
    let v_all = det(13, seq_len * heads.kv_width(), 0.2);
    let rq_all = det(14, seq_len * heads.query * d_rel, 0.35);
    let rb = det(15, rel_extent * d_rel, 0.25);
    let sinks = det(16, seq_len * heads.query, 0.5);

    let d_rb = cuda.vector(rb.clone()).unwrap();

    for (window, ring_len, num_blocks, chunk_size) in [
        (None, 0usize, 6usize, seq_len),
        (Some(32usize), 64usize, 4usize, 32usize),
    ] {
        let bt: Vec<u32> = (0..num_blocks as u32).rev().collect();
        let d_bt = upload_u32(&cuda, &bt);
        for (prec, tol) in [
            (KvPrecision::F16, 4e-3_f32),
            (KvPrecision::Q8_0, 2.5e-2_f32),
            (KvPrecision::Q4_0, 9e-2_f32),
        ] {
            let mut arena = PagedKvArena::allocate(&cuda, num_blocks, heads, prec).unwrap();
            let mut off = 0usize;
            while off < seq_len {
                let cnt = (seq_len - off).min(chunk_size);
                let sids = vec![0u32; cnt];
                let pos: Vec<u32> = (off..off + cnt).map(|p| p as u32).collect();
                let d_sids = upload_u32(&cuda, &sids);
                let d_pos = upload_u32(&cuda, &pos);
                let d_kc = cuda
                    .vector(k_all[off * heads.kv_width()..(off + cnt) * heads.kv_width()].to_vec())
                    .unwrap();
                let d_vc = cuda
                    .vector(v_all[off * heads.kv_width()..(off + cnt) * heads.kv_width()].to_vec())
                    .unwrap();
                cuda.run_rel_paged_kv_write(
                    &mut arena, &d_kc, &d_vc, &d_sids, &d_pos, &d_bt, num_blocks, cnt, ring_len,
                )
                .unwrap();

                let d_qc = cuda
                    .vector(
                        q_all[off * heads.query_width()..(off + cnt) * heads.query_width()]
                            .to_vec(),
                    )
                    .unwrap();
                let d_rqc = cuda
                    .vector(
                        rq_all[off * heads.query * d_rel..(off + cnt) * heads.query * d_rel]
                            .to_vec(),
                    )
                    .unwrap();
                let d_sc = cuda
                    .vector(sinks[off * heads.query..(off + cnt) * heads.query].to_vec())
                    .unwrap();
                let mut d_pref = cuda.scratch(cnt * heads.query_width()).unwrap();
                cuda.run_rel_paged_attn_prefill(
                    &arena,
                    RelPagedPrefillArgs {
                        q: &d_qc,
                        rel_q: &d_rqc,
                        rel_bias: &d_rb,
                        sinks: &d_sc,
                        output: &mut d_pref,
                        seq_ids: &d_sids,
                        positions: &d_pos,
                        block_tables: &d_bt,
                        max_blocks: num_blocks,
                        count: cnt,
                        d_rel,
                        rel_extent,
                        window,
                        ring_len,
                        contiguous_start: Some(off),
                    },
                )
                .unwrap();
                let mut got = vec![0.0f32; cnt * heads.query_width()];
                d_pref.download_f32(&mut got).unwrap();
                for local_t in [0usize, cnt / 2, cnt - 1] {
                    let t = off + local_t;
                    let ref_t = cpu_rel_attn(
                        &q_all[t * heads.query_width()..(t + 1) * heads.query_width()],
                        &rq_all[t * heads.query * d_rel..(t + 1) * heads.query * d_rel],
                        &rb,
                        &sinks[t * heads.query..(t + 1) * heads.query],
                        &k_all,
                        &v_all,
                        heads,
                        d_rel,
                        rel_extent,
                        t,
                        window,
                    );
                    let slice =
                        &got[local_t * heads.query_width()..(local_t + 1) * heads.query_width()];
                    let max_e = slice
                        .iter()
                        .zip(&ref_t)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_e < tol,
                        "d128 prefill prec={prec:?} ring={ring_len} t={t} max_e={max_e}"
                    );
                }
                off += cnt;
            }

            let last = seq_len - 1;
            let d_ql = cuda
                .vector(q_all[last * heads.query_width()..].to_vec())
                .unwrap();
            let d_rql = cuda
                .vector(rq_all[last * heads.query * d_rel..].to_vec())
                .unwrap();
            let d_sl = cuda.vector(sinks[last * heads.query..].to_vec()).unwrap();
            let d_lens = upload_u32(&cuda, &[seq_len as u32]);
            let ref_last = cpu_rel_attn(
                &q_all[last * heads.query_width()..],
                &rq_all[last * heads.query * d_rel..],
                &rb,
                &sinks[last * heads.query..],
                &k_all,
                &v_all,
                heads,
                d_rel,
                rel_extent,
                last,
                window,
            );
            for splits in [1usize, 4] {
                let mut d_part = cuda
                    .scratch(heads.query * splits * (heads.width + 2))
                    .unwrap();
                let mut d_out = cuda.scratch(heads.query_width()).unwrap();
                cuda.run_rel_paged_attn_decode(
                    &arena,
                    RelPagedDecodeArgs {
                        q: &d_ql,
                        rel_q: &d_rql,
                        rel_bias: &d_rb,
                        sinks: &d_sl,
                        partials: &mut d_part,
                        output: &mut d_out,
                        seq_lens: &d_lens,
                        block_tables: &d_bt,
                        max_blocks: num_blocks,
                        batch: 1,
                        d_rel,
                        rel_extent,
                        window,
                        ring_len,
                        num_splits: splits,
                    },
                )
                .unwrap();
                let mut got = vec![0.0f32; heads.query_width()];
                d_out.download_f32(&mut got).unwrap();
                let max_e = got
                    .iter()
                    .zip(&ref_last)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_e < tol,
                    "d128 decode prec={prec:?} ring={ring_len} splits={splits} max_e={max_e}"
                );
            }
        }
    }
}
