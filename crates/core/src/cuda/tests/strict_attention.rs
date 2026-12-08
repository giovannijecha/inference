//! Bounded strict attention keeps the causal ring and ungated batch contract.

use super::*;
use crate::{cpu::KvCache, cuda::attention::PreparedAttention};

struct Restore;
impl Drop for Restore {
    fn drop(&mut self) {
        Cuda::set_gpu_order_long_attention(false);
        Cuda::set_gpu_score_mode(0);
        Cuda::set_gpu_parallel_exp(false);
        Cuda::set_gpu_certified_sum(false);
    }
}

#[test]
#[ignore = "requires CUDA device"]
fn ungated_sliding_tile_crosses_ring_wrap() {
    let _ = sliding_tile_crosses_ring_wrap(2, 2);
    let _ = sliding_tile_crosses_ring_wrap(3, 2);
    let _ = sliding_tile_crosses_ring_wrap(3, 5);
}

fn sliding_tile_crosses_ring_wrap(score_mode: u8, count: usize) -> Vec<f32> {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let heads = Heads {
        query: 4,
        kv: 1,
        width: 128,
    };
    let window = 1024;
    let context = 2048;
    let batch = Batch { start: 1030, count };
    let mut cpu_cache = KvCache::new(window, heads).unwrap();
    let mut keys = vec![0.0; window * heads.kv_width()];
    let mut values = vec![0.0; keys.len()];
    let key_row = |position: usize| {
        (0..128)
            .map(|column| (((position * 17 + column * 13) % 31) as f32 - 15.0) * 0.01)
            .collect::<Vec<_>>()
    };
    let value_row = |position: usize| {
        (0..128)
            .map(|column| (((position * 11 + column * 7) % 37) as f32 - 18.0) * 0.01)
            .collect::<Vec<_>>()
    };
    for position in 0..batch.start {
        let key = key_row(position);
        let value = value_row(position);
        cpu_cache.store(position, &key, &value);
        let offset = position % window * 128;
        keys[offset..offset + 128].copy_from_slice(&key);
        values[offset..offset + 128].copy_from_slice(&value);
    }
    let mut cpu_expected = vec![0.0; batch.count * heads.query_width()];
    let mut query = Vec::new();
    let mut key = Vec::new();
    let mut value = Vec::new();
    for token in 0..batch.count {
        let position = batch.start + token;
        let q = (0..heads.query_width())
            .map(|column| (((position * 3 + column * 5) % 41) as f32 - 20.0) * 0.01)
            .collect::<Vec<_>>();
        let k = key_row(position);
        let v = value_row(position);
        cpu_cache.store(position, &k, &v);
        let first = position + 1 - window;
        let mut scores = vec![0.0; window];
        heads.attend(
            &cpu_cache,
            first,
            &q,
            &mut scores,
            &mut cpu_expected[token * heads.query_width()..(token + 1) * heads.query_width()],
        );
        query.extend(q);
        key.extend(k);
        value.extend(v);
    }
    let mut gpu_cache = d.kv_state_window(context, heads, Some(window)).unwrap();
    gpu_cache.keys.upload_f32(&keys).unwrap();
    gpu_cache.values.upload_f32(&values).unwrap();
    let cursor = cursor(&d, batch);
    let q = d.vector(query).unwrap();
    let k = d.vector(key.clone()).unwrap();
    let v = d.vector(value.clone()).unwrap();
    let mut output = d.scratch(cpu_expected.len()).unwrap();
    let mut scratch = d.attention_scratch(context, heads).unwrap();
    Cuda::set_gpu_score_mode(score_mode);
    Cuda::set_gpu_order_long_attention(true);
    let _restore = Restore;
    d.attend_prepared(
        &mut gpu_cache,
        PreparedAttention {
            batch,
            heads,
            window: Some(window),
            ids: &cursor,
            q: &q,
            k: &k,
            v: &v,
            gates: None,
            output: &mut output,
            scores: &mut scratch,
        },
    )
    .unwrap();
    let actual = download(&output, cpu_expected.len());
    close(&actual, &cpu_expected, 1e-5);
    assert_eq!(Cuda::gpu_order_attention_stats(), (1, count, 1029 + count));
    let stored_keys = download(&gpu_cache.keys, keys.len());
    let stored_values = download(&gpu_cache.values, values.len());
    for token in 0..count {
        let slot = (batch.start + token) % window * 128;
        assert_eq!(
            &stored_keys[slot..slot + 128],
            &key[token * 128..(token + 1) * 128]
        );
        assert_eq!(
            &stored_values[slot..slot + 128],
            &value[token * 128..(token + 1) * 128]
        );
    }
    actual
}

#[test]
#[ignore = "requires CUDA device"]
fn key_parallel_score_rows_keep_serial_dot_and_causal_mask_bits() {
    let base = sliding_tile_crosses_ring_wrap(0, 5);
    let parallel = sliding_tile_crosses_ring_wrap(4, 5);
    assert!(
        base.iter()
            .zip(&parallel)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let d = gpu();
    let _guard = d.enter().unwrap();
    let h = Heads {
        query: 8,
        kv: 1,
        width: 128,
    };
    for (context, start, count, poison) in [
        (96, 0, 33, false),
        (8192, 4097, 17, false),
        (8192, 8128, 64, true),
    ] {
        let batch = Batch { start, count };
        let ids = cursor(&d, batch);
        let query = d.vector(values(count * h.query_width(), 17)).unwrap();
        let mut history_k = values(context * h.kv_width(), 8);
        let mut history_v = values(context * h.kv_width(), 9);
        if poison {
            history_k[(start + count - 1) * h.kv_width()..(start + count) * h.kv_width()]
                .fill(f32::NAN);
            history_v[(start + count - 1) * h.kv_width()..(start + count) * h.kv_width()]
                .fill(f32::NAN);
        }
        let k = d
            .vector(history_k[start * h.kv_width()..(start + count) * h.kv_width()].to_vec())
            .unwrap();
        let v = d
            .vector(history_v[start * h.kv_width()..(start + count) * h.kv_width()].to_vec())
            .unwrap();
        let mut base = Vec::new();
        for (mode, parallel_exp, certified) in [
            (0, false, false),
            (4, false, false),
            (4, true, false),
            (4, true, true),
            (0, false, false),
        ] {
            let mut cache = d.kv_state_window(context, h, None).unwrap();
            cache.keys.upload_f32(&history_k).unwrap();
            cache.values.upload_f32(&history_v).unwrap();
            let mut output = d.scratch(count * h.query_width()).unwrap();
            let mut scores = d.attention_scratch(context, h).unwrap();
            Cuda::set_gpu_order_long_attention(true);
            Cuda::set_gpu_score_mode(mode);
            Cuda::set_gpu_parallel_exp(parallel_exp);
            Cuda::set_gpu_certified_sum(certified);
            let _restore = Restore;
            d.synchronize().unwrap();
            let started = std::time::Instant::now();
            d.attend_prepared(
                &mut cache,
                PreparedAttention {
                    batch,
                    heads: h,
                    window: None,
                    ids: &ids,
                    q: &query,
                    k: &k,
                    v: &v,
                    gates: None,
                    output: &mut output,
                    scores: &mut scores,
                },
            )
            .unwrap();
            d.synchronize().unwrap();
            println!(
                "strict_key_rows mode={mode} parallel_exp={parallel_exp} certified={certified} context={context} start={start} count={count} elapsed_us={}",
                started.elapsed().as_micros()
            );
            let actual = download(&output, count * h.query_width());
            let finite = (count - usize::from(poison)) * h.query_width();
            assert!(actual[..finite].iter().all(|x| x.is_finite()));
            assert!(actual[finite..].iter().all(|x| x.is_nan()));
            if base.is_empty() {
                base = actual;
            } else {
                assert!(
                    base.iter()
                        .zip(&actual)
                        .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()),
                    "strict key score changed bits mode={mode} context={context}"
                );
            }
        }
    }
}
