use super::*;
use crate::cuda::attention::PreparedAttention;

#[test]
#[ignore = "requires a CUDA device"]
fn paired_query_warps_keep_every_attention_bit_and_masked_value() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let h = Heads {
        query: 32,
        kv: 4,
        width: 128,
    };
    for (context, window, start, count, poison) in [
        (96, None, 0, 33, false),
        (96, Some(31), 41, 37, true),
        (8192, Some(1024), 4097, 37, false),
        (8192, None, 4097, 33, true),
        (8192, None, 8128, 64, false),
    ] {
        let batch = Batch { start, count };
        let ids = cursor(&d, batch);
        let capacity = window.map_or(context, |w| context.min(w));
        let mut history_k = values(capacity * h.kv_width(), 12);
        let mut history_v = values(capacity * h.kv_width(), 13);
        let q = d.vector(values(count * h.query_width(), 14)).unwrap();
        let mut current_k = values(count * h.kv_width(), 15);
        let mut current_v = values(count * h.kv_width(), 16);
        if poison {
            current_k[(count - 1) * h.kv_width()..].fill(f32::NAN);
            current_v[(count - 1) * h.kv_width()..].fill(f32::NAN);
        }
        // Global attention reads already committed current rows from the KV
        // state. Sliding attention reads them directly from the prepared batch.
        if window.is_none() {
            let a = start * h.kv_width();
            let b = (start + count) * h.kv_width();
            history_k[a..b].copy_from_slice(&current_k);
            history_v[a..b].copy_from_slice(&current_v);
        }
        let k = d.vector(current_k).unwrap();
        let v = d.vector(current_v).unwrap();
        let mut before = Vec::new();
        for pair in [false, true, true, false] {
            Cuda::set_attention_pair_probe(pair);
            let mut cache = d.kv_state_window(context, h, window).unwrap();
            cache.keys.upload_f32(&history_k).unwrap();
            cache.values.upload_f32(&history_v).unwrap();
            let mut output = d.scratch(count * h.query_width()).unwrap();
            let mut scores = d.attention_scratch(context, h).unwrap();
            d.synchronize().unwrap();
            let t = std::time::Instant::now();
            d.attend_prepared(
                &mut cache,
                PreparedAttention {
                    batch,
                    heads: h,
                    window,
                    ids: &ids,
                    q: &q,
                    k: &k,
                    v: &v,
                    gates: None,
                    output: &mut output,
                    scores: &mut scores,
                },
            )
            .unwrap();
            d.synchronize().unwrap();
            let elapsed = t.elapsed().as_micros();
            let result = download(&output, count * h.query_width());
            let boundary = (count - usize::from(poison)) * h.query_width();
            assert!(result[..boundary].iter().all(|x| x.is_finite()));
            assert!(result[boundary..].iter().all(|x| x.is_nan()));
            if before.is_empty() {
                before = result;
            } else {
                for (index, (&a, &b)) in before.iter().zip(&result).enumerate() {
                    assert!(
                        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                        "pair changed output {index}: start={start} count={count} window={window:?}"
                    );
                }
            }
            println!(
                "attention_pair={pair} context={context} window={window:?} start={start} count={count} elapsed_us={elapsed}"
            );
        }
    }
    Cuda::set_attention_pair_probe(false);
}

#[test]
#[ignore = "requires a CUDA device"]
fn multi_token_split_k_matches_attention_batch() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let h = Heads {
        query: 32,
        kv: 4,
        width: 128,
    };
    Cuda::set_attention_pair_probe(false);
    for (context, window, start, count) in [
        (512, None, 0, 3),
        (2048, None, 1024, 3),
        (2048, Some(512), 40, 3),
        (2048, Some(512), 1024, 4),
    ] {
        let batch = Batch { start, count };
        let ids = cursor(&d, batch);
        let capacity = window.map_or(context, |w| context.min(w));
        let mut history_k = values(capacity * h.kv_width(), 21);
        let mut history_v = values(capacity * h.kv_width(), 22);
        let q = d.vector(values(count * h.query_width(), 23)).unwrap();
        let current_k = values(count * h.kv_width(), 24);
        let current_v = values(count * h.kv_width(), 25);
        if window.is_none() {
            let a = start * h.kv_width();
            let b = (start + count) * h.kv_width();
            history_k[a..b].copy_from_slice(&current_k);
            history_v[a..b].copy_from_slice(&current_v);
        }
        let k = d.vector(current_k).unwrap();
        let v = d.vector(current_v).unwrap();
        let run = |multi: bool| {
            let mut cache = d.kv_state_window(context, h, window).unwrap();
            cache.keys.upload_f32(&history_k).unwrap();
            cache.values.upload_f32(&history_v).unwrap();
            let mut output = d.scratch(count * h.query_width()).unwrap();
            let mut scores = if multi {
                d.attention_scratch_batch(context, h, count).unwrap()
            } else {
                d.attention_scratch(context, h).unwrap()
            };
            d.attend_prepared(
                &mut cache,
                PreparedAttention {
                    batch,
                    heads: h,
                    window,
                    ids: &ids,
                    q: &q,
                    k: &k,
                    v: &v,
                    gates: None,
                    output: &mut output,
                    scores: &mut scores,
                },
            )
            .unwrap();
            d.synchronize().unwrap();
            download(&output, count * h.query_width())
        };
        let reference = run(false);
        let split_k = run(true);
        let max_err = reference
            .iter()
            .zip(&split_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 2e-5,
            "multi split-K drift {max_err} for context={context} window={window:?} start={start} count={count}"
        );
    }
}
