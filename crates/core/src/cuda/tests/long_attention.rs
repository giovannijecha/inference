use super::*;
use crate::{cpu::KvCache, cuda::attention::PreparedAttention};

#[test]
#[ignore = "requires an explicitly selected CUDA GPU; synthetic long KV only"]
fn ungated_decode_matches_cpu_at_8k_and_64k_with_global_and_ring_history() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let h = Heads {
        query: 2,
        kv: 1,
        width: 128,
    };
    let query = vec![0.015625; h.query_width()];
    for (context, window) in [(8192, None), (65_536, None), (65_536, Some(1024))] {
        let capacity = window.unwrap_or(context);
        let mut reference = KvCache::new(capacity, h).unwrap();
        let mut keys = vec![0.0; capacity * h.kv_width()];
        let mut values = vec![0.0; capacity * h.kv_width()];
        for position in 0..context {
            let key = [((position % 17) as f32 - 8.0) * 0.00390625; 128];
            let value = [((position % 23) as f32 - 11.0) * 0.0078125; 128];
            reference.store(position, &key, &value);
            let offset = (position % capacity) * h.kv_width();
            keys[offset..offset + h.kv_width()].copy_from_slice(&key);
            values[offset..offset + h.kv_width()].copy_from_slice(&value);
        }
        let first = window.map_or(0, |w| context - w);
        let mut expected = vec![0.0; h.query_width()];
        let mut cpu_scores = vec![0.0; context - first];
        h.attend(&reference, first, &query, &mut cpu_scores, &mut expected);
        let batch = Batch {
            start: context - 1,
            count: 1,
        };
        let ids = cursor(&d, batch);
        let mut cache = d.kv_state_window(context, h, window).unwrap();
        cache.keys.upload_f32(&keys).unwrap();
        cache.values.upload_f32(&values).unwrap();
        let q = d.vector(query.clone()).unwrap();
        let k = d.vector(vec![0.0; h.kv_width()]).unwrap();
        let v = d.vector(vec![0.0; h.kv_width()]).unwrap();
        let mut output = d.scratch(h.query_width()).unwrap();
        let mut scores = d.attention_scratch(context, h).unwrap();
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
        close(&download(&output, h.query_width()), &expected, 1e-4);
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU; synthetic long KV only"]
fn two_token_prefill_beyond_4k_matches_cpu() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let c = Cpu::serial(CpuKernel::Scalar);
    let h = Heads {
        query: 2,
        kv: 1,
        width: 128,
    };
    let context = 8192;
    let batch = Batch {
        start: 8190,
        count: 2,
    };
    let ids = cursor(&d, batch);
    let mut cpu_cache = KvCache::new(context, h).unwrap();
    let mut gpu_cache = d.kv_state(context, h).unwrap();
    let mut keys = vec![0.0; context * h.kv_width()];
    let mut values = vec![0.0; context * h.kv_width()];
    for position in 0..batch.start {
        let key = [((position % 19) as f32 - 9.0) * 0.00390625; 128];
        let value = [((position % 29) as f32 - 14.0) * 0.0078125; 128];
        cpu_cache.store(position, &key, &value);
        let offset = position * h.kv_width();
        keys[offset..offset + h.kv_width()].copy_from_slice(&key);
        values[offset..offset + h.kv_width()].copy_from_slice(&value);
    }
    gpu_cache.keys.upload_f32(&keys).unwrap();
    gpu_cache.values.upload_f32(&values).unwrap();
    let mut q = vec![0.015625; batch.count * h.query_width()];
    let mut k = vec![0.03125; batch.count * h.kv_width()];
    let v = vec![0.125; batch.count * h.kv_width()];
    let gates = vec![0.0; batch.count * h.query];
    let norm = vec![1.0; h.width];
    let frequencies = vec![0.001; h.width / 2];
    let mut cpu_rotations = c.rotation_buffer(batch.count * h.width / 2).unwrap();
    let mut gpu_rotations = d.rotation_buffer(batch.count * h.width / 2).unwrap();
    c.rotations(
        &frequencies,
        Sequence { batch, ids: &() },
        &mut cpu_rotations,
    )
    .unwrap();
    let gpu_freqs = d.vector(frequencies).unwrap();
    d.rotations(
        &gpu_freqs,
        Sequence { batch, ids: &ids },
        &mut gpu_rotations,
    )
    .unwrap();
    let mut expected = vec![0.0; batch.count * h.query_width()];
    let mut cpu_scores = vec![0.0; context];
    let mut gpu_q = d.vector(q.clone()).unwrap();
    let mut gpu_k = d.vector(k.clone()).unwrap();
    let gpu_v = d.vector(v.clone()).unwrap();
    let gpu_gates = d.vector(gates.clone()).unwrap();
    let gpu_norm = d.vector(norm.clone()).unwrap();
    let mut actual = d.scratch(expected.len()).unwrap();
    let mut gpu_scores = d.attention_scratch(context, h).unwrap();
    c.attention(
        &mut cpu_cache,
        Attention {
            sequence: Sequence { batch, ids: &() },
            heads: h,
            window: None,
            epsilon: 1e-5,
            q_norm: &norm,
            k_norm: &norm,
            rotations: &cpu_rotations,
            q: &mut q,
            k: &mut k,
            v: &v,
            gates: &gates,
            output: &mut expected,
            scores: &mut cpu_scores,
        },
    )
    .unwrap();
    d.attention(
        &mut gpu_cache,
        Attention {
            sequence: Sequence { batch, ids: &ids },
            heads: h,
            window: None,
            epsilon: 1e-5,
            q_norm: &gpu_norm,
            k_norm: &gpu_norm,
            rotations: &gpu_rotations,
            q: &mut gpu_q,
            k: &mut gpu_k,
            v: &gpu_v,
            gates: &gpu_gates,
            output: &mut actual,
            scores: &mut gpu_scores,
        },
    )
    .unwrap();
    close(&download(&actual, expected.len()), &expected, 1e-4);
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU; synthetic long-position rotations"]
fn high_position_rotations_report_host_delta() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let c = Cpu::serial(CpuKernel::Scalar);
    let frequencies: Vec<f32> = (0..64)
        .map(|pair| 500_000.0_f32.powf(-((2 * pair) as f32) / 128.0))
        .collect();
    let d_frequencies = d.vector(frequencies.clone()).unwrap();
    let mut worst = (0.0_f32, 0_usize, 0_usize);
    for position in [4031, 8127, 16_319, 32_703, 32_767, 65_471] {
        let batch = Batch {
            start: position,
            count: 1,
        };
        let ids = cursor(&d, batch);
        let mut cpu = c.rotation_buffer(64).unwrap();
        let mut gpu = d.rotation_buffer(64).unwrap();
        c.rotations(&frequencies, Sequence { batch, ids: &() }, &mut cpu)
            .unwrap();
        d.rotations(&d_frequencies, Sequence { batch, ids: &ids }, &mut gpu)
            .unwrap();
        let actual = download(&gpu, 128);
        for (pair, (&(sine, cosine), values)) in cpu.iter().zip(actual.chunks_exact(2)).enumerate()
        {
            let delta = (sine - values[0]).abs().max((cosine - values[1]).abs());
            if delta > worst.0 {
                worst = (delta, position, pair);
            }
        }
    }
    println!(
        "rotation_max_abs={} position={} pair={}",
        worst.0, worst.1, worst.2
    );
    assert!(worst.0.is_finite());
}

#[test]
#[ignore = "requires an explicitly selected CUDA GPU; synthetic long KV only"]
fn varying_long_attention_reports_ordered_cpu_delta() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let h = Heads {
        query: 4,
        kv: 1,
        width: 128,
    };
    for context in [8192, 8256, 16_384, 32_768, 65_536] {
        let query = values(h.query_width(), 123);
        let keys = values(context * h.kv_width(), 231);
        let value_rows = values(context * h.kv_width(), 456);
        let mut reference = KvCache::new(context, h).unwrap();
        for position in 0..context {
            let offset = position * h.kv_width();
            reference.store(
                position,
                &keys[offset..offset + h.kv_width()],
                &value_rows[offset..offset + h.kv_width()],
            );
        }
        let mut expected = vec![0.0; h.query_width()];
        h.attend(
            &reference,
            0,
            &query,
            &mut vec![0.0; context],
            &mut expected,
        );
        let batch = Batch {
            start: context - 1,
            count: 1,
        };
        let ids = cursor(&d, batch);
        let mut cache = d.kv_state(context, h).unwrap();
        cache.keys.upload_f32(&keys).unwrap();
        cache.values.upload_f32(&value_rows).unwrap();
        let q = d.vector(query).unwrap();
        let last = (context - 1) * h.kv_width();
        let k = d.vector(keys[last..].to_vec()).unwrap();
        let v = d.vector(value_rows[last..].to_vec()).unwrap();
        let mut output = d.scratch(h.query_width()).unwrap();
        let mut scores = d.attention_scratch(context, h).unwrap();
        if context == 65_536 {
            Cuda::set_gpu_score_mode(3);
            Cuda::set_gpu_parallel_exp(true);
            Cuda::set_gpu_order_long_attention(true);
        }
        d.attend_prepared(
            &mut cache,
            PreparedAttention {
                batch,
                heads: h,
                window: None,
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
        let actual = download(&output, h.query_width());
        let worst = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("varying_attention_context={context} max_abs={worst}");
        assert!(worst <= 1e-4);
        if context == 65_536 {
            Cuda::set_gpu_score_mode(2);
            d.attend_prepared(
                &mut cache,
                PreparedAttention {
                    batch,
                    heads: h,
                    window: None,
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
            assert_eq!(actual, download(&output, h.query_width()));
            Cuda::set_gpu_order_long_attention(false);
            Cuda::set_gpu_score_mode(0);
            Cuda::set_gpu_parallel_exp(false);
        }
    }
}
