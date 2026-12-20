use super::*;

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn causal_convolution_preserves_history_across_batches() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let c = Cpu::serial(CpuKernel::Scalar);
    let width = 35;
    let taps = 7;
    let filter = values(width * taps, 8);
    let gpu_filter = d.vector(filter.clone()).unwrap();
    let mut gpu_state = d.conv_state(width, taps).unwrap();
    let mut cpu_state = c.conv_state(width, taps).unwrap();
    let mut start = 0;
    for count in [1, 5, 4, 17, 1] {
        let batch = Batch { start, count };
        let ids = cursor(&d, batch);
        let mut packed = values(count * width * 3, start);
        let mut device_packed = d.vector(packed.clone()).unwrap();
        let mut output = vec![0.0; count * width];
        let mut device_output = d.scratch(output.len()).unwrap();
        c.short_conv(
            &mut cpu_state,
            Sequence { batch, ids: &() },
            width,
            &filter,
            &mut packed,
            &mut output,
        )
        .unwrap();
        d.short_conv(
            &mut gpu_state,
            Sequence { batch, ids: &ids },
            width,
            &gpu_filter,
            &mut device_packed,
            &mut device_output,
        )
        .unwrap();
        close(&download(&device_output, output.len()), &output, 1e-6);
        close(&download(&device_packed, packed.len()), &packed, 0.0);
        start += count;
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn grouped_attention_and_window_match_scalar_across_appends() {
    let h = Heads {
        query: 4,
        kv: 2,
        width: 18,
    };
    let short = &[1, 3, 7, 1, 5][..];
    let long = &[128, 128, 1, 3, 1][..];
    let crossing = &[1, 299, 1, 3, 1][..];
    verify_attention(
        h,
        &[
            (24, None, short),
            (24, Some(4), short),
            (300, None, long),
            (300, Some(256), long),
            (512, Some(256), crossing),
        ],
    );
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn shared_attention_panels_respect_causal_tails_and_wrapped_history() {
    for query in [4, 8] {
        let h = Heads {
            query,
            kv: 2,
            width: 128,
        };
        verify_attention(
            h,
            &[
                (96, None, &[1, 33, 49, 1]),
                (96, Some(31), &[1, 33, 49, 1]),
                (300, None, &[1, 129, 129, 1]),
                (512, Some(256), &[1, 299, 37, 1]),
            ],
        );
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn long_attention_crosses_chunk_limits_and_fills_the_context() {
    // Generic attention, the long score buffer, and the block-wide merge
    // must all work with a populated global cache, not just its allocation.
    let counts = &[512, 512, 1, 17, 512, 512, 512, 512, 512, 493, 1];
    assert_eq!(counts.iter().sum::<usize>(), 4096);
    verify_attention(
        Heads {
            query: 2,
            kv: 1,
            width: 18,
        },
        &[(4096, None, counts), (4096, Some(256), counts)],
    );
    // Exercise the 128-wide panel and partial specializations beyond 32
    // merge chunks, with a short appended tail and a subsequent decode.
    let counts = &[512, 512, 1, 17, 512, 512, 1];
    verify_attention(
        Heads {
            query: 2,
            kv: 1,
            width: 128,
        },
        &[(4096, None, counts), (4096, Some(256), counts)],
    );
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn shared_attention_never_uses_masked_nonfinite_keys_or_values() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let h = Heads {
        query: 2,
        kv: 1,
        width: 128,
    };
    let batch = Batch {
        start: 0,
        count: 35,
    };
    let ids = cursor(&d, batch);
    let sequence = Sequence { batch, ids: &ids };
    let norm = d.vector(vec![1.0; h.width]).unwrap();
    let freq = d.vector(vec![0.125; h.width / 2]).unwrap();
    let mut rotations = d.rotation_buffer(batch.count * h.width / 2).unwrap();
    d.rotations(&freq, sequence, &mut rotations).unwrap();
    let gates = d.vector(vec![0.0; batch.count * h.query]).unwrap();
    let mut scores = d.attention_scratch(64, h).unwrap();
    let prefix = (batch.count - 1) * h.query_width();
    for window in [None, Some(31)] {
        let mut expected = Vec::new();
        for poison in [false, true] {
            let mut cache = d.kv_state_window(64, h, window).unwrap();
            let mut q = d.vector(values(batch.count * h.query_width(), 1)).unwrap();
            let mut kv = values(batch.count * h.kv_width(), 2);
            if poison {
                kv[(batch.count - 1) * h.kv_width()..].fill(f32::NAN);
            }
            let mut k = d.vector(kv.clone()).unwrap();
            let v = d.vector(kv).unwrap();
            let mut output = d.scratch(batch.count * h.query_width()).unwrap();
            d.attention(
                &mut cache,
                Attention {
                    sequence,
                    heads: h,
                    window,
                    epsilon: 1e-5,
                    q_norm: &norm,
                    k_norm: &norm,
                    rotations: &rotations,
                    q: &mut q,
                    k: &mut k,
                    v: &v,
                    gates: &gates,
                    output: &mut output,
                    scores: &mut scores,
                },
            )
            .unwrap();
            let actual = download(&output, batch.count * h.query_width());
            if poison {
                close(&actual[..prefix], &expected, 0.0);
                assert!(actual[prefix..].iter().all(|v| !v.is_finite()));
            } else {
                expected = actual[..prefix].to_vec();
            }
        }
    }
}

fn verify_attention(h: Heads, cases: &[(usize, Option<usize>, &[usize])]) {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let c = Cpu::serial(CpuKernel::Scalar);
    let q_norm = values(h.width, 5);
    let k_norm = values(h.width, 6);
    let frequencies: Vec<_> = (0..h.width / 2).map(|i| 0.9_f32.powi(i as i32)).collect();
    let d_q_norm = d.vector(q_norm.clone()).unwrap();
    let d_k_norm = d.vector(k_norm.clone()).unwrap();
    let d_freqs = d.vector(frequencies.clone()).unwrap();
    for &(context, window, counts) in cases {
        let mut cache = c.kv_state(context, h).unwrap();
        let mut d_cache = d.kv_state_window(context, h, window).unwrap();
        let capacity = window.map_or(context, |size| context.min(size));
        let stride = h.kv_width();
        let mut expected_keys = vec![0.0; context * stride];
        let mut expected_values = vec![0.0; context * stride];
        let mut start = 0;
        for &count in counts {
            let batch = Batch { start, count };
            let ids = cursor(&d, batch);
            let cpu_sequence = Sequence { batch, ids: &() };
            let gpu_sequence = Sequence { batch, ids: &ids };
            let mut q = values(count * h.query_width(), start + 1);
            let mut k = values(count * h.kv_width(), start + 2);
            let v = values(count * h.kv_width(), start + 3);
            let gates = values(count * h.query, start + 4);
            let mut d_q = d.vector(q.clone()).unwrap();
            let mut d_k = d.vector(k.clone()).unwrap();
            let d_v = d.vector(v.clone()).unwrap();
            let d_gates = d.vector(gates.clone()).unwrap();
            let mut out = vec![0.0; q.len()];
            let mut scores = vec![0.0; context];
            let mut d_out = d.scratch(q.len()).unwrap();
            let mut d_scores = d.attention_scratch(context, h).unwrap();
            let mut rotations = c.rotation_buffer(count * h.width / 2).unwrap();
            let mut d_rotations = d.rotation_buffer(count * h.width / 2).unwrap();
            c.rotations(&frequencies, cpu_sequence, &mut rotations)
                .unwrap();
            d.rotations(&d_freqs, gpu_sequence, &mut d_rotations)
                .unwrap();
            c.attention(
                &mut cache,
                Attention {
                    sequence: cpu_sequence,
                    heads: h,
                    window,
                    epsilon: 1e-5,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    rotations: &rotations,
                    q: &mut q,
                    k: &mut k,
                    v: &v,
                    gates: &gates,
                    output: &mut out,
                    scores: &mut scores,
                },
            )
            .unwrap();
            d.attention(
                &mut d_cache,
                Attention {
                    sequence: gpu_sequence,
                    heads: h,
                    window,
                    epsilon: 1e-5,
                    q_norm: &d_q_norm,
                    k_norm: &d_k_norm,
                    rotations: &d_rotations,
                    q: &mut d_q,
                    k: &mut d_k,
                    v: &d_v,
                    gates: &d_gates,
                    output: &mut d_out,
                    scores: &mut d_scores,
                },
            )
            .unwrap();
            close(&download(&d_q, q.len()), &q, 2e-6);
            close(&download(&d_k, k.len()), &k, 2e-6);
            close(&download(&d_out, out.len()), &out, 2e-6);
            let old = start * stride;
            let end = (start + count) * stride;
            expected_keys[old..end].copy_from_slice(&k);
            expected_values[old..end].copy_from_slice(&v);
            let keys = download(&d_cache.keys, capacity * stride);
            let stored_values = download(&d_cache.values, capacity * stride);
            for position in (start + count).saturating_sub(capacity)..start + count {
                let slot = if window.is_some() {
                    position % capacity
                } else {
                    position
                };
                let source = position * stride;
                let target = slot * stride;
                close(
                    &keys[target..target + stride],
                    &expected_keys[source..source + stride],
                    2e-6,
                );
                close(
                    &stored_values[target..target + stride],
                    &expected_values[source..source + stride],
                    0.0,
                );
            }
            start += count;
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn balanced_attention_and_elementwise_match_scalar() {
    use crate::CudaCompute;
    let d = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _guard = d.enter().unwrap();
    let c = Cpu::serial(CpuKernel::Scalar);

    // 1. Elementwise (norm, residual, add_residual_norm, swiglu) in Balanced profile.
    let width = 64usize;
    let count = 4usize;
    let mut cpu_x = values(count * width, 11);
    let mut cpu_b = values(count * width, 23);
    let w0 = values(width, 31);
    let w1 = values(width, 37);
    let mut cpu_out = vec![0.0; count * width];
    let mut gpu_x = d.vector(cpu_x.clone()).unwrap();
    let mut gpu_b = d.vector(cpu_b.clone()).unwrap();
    let gpu_w0 = d.vector(w0.clone()).unwrap();
    let gpu_w1 = d.vector(w1.clone()).unwrap();
    let mut gpu_out = d.scratch(count * width).unwrap();

    c.norm(&cpu_x, 0..count, &w0, 1e-5, &mut cpu_out).unwrap();
    d.norm(&gpu_x, 0..count, &gpu_w0, 1e-5, &mut gpu_out)
        .unwrap();
    close(&download(&gpu_out, cpu_out.len()), &cpu_out, 5e-5);

    c.residual_norm(
        &mut cpu_x,
        &mut cpu_b,
        [&w0, &w1],
        1e-5,
        count,
        &mut cpu_out,
    )
    .unwrap();
    d.residual_norm(
        &mut gpu_x,
        &mut gpu_b,
        [&gpu_w0, &gpu_w1],
        1e-5,
        count,
        &mut gpu_out,
    )
    .unwrap();
    close(&download(&gpu_x, cpu_x.len()), &cpu_x, 5e-5);
    close(&download(&gpu_out, cpu_out.len()), &cpu_out, 5e-5);

    let mut cpu_g = values(count * width, 41);
    let cpu_u = values(count * width, 43);
    let mut gpu_g = d.vector(cpu_g.clone()).unwrap();
    let gpu_u = d.vector(cpu_u.clone()).unwrap();
    c.swiglu(&mut cpu_g, &cpu_u, count * width).unwrap();
    d.swiglu(&mut gpu_g, &gpu_u, count * width).unwrap();
    close(&download(&gpu_g, cpu_g.len()), &cpu_g, 5e-5);

    // 2. Balanced TC F16 GQA + sliding-window attention vs CPU Scalar (prefill + decode + wrap).
    let h = Heads {
        query: 4,
        kv: 2,
        width: 64,
    };
    let q_norm = values(h.width, 5);
    let k_norm = values(h.width, 6);
    let freqs: Vec<_> = (0..h.width / 2).map(|i| 0.9_f32.powi(i as i32)).collect();
    let d_q_norm = d.vector(q_norm.clone()).unwrap();
    let d_k_norm = d.vector(k_norm.clone()).unwrap();
    let d_freqs = d.vector(freqs.clone()).unwrap();
    for (context, window, counts) in [
        (64usize, None, &[20usize, 1, 17, 1][..]),
        (64usize, Some(16), &[20usize, 1, 17, 1][..]),
    ] {
        let mut cache = c.kv_state(context, h).unwrap();
        let mut d_cache = d.kv_state_window(context, h, window).unwrap();
        let mut start = 0;
        for &n in counts {
            let batch = Batch { start, count: n };
            let ids = cursor(&d, batch);
            let mut q = values(n * h.query_width(), start + 1);
            let mut k = values(n * h.kv_width(), start + 2);
            let v = values(n * h.kv_width(), start + 3);
            let gates = values(n * h.query, start + 4);
            let mut d_q = d.vector(q.clone()).unwrap();
            let mut d_k = d.vector(k.clone()).unwrap();
            let d_v = d.vector(v.clone()).unwrap();
            let d_gates = d.vector(gates.clone()).unwrap();
            let mut out = vec![0.0; q.len()];
            let mut scores = vec![0.0; context];
            let mut d_out = d.scratch(q.len()).unwrap();
            let mut d_scores = d.attention_scratch(context, h).unwrap();
            let mut rot = c.rotation_buffer(n * h.width / 2).unwrap();
            let mut d_rot = d.rotation_buffer(n * h.width / 2).unwrap();
            c.rotations(&freqs, Sequence { batch, ids: &() }, &mut rot)
                .unwrap();
            d.rotations(&d_freqs, Sequence { batch, ids: &ids }, &mut d_rot)
                .unwrap();
            c.attention(
                &mut cache,
                Attention {
                    sequence: Sequence { batch, ids: &() },
                    heads: h,
                    window,
                    epsilon: 1e-5,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    rotations: &rot,
                    q: &mut q,
                    k: &mut k,
                    v: &v,
                    gates: &gates,
                    output: &mut out,
                    scores: &mut scores,
                },
            )
            .unwrap();
            d.attention(
                &mut d_cache,
                Attention {
                    sequence: Sequence { batch, ids: &ids },
                    heads: h,
                    window,
                    epsilon: 1e-5,
                    q_norm: &d_q_norm,
                    k_norm: &d_k_norm,
                    rotations: &d_rot,
                    q: &mut d_q,
                    k: &mut d_k,
                    v: &d_v,
                    gates: &d_gates,
                    output: &mut d_out,
                    scores: &mut d_scores,
                },
            )
            .unwrap();
            close(&download(&d_out, out.len()), &out, 5e-3);
            start += n;
        }
    }
}
