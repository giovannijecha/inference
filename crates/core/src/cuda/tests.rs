//! On-device checks against the unchanged CPU numerical oracle.

use super::{Cuda, buffer::Buffer};
use crate::{
    CpuKernel,
    cpu::{self, Cpu, Matrix as CpuMatrix},
    ops::{Attention, Batch, Heads, Ops, Sequence, WeightType},
};

fn gpu() -> Cuda {
    Cuda::open(0).expect("verified CUDA device")
}

fn cursor(device: &Cuda, batch: Batch) -> Buffer {
    let mut ids = device.ids(batch.count).unwrap();
    device
        .prepare_batch(batch, &vec![0; batch.count], &mut ids)
        .unwrap();
    ids
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + seed * 23) % 101) as f32 - 50.0) / 51.0)
        .collect()
}

fn download(buffer: &Buffer, len: usize) -> Vec<f32> {
    let mut result = vec![0.0; len];
    buffer.download_f32(&mut result).unwrap();
    result
}

fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance,
            "element {i}: {a} vs {b}, tolerance {tolerance}"
        );
    }
}

fn encoded(kind: WeightType, columns: usize, rows: usize) -> Vec<u8> {
    match kind {
        WeightType::F32 => values(columns * rows, 1)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        WeightType::Q8_0 => (0..columns / 32 * rows)
            .flat_map(|block| {
                let scale = [0x3000_u16, 0x3400, 0x2c00][block % 3];
                scale
                    .to_le_bytes()
                    .into_iter()
                    .chain((0..32).map(move |i| (((block * 7 + i * 13) % 63) as i8 - 31) as u8))
            })
            .collect(),
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn projections_and_embedding_match_scalar() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    for (kind, columns) in [(WeightType::F32, 37), (WeightType::Q8_0, 96)] {
        let rows = 39;
        let bytes = encoded(kind, columns, rows);
        let oracle = CpuMatrix::new(kind, columns, bytes.clone(), CpuKernel::Scalar).unwrap();
        let matrix = d.matrix(kind, columns, rows, bytes).unwrap();
        for count in [1, 2, 32, 33, 65] {
            let source = values(count * columns, count);
            let input = d.vector(source.clone()).unwrap();
            let mut output = d.scratch(count * rows).unwrap();
            let mut expected = vec![0.0; count * rows];
            for (from, to) in source
                .chunks_exact(columns)
                .zip(expected.chunks_exact_mut(rows))
            {
                oracle.project(from, to);
            }
            d.project(&matrix, &input, &mut output, count).unwrap();
            close(&download(&output, expected.len()), &expected, 5e-5);
        }
        let every_row: Vec<_> = (0..rows as u32).collect();
        for tokens in [&[13_u32][..], &[0, 7, 38][..], &every_row] {
            let mut output = d.scratch(tokens.len() * columns).unwrap();
            let mut ids = d.ids(tokens.len()).unwrap();
            d.prepare_batch(
                Batch {
                    start: 0,
                    count: tokens.len(),
                },
                tokens,
                &mut ids,
            )
            .unwrap();
            let mut expected = vec![0.0; tokens.len() * columns];
            for (&id, row) in tokens.iter().zip(expected.chunks_exact_mut(columns)) {
                oracle.read_row(id as usize, row);
            }
            d.embedding(&matrix, columns, tokens, &ids, &mut output)
                .unwrap();
            close(&download(&output, expected.len()), &expected, 0.0);
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn compensated_projection_keeps_tiny_and_extreme_f32_values() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let columns = 32;
    let rows = 4;
    let count = 8;
    let bytes: Vec<_> = (0..rows)
        .flat_map(|row| {
            0x3c00_u16
                .to_le_bytes()
                .into_iter()
                .chain((0..columns).map(move |column| u8::from(column == row)))
        })
        .collect();
    let oracle =
        CpuMatrix::new(WeightType::Q8_0, columns, bytes.clone(), CpuKernel::Scalar).unwrap();
    let matrix = d.matrix(WeightType::Q8_0, columns, rows, bytes).unwrap();
    let mut source = vec![0.0; count * columns];
    for (i, row) in source.chunks_exact_mut(columns).enumerate() {
        row[..4].copy_from_slice(&match i {
            0 => [1.0, 1e-20, f32::from_bits(1), -1e-16],
            1 => [f32::MIN_POSITIVE, -f32::from_bits(1), 1e-38, 0.0],
            2 => [f32::MAX, 1.0, 1e-20, -1.0],
            3 => [-1.0, 1e-20, -f32::from_bits(1), 1e-16],
            _ => [0.0, -2.0, 0.125, 3.75],
        });
    }
    let input = d.vector(source.clone()).unwrap();
    let mut output = d.scratch(count * rows).unwrap();
    d.project(&matrix, &input, &mut output, count).unwrap();
    let mut expected = vec![0.0; count * rows];
    for (from, to) in source
        .chunks_exact(columns)
        .zip(expected.chunks_exact_mut(rows))
    {
        oracle.project(from, to);
    }
    close(&download(&output, expected.len()), &expected, 0.0);
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn fused_projections_match_separate_device_operations() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let columns = 96;
    let matrices = [39, 7, 19, 27].map(|rows| {
        d.matrix(
            WeightType::Q8_0,
            columns,
            rows,
            encoded(WeightType::Q8_0, columns, rows),
        )
        .unwrap()
    });
    for count in [1, 9, 32] {
        let input = d.vector(values(count * columns, 11)).unwrap();
        let mut outputs = matrices
            .each_ref()
            .map(|m| d.scratch(count * m.rows).unwrap());
        let [a, b, c, e] = &mut outputs;
        d.project_group(matrices.each_ref(), &input, [a, b, c, e], count)
            .unwrap();
        for (matrix, output) in matrices.iter().zip(&outputs) {
            let mut separate = d.scratch(count * matrix.rows).unwrap();
            d.project(matrix, &input, &mut separate, count).unwrap();
            close(
                &download(output, count * matrix.rows),
                &download(&separate, count * matrix.rows),
                0.0,
            );
        }
        let matrix = &matrices[0];
        let len = count * matrix.rows;
        let mut gate = d.scratch(len).unwrap();
        let mut up = d.scratch(len).unwrap();
        let mut separate = d.scratch(len).unwrap();
        d.project(matrix, &input, &mut separate, count).unwrap();
        d.project(matrix, &input, &mut up, count).unwrap();
        d.swiglu(&mut separate, &up, len).unwrap();
        d.gated_projection([matrix, matrix], &input, &mut gate, &mut up, count, len)
            .unwrap();
        close(&download(&gate, len), &download(&separate, len), 0.0);
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn normalization_residual_activation_and_rotary_match_scalar() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let width = 137;
    let source = values(width * 3, 2);
    let weights = values(width, 3);
    let gpu_weights = d.vector(weights.clone()).unwrap();
    let mut input = d.vector(source.clone()).unwrap();
    let mut output = d.scratch(2 * width).unwrap();
    let mut expected = vec![0.0; 2 * width];
    let epsilon = 1e-5;
    for (from, to) in source[width..]
        .chunks_exact(width)
        .zip(expected.chunks_exact_mut(width))
    {
        cpu::rms_norm(from, &weights, epsilon, to);
    }
    d.norm(&input, 1..3, &gpu_weights, epsilon, &mut output)
        .unwrap();
    close(&download(&output, expected.len()), &expected, 1e-6);

    let mut branch = values(width * 3, 4);
    let mut gpu_branch = d.vector(branch.clone()).unwrap();
    let mut residual = source;
    cpu::rms_norm_heads(&mut branch, &weights, epsilon);
    cpu::add_in_place(&mut residual, &branch);
    d.residual(&mut input, &mut gpu_branch, &gpu_weights, epsilon, 3)
        .unwrap();
    close(&download(&input, residual.len()), &residual, 2e-6);
    close(&download(&gpu_branch, branch.len()), &branch, 1e-6);

    let source = values(width * 3, 9);
    let branch = values(width * 3, 10);
    let mut separate_input = d.vector(source.clone()).unwrap();
    let mut separate_branch = d.vector(branch.clone()).unwrap();
    let mut separate_norm = d.scratch(width * 3).unwrap();
    d.residual(
        &mut separate_input,
        &mut separate_branch,
        &gpu_weights,
        epsilon,
        3,
    )
    .unwrap();
    d.norm(
        &separate_input,
        0..3,
        &gpu_weights,
        epsilon,
        &mut separate_norm,
    )
    .unwrap();
    let mut fused_input = d.vector(source).unwrap();
    let mut fused_branch = d.vector(branch).unwrap();
    let mut fused_norm = d.scratch(width * 3).unwrap();
    d.residual_norm(
        &mut fused_input,
        &mut fused_branch,
        [&gpu_weights, &gpu_weights],
        epsilon,
        3,
        &mut fused_norm,
    )
    .unwrap();
    close(
        &download(&fused_input, width * 3),
        &download(&separate_input, width * 3),
        0.0,
    );
    close(
        &download(&fused_branch, width * 3),
        &download(&separate_branch, width * 3),
        0.0,
    );
    close(
        &download(&fused_norm, width * 3),
        &download(&separate_norm, width * 3),
        0.0,
    );

    let mut gate: Vec<_> = values(513, 7).into_iter().map(|v| v * 8.0).collect();
    let up = values(513, 10);
    let mut gpu_gate = d.vector(gate.clone()).unwrap();
    let gpu_up = d.vector(up.clone()).unwrap();
    cpu::swiglu(&mut gate, &up);
    d.swiglu(&mut gpu_gate, &gpu_up, gate.len()).unwrap();
    close(&download(&gpu_gate, gate.len()), &gate, 2e-6);

    let frequencies = vec![1.0, 0.91, 0.231, 0.01, 0.00031];
    let gpu_freqs = d.vector(frequencies.clone()).unwrap();
    let batch = Batch {
        start: 1020,
        count: 4,
    };
    let mut rotations = d.rotation_buffer(batch.count * frequencies.len()).unwrap();
    let expected: Vec<_> = (batch.start..batch.start + batch.count)
        .flat_map(|position| {
            frequencies.iter().flat_map(move |&f| {
                let (sin, cos) = (position as f32 * f).sin_cos();
                [sin, cos]
            })
        })
        .collect();
    let ids = cursor(&d, batch);
    d.rotations(&gpu_freqs, Sequence { batch, ids: &ids }, &mut rotations)
        .unwrap();
    close(&download(&rotations, expected.len()), &expected, 1e-6);
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn causal_convolution_preserves_history_across_batches() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let c = Cpu(CpuKernel::Scalar);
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
    let d = gpu();
    let _guard = d.enter().unwrap();
    let c = Cpu(CpuKernel::Scalar);
    let h = Heads {
        query: 4,
        kv: 2,
        width: 18,
    };
    let context = 24;
    let q_norm = values(h.width, 5);
    let k_norm = values(h.width, 6);
    let frequencies: Vec<_> = (0..h.width / 2).map(|i| 0.9_f32.powi(i as i32)).collect();
    let d_q_norm = d.vector(q_norm.clone()).unwrap();
    let d_k_norm = d.vector(k_norm.clone()).unwrap();
    let d_freqs = d.vector(frequencies.clone()).unwrap();
    for window in [None, Some(4)] {
        let mut cache = c.kv_state(context, h).unwrap();
        let mut d_cache = d.kv_state(context, h).unwrap();
        let mut start = 0;
        for count in [1, 3, 7, 1, 5] {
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
            let mut d_scores = d.scratch(context).unwrap();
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
            let old = start * h.kv_width();
            let end = (start + count) * h.kv_width();
            close(&download(&d_cache.keys, end)[old..], &k, 2e-6);
            close(&download(&d_cache.values, end)[old..], &v, 0.0);
            start += count;
        }
    }
}
