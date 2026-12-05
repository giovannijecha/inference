//! Independent scalar calculation for the declared 16-bit activation profile.

use super::{Buffer, close, download, encoded, values};
use crate::{
    CudaCompute,
    cuda::Cuda,
    ops::{Ops, WeightType},
};

struct FixedBlock {
    scale: f32,
    digits: [i32; 32],
}

fn fixed_block(values: &[f32]) -> Option<FixedBlock> {
    if values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let maximum = values.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if maximum == 0.0 {
        return Some(FixedBlock {
            scale: 0.0,
            digits: [0; 32],
        });
    }
    let exponent = ((maximum.to_bits() >> 23) & 255) as i32 - 127;
    if !(-90..=90).contains(&exponent) {
        return None;
    }
    let scale = maximum / 32639.0;
    let inverse = 1.0 / scale;
    if !scale.is_normal() || !inverse.is_normal() {
        return None;
    }
    Some(FixedBlock {
        scale,
        digits: std::array::from_fn(|i| {
            (values[i] * inverse)
                .round_ties_even()
                .clamp(-32639.0, 32639.0) as i32
        }),
    })
}

pub(super) fn scalar(bytes: &[u8], input: &[f32], columns: usize, rows: usize) -> Vec<f32> {
    let blocks = columns / 32;
    input
        .chunks_exact(columns)
        .flat_map(|token| {
            (0..rows).map(move |row| {
                let mut sum = 0.0;
                for (block, values) in token.chunks_exact(32).enumerate() {
                    let raw = &bytes[(row * blocks + block) * 34..][..34];
                    let scale = match u16::from_le_bytes([raw[0], raw[1]]) {
                        0x3000 => 0.125,
                        0x3400 => 0.25,
                        0x2c00 => 0.0625,
                        0x3c00 => 1.0,
                        _ => unreachable!("test scale"),
                    };
                    let dot = if let Some(p) = fixed_block(values) {
                        let integer: i32 = raw[2..]
                            .iter()
                            .zip(p.digits)
                            .map(|(&w, x)| w as i8 as i32 * x)
                            .sum();
                        integer as f32 * p.scale
                    } else {
                        raw[2..]
                            .iter()
                            .zip(values)
                            .map(|(&w, &x)| w as i8 as f32 * x)
                            .sum()
                    };
                    sum += scale * dot;
                }
                sum
            })
        })
        .collect()
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn two_component_projection_matches_declared_scalar_arithmetic() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let columns = 96;
    for rows in [39, 64] {
        let bytes = encoded(WeightType::Q8_0, columns, rows);
        let matrix = d
            .matrix(WeightType::Q8_0, columns, rows, bytes.clone())
            .unwrap();
        for count in [1, 2, 7, 32, 33, 65, 128] {
            let mut source = values(count * columns, count);
            source[..32].fill(0.0);
            source[32..64].fill(1e-35); // explicitly flagged F32 block
            let input = d.projection_input(columns, count).unwrap();
            input.upload_f32(&source).unwrap();
            let mut output = d.scratch(count * rows).unwrap();
            d.project(&matrix, &input, &mut output, count).unwrap();
            close(
                &download(&output, count * rows),
                &scalar(&bytes, &source, columns, rows),
                5e-5,
            );
            let mut gate = d.scratch(count * rows).unwrap();
            let mut up = d.scratch(count * rows).unwrap();
            d.project(&matrix, &input, &mut up, count).unwrap();
            d.swiglu(&mut output, &up, count * rows).unwrap();
            d.gated_projection(
                [&matrix, &matrix],
                &input,
                &mut gate,
                &mut up,
                count,
                count * rows,
            )
            .unwrap();
            close(
                &download(&gate, count * rows),
                &download(&output, count * rows),
                0.0,
            );
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn two_component_exceptional_blocks_keep_f32_and_nonfinite_inputs() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let columns = 32;
    for rows in [16, 32] {
        let bytes: Vec<_> = (0..rows)
            .flat_map(|row| {
                0x3c00_u16
                    .to_le_bytes()
                    .into_iter()
                    .chain((0..columns).map(move |column| u8::from(column == row)))
            })
            .collect();
        let matrix = d
            .matrix(WeightType::Q8_0, columns, rows, bytes.clone())
            .unwrap();
        for count in [1, 32, 64, 65, 128] {
            let mut source = vec![0.0; count * columns];
            // Exercise both checked and unchecked token tiles, including
            // the final tile and padded token shapes.
            for token in [0, count - 1] {
                source[token * columns..][..4].copy_from_slice(&[
                    f32::MAX,
                    1e-30,
                    -f32::from_bits(1),
                    1.0,
                ]);
            }
            let input = d.projection_input(columns, count).unwrap();
            input.upload_f32(&source).unwrap();
            let mut output = d.scratch(count * rows).unwrap();
            d.project(&matrix, &input, &mut output, count).unwrap();
            close(
                &download(&output, count * rows),
                &scalar(&bytes, &source, columns, rows),
                0.0,
            );
            source[0] = f32::NAN;
            input.upload_f32(&source).unwrap();
            d.project(&matrix, &input, &mut output, count).unwrap();
            let actual = download(&output, count * rows);
            assert!(actual[..rows].iter().all(|x| !x.is_finite()));
            assert!(actual[rows..].iter().all(|x| x.is_finite()));
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn fused_batch_corrects_exceptional_gate_values_before_swiglu() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let (columns, rows, count) = (64, 32, 64);
    let selector = |selected| {
        (0..rows)
            .flat_map(|_| {
                (0..2).flat_map(move |block| {
                    0x3000_u16
                        .to_le_bytes()
                        .into_iter()
                        .chain((0..32).map(move |i| u8::from(block == selected && i == 0)))
                })
            })
            .collect::<Vec<_>>()
    };
    let gate_bytes = selector(0);
    let up_bytes = selector(1);
    let gate = d
        .matrix(WeightType::Q8_0, columns, rows, gate_bytes.clone())
        .unwrap();
    let up = d
        .matrix(WeightType::Q8_0, columns, rows, up_bytes.clone())
        .unwrap();
    let mut source = vec![0.0; count * columns];
    for token in source.chunks_exact_mut(columns) {
        token[0] = 1.0;
        token[32] = 2.0;
    }
    source[(count - 1) * columns] = 1e30;
    let x = d.projection_input(columns, count).unwrap();
    x.upload_f32(&source).unwrap();
    let mut y = d.scratch(count * rows).unwrap();
    let mut panel = d.scratch(rows).unwrap();
    d.gated_projection([&gate, &up], &x, &mut y, &mut panel, count, count * rows)
        .unwrap();
    let actual = download(&y, count * rows);
    let g = scalar(&gate_bytes, &source, columns, rows);
    let u = scalar(&up_bytes, &source, columns, rows);
    for ((actual, gate), up) in actual.iter().zip(g).zip(u) {
        let expected = (gate / (1.0 + (-gate).exp())) * up;
        assert!((actual - expected).abs() <= 1e-6 * expected.abs() + 1e-7);
    }
    assert!(actual[(count - 1) * rows] > 1e28);
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn two_component_group_reuses_only_the_current_vector() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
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
        let input = d.projection_input(columns, count).unwrap();
        input.upload_f32(&values(count * columns, 13)).unwrap();
        let mut outputs = matrices
            .each_ref()
            .map(|m| d.scratch(count * m.rows).unwrap());
        let [a, b, c, e] = &mut outputs;
        d.project_group(matrices.each_ref(), &input, [a, b, c, e], count)
            .unwrap();
        for (matrix, actual) in matrices.iter().zip(&outputs) {
            let len = count * matrix.rows;
            let mut expected = d.scratch(len).unwrap();
            d.project(matrix, &input, &mut expected, count).unwrap();
            close(&download(actual, len), &download(&expected, len), 0.0);
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn normalized_vector_encoding_matches_separate_packing() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let width = 96;
    let matrix = d
        .matrix(
            WeightType::Q8_0,
            width,
            width,
            encoded(WeightType::Q8_0, width, width),
        )
        .unwrap();
    let source = values(width, 9);
    let weights = values(width, 10);
    let input = d.vector(source.clone()).unwrap();
    let norms = d.vector(weights.clone()).unwrap();
    let mut fused = d.normalized_input(width, 1).unwrap();
    let mut separate = d.projection_input(width, 1).unwrap();
    d.norm(&input, 0..1, &norms, 1e-5, &mut fused).unwrap();
    d.norm(&input, 0..1, &norms, 1e-5, &mut separate).unwrap();
    let mut scalar = vec![0.0; width];
    crate::cpu::rms_norm(&source, &weights, 1e-5, &mut scalar);
    close(&download(&fused, width), &scalar, 1e-6);
    let mut a = d.scratch(width).unwrap();
    let mut b = d.scratch(width).unwrap();
    d.project(&matrix, &fused, &mut a, 1).unwrap();
    d.project(&matrix, &separate, &mut b, 1).unwrap();
    close(&download(&a, width), &download(&b, width), 0.0);

    let mut left = d.vector(source.clone()).unwrap();
    let mut right = d.vector(source).unwrap();
    let branch = values(width, 11);
    let mut l = d.vector(branch.clone()).unwrap();
    let mut r = d.vector(branch).unwrap();
    d.residual_norm(&mut left, &mut l, [&norms, &norms], 1e-5, 1, &mut fused)
        .unwrap();
    d.residual(&mut right, &mut r, &norms, 1e-5, 1).unwrap();
    d.norm(&right, 0..1, &norms, 1e-5, &mut separate).unwrap();
    close(&download(&fused, width), &download(&separate, width), 0.0);
    d.project(&matrix, &fused, &mut a, 1).unwrap();
    d.project(&matrix, &separate, &mut b, 1).unwrap();
    close(&download(&a, width), &download(&b, width), 0.0);
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn normalized_batch_encoding_matches_separate_packing_across_populated_sizes() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let (width, rows) = (96, 64);
    let matrix = d
        .matrix(
            WeightType::Q8_0,
            width,
            rows,
            encoded(WeightType::Q8_0, width, rows),
        )
        .unwrap();
    let mut weights = values(width, 7);
    weights[..32].fill(1e-35); // exercise exceptional batch flags as well
    let pre = d.vector(weights).unwrap();
    let post = d.vector(values(width, 11)).unwrap();
    let mut fused = d.normalized_input(width, 128).unwrap();
    let mut separate = d.projection_input(width, 128).unwrap();
    for count in [8, 64, 65, 128, 32] {
        let source = values(width * count, count);
        let input = d.vector(source.clone()).unwrap();
        d.norm(&input, 0..count, &pre, 1e-5, &mut fused).unwrap();
        d.norm(&input, 0..count, &pre, 1e-5, &mut separate).unwrap();
        let verify = |fused: &Buffer, separate: &Buffer| {
            close(
                &download(fused, count * width),
                &download(separate, count * width),
                0.0,
            );
            let mut a = d.scratch(count * rows).unwrap();
            let mut b = d.scratch(count * rows).unwrap();
            d.project(&matrix, fused, &mut a, count).unwrap();
            d.project(&matrix, separate, &mut b, count).unwrap();
            close(
                &download(&a, count * rows),
                &download(&b, count * rows),
                0.0,
            );
        };
        verify(&fused, &separate);
        let branch = values(width * count, 19);
        let mut left = d.vector(source.clone()).unwrap();
        let mut right = d.vector(source).unwrap();
        let mut l = d.vector(branch.clone()).unwrap();
        let mut r = d.vector(branch).unwrap();
        d.residual_norm(&mut left, &mut l, [&post, &pre], 1e-5, count, &mut fused)
            .unwrap();
        d.residual_norm(
            &mut right,
            &mut r,
            [&post, &pre],
            1e-5,
            count,
            &mut separate,
        )
        .unwrap();
        verify(&fused, &separate);
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn wide_single_row_norm_preserves_f32_and_its_encoding() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let width = 2048;
    let source = values(width, 23);
    let branch = values(width, 31);
    let weights = values(width, 34);
    let mut input = d.vector(source.clone()).unwrap();
    let mut device_branch = d.vector(branch.clone()).unwrap();
    let norm = d.vector(weights.clone()).unwrap();
    let mut output = d.normalized_input(width, 1).unwrap();
    let mut expected = vec![0.0; width];
    crate::cpu::rms_norm(&source, &weights, 1e-5, &mut expected);
    d.norm(&input, 0..1, &norm, 1e-5, &mut output).unwrap();
    close(&download(&output, width), &expected, 3e-6);
    let mut normalized_branch = vec![0.0; width];
    crate::cpu::rms_norm(&branch, &weights, 1e-5, &mut normalized_branch);
    let combined: Vec<_> = source
        .iter()
        .zip(&normalized_branch)
        .map(|(a, b)| a + b)
        .collect();
    crate::cpu::rms_norm(&combined, &weights, 1e-5, &mut expected);
    d.residual_norm(
        &mut input,
        &mut device_branch,
        [&norm, &norm],
        1e-5,
        1,
        &mut output,
    )
    .unwrap();
    close(&download(&input, width), &combined, 3e-6);
    let actual = download(&output, width);
    close(&actual, &expected, 3e-6);
    let matrix = d
        .matrix(
            WeightType::Q8_0,
            width,
            32,
            encoded(WeightType::Q8_0, width, 32),
        )
        .unwrap();
    let plain = d.projection_input(width, 1).unwrap();
    plain.upload_f32(&actual).unwrap();
    let mut fused_result = d.scratch(32).unwrap();
    let mut plain_result = d.scratch(32).unwrap();
    d.project(&matrix, &output, &mut fused_result, 1).unwrap();
    d.project(&matrix, &plain, &mut plain_result, 1).unwrap();
    close(
        &download(&fused_result, 32),
        &download(&plain_result, 32),
        0.0,
    );
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn gated_vector_encodes_its_complete_f32_output() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    for (columns, rows) in [(96, 64), (1024, 4096)] {
        let matrix = d
            .matrix(
                WeightType::Q8_0,
                columns,
                rows,
                encoded(WeightType::Q8_0, columns, rows),
            )
            .unwrap();
        let down = d
            .matrix(
                WeightType::Q8_0,
                rows,
                columns,
                encoded(WeightType::Q8_0, rows, columns),
            )
            .unwrap();
        let input = d.projection_input(columns, 1).unwrap();
        let source: Vec<_> = values(columns, 19)
            .into_iter()
            .map(|v| v * 0.0625)
            .collect();
        input.upload_f32(&source).unwrap();
        let mut fused = d.projection_input(rows, 1).unwrap();
        let mut up = d.scratch(rows).unwrap();
        d.gated_projection([&matrix, &matrix], &input, &mut fused, &mut up, 1, rows)
            .unwrap();
        assert!(fused.producer_encoded());
        let mut separate_gate = d.scratch(rows).unwrap();
        d.project(&matrix, &input, &mut separate_gate, 1).unwrap();
        d.project(&matrix, &input, &mut up, 1).unwrap();
        d.swiglu(&mut separate_gate, &up, rows).unwrap();
        let host = download(&fused, rows);
        close(&host, &download(&separate_gate, rows), 1e-4);
        let plain = d.projection_input(rows, 1).unwrap();
        plain.upload_f32(&host).unwrap();
        let mut a = d.scratch(columns).unwrap();
        let mut b = d.scratch(columns).unwrap();
        d.project(&down, &fused, &mut a, 1).unwrap();
        d.project(&down, &plain, &mut b, 1).unwrap();
        close(&download(&a, columns), &download(&b, columns), 0.0);
    }
}
