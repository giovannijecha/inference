//! Long Q16 K reductions, including uneven block splits.
use super::{close, download, encoded, quantized::scalar, values};
use crate::{
    CudaCompute,
    cuda::Cuda,
    ops::{Ops, WeightType},
};

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn long_q16_reductions_preserve_declared_block_arithmetic() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let rows = 32;
    for columns in [4096, 4128] {
        let bytes = encoded(WeightType::Q8_0, columns, rows);
        let matrix = d
            .matrix(WeightType::Q8_0, columns, rows, bytes.clone())
            .unwrap();
        for count in [1, 64, 192] {
            let mut source: Vec<_> = values(columns * count, count)
                .into_iter()
                .map(|v| v * 0.0625)
                .collect();
            source[32..64].fill(1e-35);
            let input = d.projection_input(columns, count).unwrap();
            input.upload_f32(&source).unwrap();
            let mut output = d.scratch(count * rows).unwrap();
            d.project(&matrix, &input, &mut output, count).unwrap();
            close(
                &download(&output, count * rows),
                &scalar(&bytes, &source, columns, rows),
                5e-4,
            );
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn long_vector_certification_checks_every_assigned_block() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let (columns, rows) = (4128, 4096);
    let blocks = columns / 32;
    let selected = |index| {
        let mut bytes = Vec::with_capacity(rows * blocks * 34);
        for _ in 0..rows {
            for block in 0..blocks {
                bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
                let mut coefficients = [0; 32];
                coefficients[0] = u8::from(block == index);
                bytes.extend_from_slice(&coefficients);
            }
        }
        d.matrix(WeightType::Q8_0, columns, rows, bytes).unwrap()
    };
    let gate = selected(0);
    let up = selected(blocks - 1);
    let mut source = vec![0.0; columns];
    source[0] = 1.0;
    source[columns - 32] = 1e30;
    let input = d.projection_input(columns, 1).unwrap();
    input.upload_f32(&source).unwrap();
    let mut output = d.projection_input(rows, 1).unwrap();
    d.project(&up, &input, &mut output, 1).unwrap();
    assert_eq!(download(&output, rows), vec![1e30; rows]);

    let mut panel = d.scratch(rows).unwrap();
    d.gated_projection([&gate, &up], &input, &mut output, &mut panel, 1, rows)
        .unwrap();
    let expected = 1e30_f32 / (1.0 + (-1.0_f32).exp());
    assert!(
        download(&output, rows)
            .iter()
            .all(|value| (value - expected).abs() < 1e-6 * expected)
    );
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn tiled_q16_reconstructs_extreme_signed_plane_dots_in_i32() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let columns = 32;
    for (rows, count) in [(32, 128), (4096, 256)] {
        let bytes: Vec<_> = (0..rows)
            .flat_map(|row| {
                0x3c00_u16.to_le_bytes().into_iter().chain(
                    (0..columns)
                        .map(move |column| [-128_i8, 127, -127, 64, 0][(row + column) % 5] as u8),
                )
            })
            .collect();
        let matrix = d
            .matrix(WeightType::Q8_0, columns, rows, bytes.clone())
            .unwrap();
        let source: Vec<_> = (0..count * columns)
            .map(|i| [32639.0, -32639.0, 128.0, -129.0, 32511.0, -32511.0][i % 6])
            .collect();
        let input = d.projection_input(columns, count).unwrap();
        input.upload_f32(&source).unwrap();
        let mut output = d.scratch(count * rows).unwrap();
        d.project(&matrix, &input, &mut output, count).unwrap();
        assert_eq!(
            download(&output, count * rows),
            scalar(&bytes, &source, columns, rows)
        );
    }
}
