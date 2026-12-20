//! Original encoded CUDA kernels compared with the CPU scalar oracle.

use super::{Cuda, download, gpu, values};
use crate::cuda::{
    Matrix,
    device::{
        buffer::Buffer,
        dispatch::{dim, launch},
    },
};
use crate::{
    CpuKernel, CudaCompute,
    cpu::Matrix as CpuMatrix,
    ops::{Batch, Ops, WeightType},
};

fn block(kind: WeightType, seed: usize) -> Vec<u8> {
    match kind {
        WeightType::Bf16 => {
            (((seed % 17) as f32 - 8.0) / 8.0).to_bits().to_le_bytes()[2..].to_vec()
        }
        WeightType::Q5_0 => {
            let mut raw = vec![0; 22];
            raw[..2].copy_from_slice(&0x3400_u16.to_le_bytes());
            raw[2..6].copy_from_slice(&(0xa569_3c81_u32.rotate_left(seed as u32)).to_le_bytes());
            for (i, code) in raw[6..].iter_mut().enumerate() {
                *code = (((seed + i * 3) % 16) | (((seed * 7 + i * 5) % 16) << 4)) as u8;
            }
            raw
        }
        WeightType::Q4K => {
            let mut raw = vec![0; 144];
            raw[..4].copy_from_slice(&[0x00, 0x30, 0x00, 0x2c]);
            for (i, code) in raw[4..].iter_mut().enumerate() {
                *code = ((seed * 31 + i * 17 + 3) % 256) as u8;
            }
            raw
        }
        WeightType::Q6K => {
            let mut raw = vec![0; 210];
            for (i, code) in raw[..192].iter_mut().enumerate() {
                *code = ((seed * 23 + i * 29 + 7) % 256) as u8;
            }
            for (i, scale) in raw[192..208].iter_mut().enumerate() {
                *scale = (((seed + i * 5) % 17) as i8 - 8) as u8;
            }
            raw[208..].copy_from_slice(&0x2c00_u16.to_le_bytes());
            raw
        }
        _ => unreachable!("encoded matrix fixture"),
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn mixed_encoded_weight_batch_preserves_projection_in_balanced_mode() {
    let device = Cuda::open(0, CudaCompute::Balanced).unwrap();
    let _guard = device.enter().unwrap();
    device.begin_weights().unwrap();
    let a_bytes = matrix_bytes(WeightType::Q5_0, 96, 7);
    let b_bytes = matrix_bytes(WeightType::Bf16, 37, 5);
    let a = device
        .matrix(WeightType::Q5_0, 96, 7, a_bytes.clone())
        .unwrap();
    let b = device
        .matrix(WeightType::Bf16, 37, 5, b_bytes.clone())
        .unwrap();
    device.finish_weights().unwrap();
    for (kind, columns, rows, bytes, matrix) in [
        (WeightType::Q5_0, 96, 7, a_bytes, &a),
        (WeightType::Bf16, 37, 5, b_bytes, &b),
    ] {
        let oracle = CpuMatrix::new(kind, columns, bytes, CpuKernel::Scalar).unwrap();
        let source = values(2 * columns, 23);
        let input = device.vector(source.clone()).unwrap();
        let mut out = device.scratch(2 * rows).unwrap();
        device.project(matrix, &input, &mut out, 2).unwrap();
        let mut expected = vec![0.0; 2 * rows];
        for (x, y) in source
            .chunks_exact(columns)
            .zip(expected.chunks_exact_mut(rows))
        {
            oracle.project(x, y);
        }
        for (&actual, &reference) in download(&out, expected.len()).iter().zip(&expected) {
            assert!((actual - reference).abs() <= 1e-4 * reference.abs().max(1.0));
        }
    }
    assert!(device.matrix(WeightType::Q5_0, 32, 1, vec![0; 21]).is_err());
}

fn matrix_bytes(kind: WeightType, columns: usize, rows: usize) -> Vec<u8> {
    let blocks = columns / kind.block().0;
    (0..rows * blocks)
        .flat_map(|i| block(kind, i + i / blocks * 13))
        .collect()
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn encoded_matrices_match_scalar_gather_and_projection() {
    let device = gpu();
    let _guard = device.enter().unwrap();
    for (kind, columns) in [
        (WeightType::Bf16, 37),
        (WeightType::Bf16, 512),
        (WeightType::Q5_0, 96),
        (WeightType::Q5_0, 512),
        (WeightType::Q4K, 512),
        (WeightType::Q6K, 512),
    ] {
        let rows = 39;
        let bytes = matrix_bytes(kind, columns, rows);
        let oracle = CpuMatrix::new(kind, columns, bytes.clone(), CpuKernel::Scalar).unwrap();
        let matrix = device.matrix(kind, columns, rows, bytes).unwrap();
        let selected = [0_u32, 7, 17, 38];
        for tokens in [&selected[..], &(0..rows as u32).collect::<Vec<_>>()[..]] {
            let mut ids = device.ids(tokens.len()).unwrap();
            device
                .prepare_batch(
                    Batch {
                        start: 0,
                        count: tokens.len(),
                    },
                    tokens,
                    &mut ids,
                )
                .unwrap();
            let mut out = device.scratch(tokens.len() * columns).unwrap();
            device
                .embedding(&matrix, columns, tokens, &ids, &mut out)
                .unwrap();
            let mut expected = vec![0.0; tokens.len() * columns];
            for (&id, row) in tokens.iter().zip(expected.chunks_exact_mut(columns)) {
                oracle.read_row(id as usize, row);
            }
            assert_eq!(download(&out, expected.len()), expected, "{kind:?} gather");
        }
        for count in [1, 2, 7, 32, 33, 65] {
            let source = values(count * columns, count);
            let input = device.vector(source.clone()).unwrap();
            let mut out = device.scratch(count * rows).unwrap();
            device.project(&matrix, &input, &mut out, count).unwrap();
            let mut expected = vec![0.0; count * rows];
            for (x, y) in source
                .chunks_exact(columns)
                .zip(expected.chunks_exact_mut(rows))
            {
                oracle.project(x, y);
            }
            for (i, (&actual, &reference)) in download(&out, expected.len())
                .iter()
                .zip(&expected)
                .enumerate()
            {
                let tolerance = 1e-4 * reference.abs().max(1.0);
                assert!(
                    actual.is_finite() && (actual - reference).abs() <= tolerance,
                    "{kind:?} columns {columns} count {count} output {i}: {actual} vs {reference} (tolerance {tolerance})"
                );
            }
        }
    }
}

fn compare_q6_reuse(device: &Cuda, matrix: &Matrix, input: &Buffer, count: usize, timing: bool) {
    let mut output = device.scratch(matrix.rows * count).unwrap();
    let generic = |output: &Buffer| {
        launch!(device, ProjectEncodedGenericProbe,
            [dim(matrix.rows.div_ceil(4)), dim(count), 1], 128;
            matrix.data.pointer(), input.pointer(), output.pointer(),
            dim(matrix.columns), dim(matrix.rows), 6_u32)
        .unwrap();
    };
    generic(&output);
    let original = download(&output, count * matrix.rows);
    device.project(matrix, input, &mut output, count).unwrap();
    let reused = download(&output, count * matrix.rows);
    assert!(
        original
            .iter()
            .zip(&reused)
            .all(|(&a, &b)| a.is_finite() && a.to_bits() == b.to_bits())
    );
    if timing {
        for old in [true, false, false, true] {
            device.synchronize().unwrap();
            let started = std::time::Instant::now();
            for _ in 0..32 {
                if old {
                    generic(&output);
                } else {
                    device.project(matrix, input, &mut output, count).unwrap();
                }
            }
            device.synchronize().unwrap();
            println!(
                "q6 rows={} columns={} count={count} original={old} calls=32 elapsed_us={}",
                matrix.rows,
                matrix.columns,
                started.elapsed().as_micros()
            );
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn q6_reuses_bit_planes_without_changing_any_dot() {
    let device = gpu();
    let _guard = device.enter().unwrap();
    for (columns, rows) in [(256, 39), (2304, 896), (4096, 2304)] {
        let raw = matrix_bytes(WeightType::Q6K, columns, rows);
        let matrix = device.matrix(WeightType::Q6K, columns, rows, raw).unwrap();
        for count in [1, 5, 32] {
            let input = device.vector(values(count * columns, 17)).unwrap();
            compare_q6_reuse(&device, &matrix, &input, count, rows == 896);
        }
    }
}
