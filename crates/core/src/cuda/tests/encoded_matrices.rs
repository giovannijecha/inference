//! Original encoded CUDA kernels compared with the CPU scalar oracle.

use super::{Cuda, download, gpu, values};
use crate::cuda::{
    Matrix,
    buffer::Buffer,
    dispatch::{dim, launch},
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
fn mixed_encoded_weight_batch_preserves_f32_projection_in_q16_mode() {
    let device = Cuda::open(0, CudaCompute::Q16).unwrap();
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
#[ignore = "requires a CUDA device"]
fn ordered_four_rows_preserve_each_scalar_dot_and_tail() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    for (kind, columns, rows, code, panels) in [
        (WeightType::F32, 37, 67, 0_u32, false),
        (WeightType::Bf16, 37, 67, 1, false),
        (WeightType::Q5_0, 96, 67, 5, false),
        (WeightType::Q6K, 512, 67, 6, false),
        (WeightType::Q4K, 512, 67, 4, false),
        (WeightType::Q4K, 512, 144, 0x104, true),
        (WeightType::Q8_0, 96, 67, 8, false),
    ] {
        let raw = match kind {
            WeightType::F32 => values(columns * rows, 7)
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            WeightType::Q8_0 => (0..columns * rows / 32)
                .flat_map(|b| {
                    let mut bytes = vec![0; 34];
                    bytes[..2].copy_from_slice(&0x3400_u16.to_le_bytes());
                    for (i, v) in bytes[2..].iter_mut().enumerate() {
                        *v = ((b * 13 + i * 19) % 256) as u8;
                    }
                    bytes
                })
                .collect(),
            _ => matrix_bytes(kind, columns, rows),
        };
        let cpu = CpuMatrix::new(kind, columns, raw.clone(), CpuKernel::Scalar).unwrap();
        Cuda::set_q4_panel_probe(panels);
        let matrix = d.matrix(kind, columns, rows, raw).unwrap();
        Cuda::set_q4_panel_probe(false);
        assert_eq!(matrix.q4_panels, panels);
        for count in [1, 2, 4, 7, 32, 33] {
            let source = values(count * columns, count);
            let input = d.vector(source.clone()).unwrap();
            let out = d.vector(vec![f32::NAN; count * rows]).unwrap();
            launch!(d, ProjectOrderedRows4,[dim(rows.div_ceil(128)),dim(count.div_ceil(4)),1],128;
                matrix.data.pointer(),input.pointer(),out.pointer(),dim(columns),dim(rows),code,dim(count)).unwrap();
            let actual = download(&out, count * rows);
            let mut expected = vec![0.0; count * rows];
            for (x, y) in source
                .chunks_exact(columns)
                .zip(expected.chunks_exact_mut(rows))
            {
                cpu.project(x, y);
            }
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "strict rows kind={kind:?} panels={panels} count={count}"
            );
        }
    }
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

#[test]
#[ignore = "requires the verified Mellum Q4_K_M GGUF and CUDA device"]
fn pinned_q4_output_projection_isolates_single_matrix_error() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let mut gguf = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let tensor = gguf.take_matrix("output.weight", 2304, 98_304).unwrap();
    let kind = tensor.kind();
    assert_eq!(kind, WeightType::Q6K);
    let bytes = gguf.read_matrix(&tensor).unwrap();
    let oracle = CpuMatrix::new(kind, 2304, bytes.clone(), CpuKernel::Scalar).unwrap();
    let device = gpu();
    let _guard = device.enter().unwrap();
    let matrix = device.matrix(kind, 2304, 98_304, bytes).unwrap();
    let source = values(2304, 17);
    let input = device.vector(source.clone()).unwrap();
    let mut output = device.scratch(98_304).unwrap();
    device.project(&matrix, &input, &mut output, 1).unwrap();
    let actual = download(&output, 98_304);
    compare_q6_reuse(&device, &matrix, &input, 1, true);
    let mut expected = vec![0.0; 98_304];
    oracle.project(&source, &mut expected);
    let (mut max_error, mut max_index, mut above) = (0.0_f32, 0, 0);
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        let error = (a - b).abs();
        if error > max_error {
            max_error = error;
            max_index = i;
        }
        above += usize::from(error > 1e-4);
    }
    eprintln!(
        "Q4 output Q6 projection same-input max_abs={max_error} max_index={max_index} above_1e-4={above}"
    );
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

#[test]
#[ignore = "requires a CUDA device"]
fn certified_encoded_warp_matches_scalar_products_and_sums() {
    let device = gpu();
    let _guard = device.enter().unwrap();
    let (columns, rows, count) = (2304, 67, 5);
    for (kind, code) in [
        (WeightType::Q4K, 4_u32),
        (WeightType::Q5_0, 5),
        (WeightType::Q6K, 6),
        (WeightType::Bf16, 1),
    ] {
        let raw = matrix_bytes(kind, columns, rows);
        let oracle = CpuMatrix::new(kind, columns, raw.clone(), CpuKernel::Scalar).unwrap();
        let matrix = device.matrix(kind, columns, rows, raw).unwrap();
        let source: Vec<_> = (0..count * columns)
            .map(|i| (i as i32 * 17 % 231 - 98) as f32 / 237.0)
            .collect();
        let input = device.vector(source.clone()).unwrap();
        let mut expected = vec![0.0; rows * count];
        for (x, y) in source
            .chunks_exact(columns)
            .zip(expected.chunks_exact_mut(rows))
        {
            oracle.project(x, y);
        }
        let output = device.scratch(rows * count).unwrap();
        for mode in [2, 4, 4, 2] {
            let start = std::time::Instant::now();
            for _ in 0..8 {
                let kernel = if mode == 2 {
                    crate::cuda::context::Kernel::ProjectEncodedSerial
                } else {
                    crate::cuda::context::Kernel::ProjectEncodedOrderedWarp
                };
                launch!(device,(kernel),[dim(rows).div_ceil(4),dim(count),1],128;
                    matrix.data.pointer(),input.pointer(),output.pointer(),dim(columns),dim(rows),code).unwrap();
            }
            device.synchronize().unwrap();
            let elapsed = start.elapsed().as_micros();
            let actual = download(&output, expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "kind={kind:?} mode={mode} index={i} got={a} expected={b}"
                );
            }
            println!(
                "certified projection {kind:?} mode={mode} rows={rows} columns={columns} count={count} calls=8 elapsed_us={elapsed}"
            );
        }
    }
}
