use super::*;
use crate::{CudaCompute, cpu, ops::Ops};
use std::time::Instant;

fn tile_weights(device: &Cuda, matrix: &Matrix) -> Buffer {
    let count = (matrix.rows / 16) * (matrix.columns / 256);
    let tiles = Buffer::new(&device.context, count * 2368, false).unwrap();
    launch!(device, PackQ4Tiles, [dim(count),1,1],256;
        matrix.data.pointer(), tiles.pointer(), dim(matrix.columns))
    .unwrap();
    tiles
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_panels_preserve_embedding_decode_and_compensated_prefill() {
    use crate::ops::Batch;
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    let (columns, rows) = (512, 48);
    let bytes = fixture(rows, columns, true);
    d.begin_weights().unwrap();
    let raw = d
        .matrix(WeightType::Q4K, columns, rows, bytes.clone())
        .unwrap();
    Cuda::set_q4_panel_probe(true);
    let panels = d.matrix(WeightType::Q4K, columns, rows, bytes).unwrap();
    Cuda::set_q4_panel_probe(false);
    d.finish_weights().unwrap();
    assert!(panels.q4_panels && !raw.q4_panels);
    for count in [1, 5, 16, 37] {
        let tokens: Vec<_> = (0..count).map(|i| ((i * 13 + 47) % rows) as u32).collect();
        let mut ids = d.ids(count).unwrap();
        d.prepare_batch(Batch { start: 0, count }, &tokens, &mut ids)
            .unwrap();
        let x = d
            .vector(
                (0..count * columns)
                    .map(|i| {
                        if i % 613 == 6 {
                            f32::from_bits(3)
                        } else {
                            (i as i32 * 7 % 113 - 49) as f32 / 173.0
                        }
                    })
                    .collect(),
            )
            .unwrap();
        for op in ["embedding", "projection", "mma"] {
            let run = |matrix: &Matrix| {
                let len = count * if op == "embedding" { columns } else { rows };
                let mut out = d.scratch(len).unwrap();
                match op {
                    "embedding" => d.embedding(matrix, columns, &tokens, &ids, &mut out),
                    "projection" => d.project_matrix(matrix, &x, &mut out, count),
                    _ => d.q4_affine_projection(matrix, &x, &mut out, count, None),
                }
                .unwrap();
                let mut result = vec![0.0; len];
                out.download_f32(&mut result).unwrap();
                result
            };
            let conventional = run(&raw);
            assert!(
                conventional
                    .iter()
                    .zip(run(&panels))
                    .all(|(&x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                "operation={op} count={count}"
            );
        }
    }
}

fn next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn fixture(rows: usize, columns: usize, extreme: bool) -> Vec<u8> {
    let mut random = 0x916a_a055;
    let mut bytes = vec![0; rows * (columns / 256) * 144];
    for (i, b) in bytes.chunks_exact_mut(144).enumerate() {
        let d = 0x0c00 + (next(&mut random) % 512) as u16;
        let m = if extreme && i % 3 == 0 {
            0x3400
        } else {
            0x0c00 + (next(&mut random) % 512) as u16
        };
        b[..2].copy_from_slice(&d.to_le_bytes());
        b[2..4].copy_from_slice(&m.to_le_bytes());
        for value in &mut b[4..] {
            *value = (next(&mut random) >> 24) as u8;
        }
    }
    bytes
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn original_q4_nibbles_and_f32_inputs_on_integer_tensor_cores() {
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    for (cols, rows, count, extreme) in [
        (512, 32, 13, true),
        (2304, 896, 32, false),
        (2304, 896, 128, false),
    ] {
        let raw = fixture(rows, cols, extreme);
        let cpu = cpu::Cpu::serial(crate::CpuKernel::Scalar);
        let reference = cpu
            .matrix(WeightType::Q4K, cols, rows, raw.clone())
            .unwrap();
        let m = d.matrix(WeightType::Q4K, cols, rows, raw).unwrap();
        let mut random = 0x3d59_a8c9;
        let xs: Vec<_> = (0..cols * count)
            .map(|i| {
                if extreme && i % 53 == 2 {
                    f32::from_bits(1)
                } else {
                    (next(&mut random) as i32 as f32) * 2.0_f32.powi(-31)
                }
            })
            .collect();
        let x = d.vector(xs.clone()).unwrap();
        let mut y = d.scratch(count * rows).unwrap();
        let tiles = tile_weights(&d, &m);
        d.q4_affine_projection(&m, &x, &mut y, count, None).unwrap();
        let mut actual = vec![0.0; count * rows];
        y.download_f32(&mut actual).unwrap();
        d.q4_affine_projection(&m, &x, &mut y, count, Some(&tiles))
            .unwrap();
        let mut packed = vec![0.0; actual.len()];
        y.download_f32(&mut packed).unwrap();
        assert!(
            actual
                .iter()
                .zip(packed)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        Cuda::set_q4_masked_residual_probe(true);
        d.q4_affine_projection(&m, &x, &mut y, count, None).unwrap();
        let mut corrected = vec![0.0; actual.len()];
        y.download_f32(&mut corrected).unwrap();
        d.q4_affine_projection(&m, &x, &mut y, count, Some(&tiles))
            .unwrap();
        let mut corrected_panels = vec![0.0; corrected.len()];
        y.download_f32(&mut corrected_panels).unwrap();
        Cuda::set_q4_masked_residual_probe(false);
        assert!(
            corrected
                .iter()
                .zip(&corrected_panels)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut row = vec![0.0; cols];
        let mut error = [0.0_f64; 2];
        // Check every column and token, including exact scalar fallback for
        // affine coefficients spanning too many significand bits.
        for r in 0..rows {
            reference.read_row(r, &mut row);
            for (t, input) in xs.chunks_exact(cols).enumerate() {
                let expected: f64 = row
                    .iter()
                    .zip(input)
                    .map(|(&w, &a)| f64::from(w) * f64::from(a))
                    .sum();
                for (i, values) in [&actual, &corrected].into_iter().enumerate() {
                    let got = f64::from(values[t * rows + r]);
                    assert!(got.is_finite());
                    error[i] = error[i].max((got - expected).abs());
                }
            }
        }
        println!("rows={rows} columns={cols} count={count} max_error_vs_f64={error:?}");
        assert!(
            error
                .into_iter()
                .all(|e| e < if extreme { 0.001 } else { 0.0001 })
        );
        if !extreme {
            for candidate in ["ordinary", "raw", "tiled", "tiled", "raw", "ordinary"] {
                d.synchronize().unwrap();
                let start = Instant::now();
                for _ in 0..16 {
                    if candidate == "ordinary" {
                        d.project_matrix(&m, &x, &mut y, count).unwrap();
                    } else {
                        let source = (candidate == "tiled").then_some(&tiles);
                        d.q4_affine_projection(&m, &x, &mut y, count, source)
                            .unwrap();
                    }
                }
                d.synchronize().unwrap();
                println!(
                    "mma={candidate} count={count} sixteen_projections_us={}",
                    start.elapsed().as_micros()
                );
            }
        }
    }
}

#[test]
#[ignore = "requires the pinned Q4_K_M model, input manifest and a CUDA device"]
fn pinned_q4_first_query_with_real_normalized_embeddings() {
    use crate::{cpu::Matrix as CpuMatrix, gguf::Gguf};
    use std::{fs, path::Path};

    let path = std::env::var("INFERENCE_Q4_MODEL").unwrap();
    let mut gguf = Gguf::open(Path::new(&path)).unwrap();
    let manifest = fs::read_to_string(std::env::var("INFERENCE_ROUTE_MANIFEST").unwrap()).unwrap();
    let ids: Vec<usize> = manifest
        .lines()
        .nth(3)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(ids.len(), 1057);
    let (cols, rows, count) = (2304, 4096, 32);
    let gamma = gguf.floats("blk.0.attn_norm.weight", &[cols]).unwrap();
    let epsilon = gguf.f32("mellum.attention.layer_norm_rms_epsilon").unwrap();
    let embeddings = gguf.take_matrix("token_embd.weight", cols, 98_304).unwrap();
    let embeddings = CpuMatrix::new(
        embeddings.kind(),
        cols,
        gguf.read_matrix(&embeddings).unwrap(),
        crate::CpuKernel::Scalar,
    )
    .unwrap();
    let mut xs = vec![0.0; count * cols];
    let mut row = vec![0.0; cols];
    for (x, &id) in xs.chunks_exact_mut(cols).zip(&ids) {
        embeddings.read_row(id, &mut row);
        cpu::rms_norm(&row, &gamma, epsilon, x);
    }
    drop(embeddings);
    let tensor = gguf.take_matrix("blk.0.attn_q.weight", cols, rows).unwrap();
    assert_eq!(tensor.kind(), WeightType::Q4K);
    let raw = gguf.read_matrix(&tensor).unwrap();
    let cpu = CpuMatrix::new(tensor.kind(), cols, raw.clone(), crate::CpuKernel::Scalar).unwrap();
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    let m = d.matrix(tensor.kind(), cols, rows, raw).unwrap();
    let tiles = tile_weights(&d, &m);
    let mut words = vec![0; tiles.len()];
    tiles.download_ids(&mut words).unwrap();
    let mut certified = 0;
    for tile in words.chunks_exact(2368 / 4) {
        for &pair in &tile[2112 / 4..] {
            certified += (pair & 0x1000 != 0) as usize + (pair & 0x1000_0000 != 0) as usize;
        }
    }
    let all = rows * (cols / 32);
    println!("certified_q4_groups={certified} total_q4_groups={all}");
    let x = d.vector(xs.clone()).unwrap();
    let mut y = d.scratch(rows * count).unwrap();
    let mut actual = vec![0.0f32; y.len()];
    d.q4_affine_projection(&m, &x, &mut y, count, Some(&tiles))
        .unwrap();
    y.download_f32(&mut actual).unwrap();
    let mut packed = vec![0.0f32; y.len()];
    d.q4_affine_projection(&m, &x, &mut y, count, None).unwrap();
    y.download_f32(&mut packed).unwrap();
    assert!(
        actual
            .iter()
            .zip(packed)
            .all(|(&a, b)| a.to_bits() == b.to_bits())
    );
    let mut ordinary = vec![0.0f32; y.len()];
    d.project_matrix(&m, &x, &mut y, count).unwrap();
    y.download_f32(&mut ordinary).unwrap();
    let mut max = [0.0_f64; 2];
    let mut ssq = [0.0_f64; 2];
    for r in 0..rows {
        cpu.read_row(r, &mut row);
        for (t, input) in xs.chunks_exact(cols).enumerate() {
            let expected: f64 = row
                .iter()
                .zip(input)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            let i = t * rows + r;
            for (method, v) in [ordinary[i], actual[i]].into_iter().enumerate() {
                assert!(v.is_finite());
                let error = (f64::from(v) - expected).abs();
                max[method] = max[method].max(error);
                ssq[method] += error * error;
            }
        }
    }
    let rmse = ssq.map(|sum| (sum / (count * rows) as f64).sqrt());
    println!(
        "query_outputs={} ordinary_max={} mma_max={} ordinary_rmse={} mma_rmse={}",
        count * rows,
        max[0],
        max[1],
        rmse[0],
        rmse[1]
    );
}
