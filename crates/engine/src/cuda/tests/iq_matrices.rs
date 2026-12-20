//! Self-contained CUDA parity checks for IQ4_NL, IQ4_XS, IQ3_XXS, and IQ3_S
//! covering `strict` F32, `balanced` dp4a decode, `balanced` BF16 TC prefill,
//! and `IQ4_NL` device embeddings against the CPU scalar oracle.

use super::{close, download, values};
use crate::{
    CpuKernel, CudaCompute,
    cpu::Matrix as CpuMatrix,
    cuda::Cuda,
    ops::{Batch, Ops, WeightType},
};

fn synth_iq_bytes(kind: WeightType, cols: usize, rows: usize, seed: usize) -> Vec<u8> {
    let (_, block_bytes) = kind.block();
    let row_bytes = kind.row_bytes(cols).expect("valid IQ width");
    let blocks_per_row = row_bytes / block_bytes;
    let mut out = vec![0_u8; rows * row_bytes];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = r * row_bytes + b * block_bytes;
            if kind == WeightType::Nvfp4 {
                for s in 0..4 {
                    // Finite UE4M3 scales in ~[0.125, 0.5]
                    out[off + s] = (0x20 + ((r * 7 + b * 5 + s * 3 + seed) % 0x18)) as u8;
                }
                for k in 4..block_bytes {
                    out[off + k] = ((r * 53 + b * 29 + k * 17 + seed * 11) & 0xff) as u8;
                }
            } else {
                // Small finite f16 scales in [0.0078, 0.03125] to keep dot magnitudes realistic.
                let scale_f16: u16 = match (r + b + seed) % 3 {
                    0 => 0x2000, // 0.0078125
                    1 => 0x2400, // 0.015625
                    _ => 0x2800, // 0.03125
                };
                out[off..off + 2].copy_from_slice(&scale_f16.to_le_bytes());
                for k in 2..block_bytes {
                    out[off + k] = ((r * 53 + b * 29 + k * 17 + seed * 11) & 0xff) as u8;
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn iq_strict_projections_and_embedding_match_scalar() {
    let d = Cuda::open(0, CudaCompute::F32).expect("CUDA strict device");
    let _guard = d.enter().unwrap();
    for (kind, cols, rows) in [
        (WeightType::Iq4Nl, 128, 19),
        (WeightType::Iq4Xs, 512, 19),
        (WeightType::Iq3Xxs, 512, 19),
        (WeightType::Iq3S, 512, 19),
        (WeightType::Nvfp4, 256, 19),
    ] {
        let bytes = synth_iq_bytes(kind, cols, rows, 3);
        let oracle = CpuMatrix::new(kind, cols, bytes.clone(), CpuKernel::Scalar).unwrap();
        let matrix = d.matrix(kind, cols, rows, bytes).unwrap();
        for count in [1, 5] {
            let source = values(count * cols, count + 7);
            let input = d.vector(source.clone()).unwrap();
            let mut output = d.scratch(count * rows).unwrap();
            let mut expected = vec![0.0_f32; count * rows];
            for (from, to) in source
                .chunks_exact(cols)
                .zip(expected.chunks_exact_mut(rows))
            {
                oracle.project(from, to);
            }
            d.project(&matrix, &input, &mut output, count).unwrap();
            let actual = download(&output, expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                let tol = 5e-5 * b.abs().max(1.0);
                assert!(
                    a.is_finite() && (a - b).abs() <= tol,
                    "{kind:?} strict count={count} elem {i}: {a} vs {b} (tol {tol})"
                );
            }
        }
        if kind == WeightType::Iq4Nl {
            let tokens = [0_u32, 7, 18];
            let mut out = d.scratch(tokens.len() * cols).unwrap();
            let mut ids = d.ids(tokens.len()).unwrap();
            d.prepare_batch(
                Batch {
                    start: 0,
                    count: tokens.len(),
                },
                &tokens,
                &mut ids,
            )
            .unwrap();
            let mut expected = vec![0.0_f32; tokens.len() * cols];
            for (&id, row) in tokens.iter().zip(expected.chunks_exact_mut(cols)) {
                oracle.read_row(id as usize, row);
            }
            d.embedding(&matrix, cols, &tokens, &ids, &mut out).unwrap();
            close(&download(&out, expected.len()), &expected, 0.0);
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn iq_balanced_decode_dp4a_and_prefill_match_scalar() {
    let d = Cuda::open(0, CudaCompute::Balanced).expect("CUDA balanced device");
    let _guard = d.enter().unwrap();
    for (kind, cols, rows) in [
        (WeightType::Iq4Nl, 256, 32),
        (WeightType::Iq4Xs, 512, 32),
        (WeightType::Iq3Xxs, 512, 32),
        (WeightType::Iq3S, 512, 32),
        (WeightType::Nvfp4, 256, 32),
    ] {
        let bytes = synth_iq_bytes(kind, cols, rows, 5);
        let oracle = CpuMatrix::new(kind, cols, bytes.clone(), CpuKernel::Scalar).unwrap();
        let matrix = d.matrix(kind, cols, rows, bytes).unwrap();
        for (count, tol) in [(1, 0.08_f32), (8, 0.08_f32)] {
            let source = values(count * cols, count + 13);
            let input = d.vector(source.clone()).unwrap();
            let mut output = d.scratch(count * rows).unwrap();
            let mut expected = vec![0.0_f32; count * rows];
            for (from, to) in source
                .chunks_exact(cols)
                .zip(expected.chunks_exact_mut(rows))
            {
                oracle.project(from, to);
            }
            d.project(&matrix, &input, &mut output, count).unwrap();
            let actual = download(&output, expected.len());
            let mut max_abs = 0.0_f32;
            let mut max_ref = 0.0_f32;
            for (&a, &b) in actual.iter().zip(&expected) {
                assert!(a.is_finite(), "{kind:?} count={count} produced non-finite");
                max_abs = max_abs.max((a - b).abs());
                max_ref = max_ref.max(b.abs());
            }
            let rel = max_abs / max_ref.max(1.0);
            assert!(
                rel <= tol,
                "{kind:?} balanced count={count}: max_abs={max_abs} max_ref={max_ref} rel={rel} > {tol}"
            );
        }
    }
}
