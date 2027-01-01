use crate::cpu::{Cpu, CpuKernel};
use crate::format::decode;
use crate::ops::{Ops, WeightType};

#[test]
fn cpu_matrix_projection_matches_dequantized_dot_for_all_iq_formats() {
    for kernel in [CpuKernel::Scalar, CpuKernel::Avx2Packed, CpuKernel::AvxVnni] {
        if !kernel.is_available() {
            continue;
        }
        let cpu = Cpu::serial(kernel);
        for (kind, cols, block_bytes) in [
            (WeightType::Iq4Nl, 64, 18),
            (WeightType::Iq4Xs, 256, 136),
            (WeightType::Iq3Xxs, 256, 98),
            (WeightType::Iq3S, 256, 110),
        ] {
            let rows = 3;
            let row_bytes = kind.row_bytes(cols).unwrap();
            let mut bytes = vec![0_u8; rows * row_bytes];
            for r in 0..rows {
                for b in 0..(row_bytes / block_bytes) {
                    let off = r * row_bytes + b * block_bytes;
                    bytes[off..off + 2].copy_from_slice(&0x3800_u16.to_le_bytes()); // d = 0.5
                    for k in 2..block_bytes {
                        bytes[off + k] = ((r * 37 + b * 19 + k * 13) & 0xff) as u8;
                    }
                }
            }
            let mat = cpu.matrix(kind, cols, rows, bytes.clone()).unwrap();
            let input: Vec<f32> = (0..cols).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
            let mut out = vec![0.0_f32; rows];
            cpu.project(&mat, &input, &mut out, 1).unwrap();

            let mut decoded = vec![0.0_f32; cols];
            for r in 0..rows {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                decode::read_row(kind, row, &mut decoded);
                let expected: f32 = decoded.iter().zip(&input).map(|(w, x)| w * x).sum();
                let tol = 1e-5 * expected.abs().max(1.0);
                assert!(
                    (out[r] - expected).abs() <= tol,
                    "{kind:?} {kernel:?} row {r}: got {} expected {} (tol {tol})",
                    out[r],
                    expected
                );
            }
        }
    }
}
