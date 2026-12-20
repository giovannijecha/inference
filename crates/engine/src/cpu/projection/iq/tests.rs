use super::{iq3_s, iq3_xxs, iq4_nl, iq4_xs};
use crate::cpu::projection::encoded;
use crate::cpu::{Cpu, CpuKernel};
use crate::format::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL, iq3xxs_sign_mask};
use crate::ops::{Ops, WeightType};

#[test]
fn iq4_nl_decodes_low_then_high_nibbles() {
    let mut block = [0_u8; 18];
    block[0..2].copy_from_slice(&0x3800_u16.to_le_bytes()); // d = 0.5
    for j in 0..16 {
        block[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let mut out = Vec::with_capacity(32);
    iq4_nl(&block, &mut |v| out.push(v));
    assert_eq!(out.len(), 32);
    for j in 0..16 {
        assert_eq!(out[j], 0.5 * f32::from(KVALUES_IQ4NL[j]));
        assert_eq!(out[16 + j], 0.5 * f32::from(KVALUES_IQ4NL[15 - j]));
    }
}

#[test]
fn iq4_xs_decodes_six_bit_signed_subblock_scales() {
    let mut block = [0_u8; 136];
    block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0
    // Subblock 0: ls = 33 (+1 -> low=1, high=2); subblock 1: ls = 30 (-2 -> low=14, high=1)
    // Subblock 7: ls = 63 (+31 -> low=15, high=3)
    let scales_h: u16 = 2 | (1 << 2) | (3 << 14);
    block[2..4].copy_from_slice(&scales_h.to_le_bytes());
    block[4] = 1 | (14 << 4);
    block[7] = 15 << 4;
    for sub in 0..8 {
        for j in 0..16 {
            block[8 + sub * 16 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
    }
    let mut out = Vec::with_capacity(256);
    iq4_xs(&block, &mut |v| out.push(v));
    assert_eq!(out.len(), 256);
    assert_eq!(out[0], f32::from(KVALUES_IQ4NL[0]));
    assert_eq!(out[16], f32::from(KVALUES_IQ4NL[15]));
    assert_eq!(out[32], -2.0 * f32::from(KVALUES_IQ4NL[0]));
    assert_eq!(out[64], -32.0 * f32::from(KVALUES_IQ4NL[0])); // ls = 0 -> -32
    assert_eq!(out[7 * 32], 31.0 * f32::from(KVALUES_IQ4NL[0]));
}

#[test]
fn iq3_xxs_decodes_grid_scales_and_parity_sign_bit() {
    assert_eq!(iq3xxs_sign_mask(0), 0x00);
    assert_eq!(iq3xxs_sign_mask(1), 0x81);
    assert_eq!(iq3xxs_sign_mask(3), 0x03);
    assert_eq!(iq3xxs_sign_mask(0x7f), 0xff);

    let mut block = [0_u8; 98];
    block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0
    block[2] = 0; // grid 0 = [4,4,4,4] -> * 0.25 = [1,1,1,1]
    block[3] = 5; // grid 5 -> has 64 in lane 0 -> * 0.25 = 16.0
    // Group 0: scale nibble = 1 -> db = 1.0 * 1.5 * 0.5 = 0.75; l=0 sign7 = 1 (bit0 & bit7 neg)
    let aux0: u32 = (1 << 28) | 1;
    block[66..70].copy_from_slice(&aux0.to_le_bytes());

    let mut out = Vec::with_capacity(256);
    iq3_xxs(&block, &mut |v| out.push(v));
    assert_eq!(out.len(), 256);

    let g0 = IQ3XXS_GRID[0].to_le_bytes();
    let g1 = IQ3XXS_GRID[5].to_le_bytes();
    assert_eq!(out[0], -0.75 * f32::from(g0[0]));
    assert_eq!(out[1], 0.75 * f32::from(g0[1]));
    assert_eq!(out[4], 0.75 * f32::from(g1[0]));
    assert_eq!(out[7], -0.75 * f32::from(g1[3])); // parity bit 7 set!
}

#[test]
fn iq3_s_decodes_nine_bit_indices_signs_and_scales() {
    let mut block = [0_u8; 110];
    block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0
    block[2] = 0;
    block[3] = 3;
    block[66] = 0b0000_0001; // group 0, l=0 first grid gets +256 -> idx 256
    block[74] = 0b1000_0010; // group 0, l=0: bits 1 and 7 negative
    block[106] = 0x21; // group 0 scale=1 (db=3), group 1 scale=2 (db=5)

    let mut out = Vec::with_capacity(256);
    iq3_s(&block, &mut |v| out.push(v));
    assert_eq!(out.len(), 256);

    let g0 = IQ3S_GRID[256].to_le_bytes();
    let g1 = IQ3S_GRID[3].to_le_bytes();
    let g_zero = IQ3S_GRID[0].to_le_bytes();
    assert_eq!(out[0], 3.0 * f32::from(g0[0]));
    assert_eq!(out[1], -3.0 * f32::from(g0[1]));
    assert_eq!(out[4], 3.0 * f32::from(g1[0]));
    assert_eq!(out[7], -3.0 * f32::from(g1[3]));
    assert_eq!(out[32], 5.0 * f32::from(g_zero[0]));
}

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
                encoded::read(kind, row, &mut decoded);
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
