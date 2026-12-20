//! Scalar CPU reference decoders for IQ4_NL, IQ4_XS, IQ3_XXS, and IQ3_S blocks.

use crate::cpu::half;
use crate::format::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL, iq3xxs_sign_mask};

#[inline]
fn word(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

/// Dequantize one 32-element `IQ4_NL` block (18 bytes: `f16 d`, `u8 qs[16]`).
pub(super) fn iq4_nl(block: &[u8], emit: &mut impl FnMut(f32)) {
    let scale = half(word(block, 0));
    let qs = &block[2..18];
    for &byte in qs {
        emit(scale * f32::from(KVALUES_IQ4NL[(byte & 0x0f) as usize]));
    }
    for &byte in qs {
        emit(scale * f32::from(KVALUES_IQ4NL[(byte >> 4) as usize]));
    }
}

/// Dequantize a full `IQ4_NL` row (`(dst.len() / 32) * 18` bytes) into `dst`.
pub(crate) fn dequantize_iq4_nl_row(row_bytes: &[u8], dst: &mut [f32]) {
    let mut out = 0;
    for block in row_bytes.chunks_exact(18) {
        iq4_nl(block, &mut |v| {
            dst[out] = v;
            out += 1;
        });
    }
}

/// Dequantize one 256-element `IQ4_XS` block (136 bytes: `f16 d`, `u16 scales_h`, `u8 scales_l[4]`, `u8 qs[128]`).
pub(super) fn iq4_xs(block: &[u8], emit: &mut impl FnMut(f32)) {
    let base = half(word(block, 0));
    let scales_h = word(block, 2);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    for sub in 0..8 {
        let low = (scales_l[sub / 2] >> (4 * (sub % 2))) & 0x0f;
        let high = ((scales_h >> (2 * sub)) & 0x03) as u8;
        let ls = i32::from(low | (high << 4)) - 32;
        let scale = base * ls as f32;
        let slice = &qs[sub * 16..sub * 16 + 16];
        for &byte in slice {
            emit(scale * f32::from(KVALUES_IQ4NL[(byte & 0x0f) as usize]));
        }
        for &byte in slice {
            emit(scale * f32::from(KVALUES_IQ4NL[(byte >> 4) as usize]));
        }
    }
}

/// Dequantize one 256-element `IQ3_XXS` block (98 bytes: `f16 d`, `u8 qs[64]`, `u32 scales_and_signs[8]`).
pub(super) fn iq3_xxs(block: &[u8], emit: &mut impl FnMut(f32)) {
    let base = half(word(block, 0));
    let qs = &block[2..66];
    let aux = &block[66..98];
    for group in 0..8 {
        let word32 = u32::from_le_bytes(aux[group * 4..group * 4 + 4].try_into().unwrap());
        let scale = base * (0.5 + (word32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = iq3xxs_sign_mask(((word32 >> (7 * l)) & 0x7f) as u8);
            let g0 = IQ3XXS_GRID[qs[group * 8 + 2 * l] as usize].to_le_bytes();
            let g1 = IQ3XXS_GRID[qs[group * 8 + 2 * l + 1] as usize].to_le_bytes();
            for (j, &mag) in g0.iter().enumerate() {
                let sign = if (signs & (1 << j)) != 0 { -1.0 } else { 1.0 };
                emit(scale * f32::from(mag) * sign);
            }
            for (j, &mag) in g1.iter().enumerate() {
                let sign = if (signs & (1 << (j + 4))) != 0 {
                    -1.0
                } else {
                    1.0
                };
                emit(scale * f32::from(mag) * sign);
            }
        }
    }
}

/// Dequantize one 256-element `IQ3_S` block (110 bytes: `f16 d`, `u8 qs[64]`, `u8 qh[8]`, `u8 signs[32]`, `u8 scales[4]`).
pub(super) fn iq3_s(block: &[u8], emit: &mut impl FnMut(f32)) {
    let base = half(word(block, 0));
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];
    for group in 0..8 {
        let nibble = (scales[group / 2] >> (4 * (group % 2))) & 0x0f;
        let scale = base * f32::from(1 + 2 * nibble);
        let qh_byte = qh[group];
        for l in 0..4 {
            let i0 =
                usize::from(qs[group * 8 + 2 * l]) | (usize::from((qh_byte >> (2 * l)) & 1) << 8);
            let i1 = usize::from(qs[group * 8 + 2 * l + 1])
                | (usize::from((qh_byte >> (2 * l + 1)) & 1) << 8);
            let g0 = IQ3S_GRID[i0].to_le_bytes();
            let g1 = IQ3S_GRID[i1].to_le_bytes();
            let sign_byte = signs[group * 4 + l];
            for (j, &mag) in g0.iter().enumerate() {
                let sign = if (sign_byte & (1 << j)) != 0 {
                    -1.0
                } else {
                    1.0
                };
                emit(scale * f32::from(mag) * sign);
            }
            for (j, &mag) in g1.iter().enumerate() {
                let sign = if (sign_byte & (1 << (j + 4))) != 0 {
                    -1.0
                } else {
                    1.0
                };
                emit(scale * f32::from(mag) * sign);
            }
        }
    }
}

#[cfg(test)]
mod tests;
