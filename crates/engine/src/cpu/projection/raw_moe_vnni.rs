//! AVX-VNNI (`_mm256_dpbusd_avx_epi32`) multi-token (`1..=4`) raw-GGUF kernels
//! for `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, and `Q4_K` Host-RAM MoE layers (32 INT8
//! MACs/instruction vs 8 F32 MACs/instruction).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::Q8RowBlock;
use crate::format::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL, iq3xxs_sign_mask};

/// 256-entry LUT mapping an 8-bit sign mask to 8 signed `i8` multipliers (`+1` or `-1`)
/// packed as one `i64` for `_mm256_sign_epi8`.
const SIGN_I8_LUT: [i64; 256] = {
    let mut table = [0_i64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut bytes = [1_u8; 8];
        let mut b = 0usize;
        while b < 8 {
            if (m & (1 << b)) != 0 {
                bytes[b] = 0xff_u8; // -1_i8
            }
            b += 1;
        }
        table[m] = i64::from_le_bytes(bytes);
        m += 1;
    }
    table
};

/// Offset-128 unsigned `u8` LUT for `KVALUES_IQ4NL` (`w_i8 + 128`).
const KVALUES_IQ4NL_U8: [u8; 16] = {
    let mut t = [0_u8; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (KVALUES_IQ4NL[i] as u8) ^ 0x80;
        i += 1;
    }
    t
};

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16_fast(bytes: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    _mm_cvtsi128_si32(s1)
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn run_iq3_xxs_vnni(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    q8_inputs: &[&[Q8RowBlock]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = q8_inputs.len();
    let sblocks = row_bytes / 98;
    let zero = _mm256_setzero_si256();
    for r in row_start..row_end {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut total = [0.0_f32; 4];
        for sb in 0..sblocks {
            let blk = &row[sb * 98..(sb + 1) * 98];
            let base = unsafe { f16_fast(blk, 0) };
            let qs = &blk[2..66];
            let aux = &blk[66..98];
            for group in 0..8 {
                let word32 = u32::from_le_bytes(aux[group * 4..group * 4 + 4].try_into().unwrap());
                let scale = base * (0.5 + (word32 >> 28) as f32) * 0.5;
                let gq = &qs[group * 8..group * 8 + 8];
                let w_u8 = _mm256_setr_epi32(
                    IQ3XXS_GRID[gq[0] as usize] as i32,
                    IQ3XXS_GRID[gq[1] as usize] as i32,
                    IQ3XXS_GRID[gq[2] as usize] as i32,
                    IQ3XXS_GRID[gq[3] as usize] as i32,
                    IQ3XXS_GRID[gq[4] as usize] as i32,
                    IQ3XXS_GRID[gq[5] as usize] as i32,
                    IQ3XXS_GRID[gq[6] as usize] as i32,
                    IQ3XXS_GRID[gq[7] as usize] as i32,
                );
                let s0 = iq3xxs_sign_mask((word32 & 0x7f) as u8);
                let s1 = iq3xxs_sign_mask(((word32 >> 7) & 0x7f) as u8);
                let s2 = iq3xxs_sign_mask(((word32 >> 14) & 0x7f) as u8);
                let s3 = iq3xxs_sign_mask(((word32 >> 21) & 0x7f) as u8);
                let svec = _mm256_setr_epi64x(
                    SIGN_I8_LUT[s0 as usize],
                    SIGN_I8_LUT[s1 as usize],
                    SIGN_I8_LUT[s2 as usize],
                    SIGN_I8_LUT[s3 as usize],
                );
                let b_idx = sb * 8 + group;
                for gi in 0..glen {
                    let xb = unsafe { q8_inputs[gi].get_unchecked(b_idx) };
                    let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                    let sx = _mm256_sign_epi8(x_i8, svec);
                    let dp = _mm256_dpbusd_avx_epi32(zero, w_u8, sx);
                    total[gi] += (scale * xb.scale) * (unsafe { hsum256_epi32(dp) } as f32);
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn run_iq3_s_vnni(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    q8_inputs: &[&[Q8RowBlock]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = q8_inputs.len();
    let sblocks = row_bytes / 110;
    let zero = _mm256_setzero_si256();
    for r in row_start..row_end {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut total = [0.0_f32; 4];
        for sb in 0..sblocks {
            let blk = &row[sb * 110..(sb + 1) * 110];
            let base = unsafe { f16_fast(blk, 0) };
            let qs = &blk[2..66];
            let qh = &blk[66..74];
            let signs_all = &blk[74..106];
            let scales = &blk[106..110];
            for group in 0..8 {
                let nibble = (scales[group / 2] >> (4 * (group % 2))) & 0x0f;
                let scale = base * f32::from(1 + 2 * nibble);
                let qh_b = usize::from(qh[group]);
                let gq = &qs[group * 8..group * 8 + 8];
                let w_u8 = _mm256_setr_epi32(
                    IQ3S_GRID[usize::from(gq[0]) | ((qh_b & 1) << 8)] as i32,
                    IQ3S_GRID[usize::from(gq[1]) | (((qh_b >> 1) & 1) << 8)] as i32,
                    IQ3S_GRID[usize::from(gq[2]) | (((qh_b >> 2) & 1) << 8)] as i32,
                    IQ3S_GRID[usize::from(gq[3]) | (((qh_b >> 3) & 1) << 8)] as i32,
                    IQ3S_GRID[usize::from(gq[4]) | (((qh_b >> 4) & 1) << 8)] as i32,
                    IQ3S_GRID[usize::from(gq[5]) | (((qh_b >> 5) & 1) << 8)] as i32,
                    IQ3S_GRID[usize::from(gq[6]) | (((qh_b >> 6) & 1) << 8)] as i32,
                    IQ3S_GRID[usize::from(gq[7]) | (((qh_b >> 7) & 1) << 8)] as i32,
                );
                let sg = &signs_all[group * 4..group * 4 + 4];
                let svec = _mm256_setr_epi64x(
                    SIGN_I8_LUT[sg[0] as usize],
                    SIGN_I8_LUT[sg[1] as usize],
                    SIGN_I8_LUT[sg[2] as usize],
                    SIGN_I8_LUT[sg[3] as usize],
                );
                let b_idx = sb * 8 + group;
                for gi in 0..glen {
                    let xb = unsafe { q8_inputs[gi].get_unchecked(b_idx) };
                    let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                    let sx = _mm256_sign_epi8(x_i8, svec);
                    let dp = _mm256_dpbusd_avx_epi32(zero, w_u8, sx);
                    total[gi] += (scale * xb.scale) * (unsafe { hsum256_epi32(dp) } as f32);
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn run_iq4_xs_vnni(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    q8_inputs: &[&[Q8RowBlock]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = q8_inputs.len();
    let sblocks = row_bytes / 136;
    let lut_u8 = unsafe { _mm_loadu_si128(KVALUES_IQ4NL_U8.as_ptr().cast()) };
    let mask0f = _mm_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    for r in row_start..row_end {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut total = [0.0_f32; 4];
        for sb in 0..sblocks {
            let blk = &row[sb * 136..(sb + 1) * 136];
            let base = unsafe { f16_fast(blk, 0) };
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            for sub in 0..8 {
                let low = (scales_l[sub / 2] >> (4 * (sub % 2))) & 0x0f;
                let high = ((scales_h >> (2 * sub)) & 0x03) as u8;
                let scale = base * (i32::from(low | (high << 4)) - 32) as f32;
                let raw = unsafe { _mm_loadu_si128(qs.as_ptr().add(sub * 16).cast()) };
                let lo = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, mask0f));
                let hi = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f));
                let w_u8 = _mm256_set_m128i(hi, lo);
                let b_idx = sb * 8 + sub;
                for gi in 0..glen {
                    let xb = unsafe { q8_inputs[gi].get_unchecked(b_idx) };
                    let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                    let dp = _mm256_dpbusd_avx_epi32(zero, w_u8, x_i8);
                    let dot = unsafe { hsum256_epi32(dp) } - xb.bias128;
                    total[gi] += (scale * xb.scale) * (dot as f32);
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn run_q4_k_vnni(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    q8_inputs: &[&[Q8RowBlock]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = q8_inputs.len();
    let sblocks = row_bytes / 144;
    let mask0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    for r in row_start..row_end {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut total = [0.0_f32; 4];
        for sb in 0..sblocks {
            let blk = &row[sb * 144..(sb + 1) * 144];
            let unit = unsafe { f16_fast(blk, 0) };
            let offset_unit = unsafe { f16_fast(blk, 2) };
            let factors = &blk[4..16];
            let qs = &blk[16..144];
            for pair in 0..4 {
                let raw = unsafe { _mm256_loadu_si256(qs.as_ptr().add(pair * 32).cast()) };
                let w_even = _mm256_and_si256(raw, mask0f);
                let w_odd = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask0f);
                for half_idx in 0..2 {
                    let g = pair * 2 + half_idx;
                    let lane = g % 4;
                    let (slope, offset) = if g < 4 {
                        (factors[lane] & 63, factors[4 + lane] & 63)
                    } else {
                        let extra = factors[8 + lane];
                        (
                            ((factors[lane] >> 6) << 4) | (extra & 15),
                            ((factors[4 + lane] >> 6) << 4) | (extra >> 4),
                        )
                    };
                    let scale = unit * f32::from(slope);
                    let min = offset_unit * f32::from(offset);
                    let w_u8 = if half_idx == 0 { w_even } else { w_odd };
                    let b_idx = sb * 8 + g;
                    for gi in 0..glen {
                        let xb = unsafe { q8_inputs[gi].get_unchecked(b_idx) };
                        let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                        let dp = _mm256_dpbusd_avx_epi32(zero, w_u8, x_i8);
                        total[gi] += (scale * xb.scale) * (unsafe { hsum256_epi32(dp) } as f32)
                            - min * xb.sum_f32;
                    }
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}
