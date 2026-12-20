//! Branchless multi-token (`1..=4`) AVX2+FMA raw-GGUF dot-product kernels
//! for `IQ3_XXS`, `IQ3_S`, and `IQ4_XS` Host-RAM MoE layers.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::format::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL, iq3xxs_sign_mask};

#[repr(align(32))]
struct SignLut([[u32; 8]; 256]);

const SIGN_LUT: SignLut = {
    let mut table = [[0_u32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            table[m][bit] = if (m & (1 << bit)) != 0 {
                0x8000_0000
            } else {
                0
            };
            bit += 1;
        }
        m += 1;
    }
    SignLut(table)
};

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16_fast(bytes: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, sh);
    let sh2 = _mm_movehl_ps(sh, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, sh2))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_grid8_signed(g0: u32, g1: u32, signs: u8) -> __m256 {
    let packed = u64::from(g0) | (u64::from(g1) << 32);
    let w_abs = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed as i64)));
    let mask = unsafe { _mm256_load_ps(SIGN_LUT.0[signs as usize].as_ptr().cast()) };
    _mm256_xor_ps(w_abs, mask)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn run_iq3_xxs_avx2(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    inputs: &[&[f32]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = inputs.len();
    let sblocks = row_bytes / 98;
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
                let mut acc = [_mm256_setzero_ps(); 4];
                for l in 0..4 {
                    let signs = iq3xxs_sign_mask(((word32 >> (7 * l)) & 0x7f) as u8);
                    let g0 = IQ3XXS_GRID[qs[group * 8 + 2 * l] as usize];
                    let g1 = IQ3XXS_GRID[qs[group * 8 + 2 * l + 1] as usize];
                    let w = unsafe { load_grid8_signed(g0, g1, signs) };
                    let x_off = sb * 256 + group * 32 + l * 8;
                    for gi in 0..glen {
                        let xv = unsafe { _mm256_loadu_ps(inputs[gi].as_ptr().add(x_off)) };
                        acc[gi] = _mm256_fmadd_ps(w, xv, acc[gi]);
                    }
                }
                for gi in 0..glen {
                    total[gi] += scale * unsafe { hsum256_ps(acc[gi]) };
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn run_iq3_s_avx2(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    inputs: &[&[f32]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = inputs.len();
    let sblocks = row_bytes / 110;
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
                let qh_byte = qh[group];
                let mut acc = [_mm256_setzero_ps(); 4];
                for l in 0..4 {
                    let i0 = usize::from(qs[group * 8 + 2 * l])
                        | (usize::from((qh_byte >> (2 * l)) & 1) << 8);
                    let i1 = usize::from(qs[group * 8 + 2 * l + 1])
                        | (usize::from((qh_byte >> (2 * l + 1)) & 1) << 8);
                    let sign_byte = signs_all[group * 4 + l];
                    let w = unsafe { load_grid8_signed(IQ3S_GRID[i0], IQ3S_GRID[i1], sign_byte) };
                    let x_off = sb * 256 + group * 32 + l * 8;
                    for gi in 0..glen {
                        let xv = unsafe { _mm256_loadu_ps(inputs[gi].as_ptr().add(x_off)) };
                        acc[gi] = _mm256_fmadd_ps(w, xv, acc[gi]);
                    }
                }
                for gi in 0..glen {
                    total[gi] += scale * unsafe { hsum256_ps(acc[gi]) };
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn run_iq4_xs_avx2(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    inputs: &[&[f32]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = inputs.len();
    let sblocks = row_bytes / 136;
    let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast()) };
    let mask0f = _mm_set1_epi8(0x0f);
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
                let lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
                let hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f));
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_i8)));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_i8)));
                let x_off = sb * 256 + sub * 32;
                for gi in 0..glen {
                    let xp = unsafe { inputs[gi].as_ptr().add(x_off) };
                    let a0 = _mm256_fmadd_ps(
                        w0,
                        unsafe { _mm256_loadu_ps(xp) },
                        _mm256_mul_ps(w1, unsafe { _mm256_loadu_ps(xp.add(8)) }),
                    );
                    let a1 = _mm256_fmadd_ps(
                        w2,
                        unsafe { _mm256_loadu_ps(xp.add(16)) },
                        _mm256_mul_ps(w3, unsafe { _mm256_loadu_ps(xp.add(24)) }),
                    );
                    total[gi] += scale * unsafe { hsum256_ps(_mm256_add_ps(a0, a1)) };
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn run_q4_k_avx2(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    inputs: &[&[f32]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = inputs.len();
    let sblocks = row_bytes / 144;
    let mask0f = _mm_set1_epi8(0x0f);
    for r in row_start..row_end {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut total = [0.0_f32; 4];
        for sb in 0..sblocks {
            let blk = &row[sb * 144..(sb + 1) * 144];
            let unit = unsafe { f16_fast(blk, 0) };
            let offset_unit = unsafe { f16_fast(blk, 2) };
            let factors = &blk[4..16];
            let qs = &blk[16..144];
            for g in 0..8 {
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
                let qbase = (g / 2) * 32;
                let shift = 4 * (g % 2);
                let raw0 = unsafe { _mm_loadu_si128(qs.as_ptr().add(qbase).cast()) };
                let raw1 = unsafe { _mm_loadu_si128(qs.as_ptr().add(qbase + 16).cast()) };
                let q0 = if shift == 0 {
                    _mm_and_si128(raw0, mask0f)
                } else {
                    _mm_and_si128(_mm_srli_epi16::<4>(raw0), mask0f)
                };
                let q1 = if shift == 0 {
                    _mm_and_si128(raw1, mask0f)
                } else {
                    _mm_and_si128(_mm_srli_epi16::<4>(raw1), mask0f)
                };
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q0)));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q1)));
                let x_off = sb * 256 + g * 32;
                for gi in 0..glen {
                    let xp = unsafe { inputs[gi].as_ptr().add(x_off) };
                    let x0 = unsafe { _mm256_loadu_ps(xp) };
                    let x1 = unsafe { _mm256_loadu_ps(xp.add(8)) };
                    let x2 = unsafe { _mm256_loadu_ps(xp.add(16)) };
                    let x3 = unsafe { _mm256_loadu_ps(xp.add(24)) };
                    let p0 = _mm256_fmadd_ps(w0, x0, _mm256_mul_ps(w1, x1));
                    let p1 = _mm256_fmadd_ps(w2, x2, _mm256_mul_ps(w3, x3));
                    let xs = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                    total[gi] += scale * unsafe { hsum256_ps(_mm256_add_ps(p0, p1)) }
                        - min * unsafe { hsum256_ps(xs) };
                }
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = total[gi];
        }
    }
}
