//! AVX2+FMA vectorized dot-product kernels for IQ4_NL, IQ4_XS, IQ3_XXS, and IQ3_S.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::cpu::half;
use crate::format::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL, iq3xxs_sign_mask};
use crate::ops::WeightType;

#[inline]
fn word(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_block32(lut: __m128i, mask0f: __m128i, qs: &[u8], x: &[f32]) -> f32 {
    // SAFETY: callers validate qs.len() >= 16 and x.len() >= 32.
    unsafe {
        let raw = _mm_loadu_si128(qs.as_ptr().cast());
        let lo_idx = _mm_and_si128(raw, mask0f);
        let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
        let lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
        let hi_i8 = _mm_shuffle_epi8(lut, hi_idx);

        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_i8)));
        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_i8)));

        let x0 = _mm256_loadu_ps(x.as_ptr());
        let x1 = _mm256_loadu_ps(x.as_ptr().add(8));
        let x2 = _mm256_loadu_ps(x.as_ptr().add(16));
        let x3 = _mm256_loadu_ps(x.as_ptr().add(24));

        let acc0 = _mm256_fmadd_ps(w0, x0, _mm256_mul_ps(w1, x1));
        let acc1 = _mm256_fmadd_ps(w2, x2, _mm256_mul_ps(w3, x3));
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_nl_avx2(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: KVALUES_IQ4NL has 16 bytes; block & input chunks are validated by CpuMatrix.
    unsafe {
        let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());
        let mask0f = _mm_set1_epi8(0x0f);
        let mut total = 0.0_f32;
        for (blk, xs) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
            let scale = half(word(blk, 0));
            total += scale * dot_iq4_block32(lut, mask0f, &blk[2..18], xs);
        }
        total
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_xs_avx2(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: KVALUES_IQ4NL has 16 bytes; superblock & input chunks are validated by CpuMatrix.
    unsafe {
        let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast());
        let mask0f = _mm_set1_epi8(0x0f);
        let mut total = 0.0_f32;
        for (blk, xs) in row.chunks_exact(136).zip(x.chunks_exact(256)) {
            let base = half(word(blk, 0));
            let scales_h = word(blk, 2);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            for sub in 0..8 {
                let low = (scales_l[sub / 2] >> (4 * (sub % 2))) & 0x0f;
                let high = ((scales_h >> (2 * sub)) & 0x03) as u8;
                let scale = base * (i32::from(low | (high << 4)) - 32) as f32;
                total += scale
                    * dot_iq4_block32(
                        lut,
                        mask0f,
                        &qs[sub * 16..sub * 16 + 16],
                        &xs[sub * 32..sub * 32 + 32],
                    );
            }
        }
        total
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_8_grid_signed(g0: u32, g1: u32, signs: u8, x: &[f32]) -> __m256 {
    // SAFETY: x has at least 8 f32 elements.
    unsafe {
        let b0 = g0.to_le_bytes();
        let b1 = g1.to_le_bytes();
        let w = [
            if (signs & 0x01) != 0 {
                -f32::from(b0[0])
            } else {
                f32::from(b0[0])
            },
            if (signs & 0x02) != 0 {
                -f32::from(b0[1])
            } else {
                f32::from(b0[1])
            },
            if (signs & 0x04) != 0 {
                -f32::from(b0[2])
            } else {
                f32::from(b0[2])
            },
            if (signs & 0x08) != 0 {
                -f32::from(b0[3])
            } else {
                f32::from(b0[3])
            },
            if (signs & 0x10) != 0 {
                -f32::from(b1[0])
            } else {
                f32::from(b1[0])
            },
            if (signs & 0x20) != 0 {
                -f32::from(b1[1])
            } else {
                f32::from(b1[1])
            },
            if (signs & 0x40) != 0 {
                -f32::from(b1[2])
            } else {
                f32::from(b1[2])
            },
            if (signs & 0x80) != 0 {
                -f32::from(b1[3])
            } else {
                f32::from(b1[3])
            },
        ];
        _mm256_mul_ps(_mm256_loadu_ps(w.as_ptr()), _mm256_loadu_ps(x.as_ptr()))
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_xxs_avx2(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: superblock & input chunks are validated by CpuMatrix.
    unsafe {
        let mut total = 0.0_f32;
        for (blk, xs) in row.chunks_exact(98).zip(x.chunks_exact(256)) {
            let base = half(word(blk, 0));
            let qs = &blk[2..66];
            let aux = &blk[66..98];
            for group in 0..8 {
                let word32 = u32::from_le_bytes(aux[group * 4..group * 4 + 4].try_into().unwrap());
                let scale = base * (0.5 + (word32 >> 28) as f32) * 0.5;
                let mut acc = _mm256_setzero_ps();
                for l in 0..4 {
                    let signs = iq3xxs_sign_mask(((word32 >> (7 * l)) & 0x7f) as u8);
                    let g0 = IQ3XXS_GRID[qs[group * 8 + 2 * l] as usize];
                    let g1 = IQ3XXS_GRID[qs[group * 8 + 2 * l + 1] as usize];
                    acc = _mm256_add_ps(
                        acc,
                        dot_8_grid_signed(
                            g0,
                            g1,
                            signs,
                            &xs[group * 32 + l * 8..group * 32 + l * 8 + 8],
                        ),
                    );
                }
                total += scale * hsum256_ps(acc);
            }
        }
        total
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_s_avx2(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: superblock & input chunks are validated by CpuMatrix.
    unsafe {
        let mut total = 0.0_f32;
        for (blk, xs) in row.chunks_exact(110).zip(x.chunks_exact(256)) {
            let base = half(word(blk, 0));
            let qs = &blk[2..66];
            let qh = &blk[66..74];
            let signs_all = &blk[74..106];
            let scales = &blk[106..110];
            for group in 0..8 {
                let nibble = (scales[group / 2] >> (4 * (group % 2))) & 0x0f;
                let scale = base * f32::from(1 + 2 * nibble);
                let qh_byte = qh[group];
                let mut acc = _mm256_setzero_ps();
                for l in 0..4 {
                    let i0 = usize::from(qs[group * 8 + 2 * l])
                        | (usize::from((qh_byte >> (2 * l)) & 1) << 8);
                    let i1 = usize::from(qs[group * 8 + 2 * l + 1])
                        | (usize::from((qh_byte >> (2 * l + 1)) & 1) << 8);
                    let sign_byte = signs_all[group * 4 + l];
                    acc = _mm256_add_ps(
                        acc,
                        dot_8_grid_signed(
                            IQ3S_GRID[i0],
                            IQ3S_GRID[i1],
                            sign_byte,
                            &xs[group * 32 + l * 8..group * 32 + l * 8 + 8],
                        ),
                    );
                }
                total += scale * hsum256_ps(acc);
            }
        }
        total
    }
}

/// Fast AVX2+FMA row dot product for IQ formats. Caller must ensure AVX2+FMA is available.
pub(in crate::cpu) unsafe fn project_iq_avx2(kind: WeightType, row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: caller guarantees AVX2 + FMA support on this x86_64 CPU.
    unsafe {
        match kind {
            WeightType::Iq4Nl => dot_iq4_nl_avx2(row, x),
            WeightType::Iq4Xs => dot_iq4_xs_avx2(row, x),
            WeightType::Iq3Xxs => dot_iq3_xxs_avx2(row, x),
            WeightType::Iq3S => dot_iq3_s_avx2(row, x),
            _ => unreachable!("non-IQ kind passed to project_iq_avx2"),
        }
    }
}
