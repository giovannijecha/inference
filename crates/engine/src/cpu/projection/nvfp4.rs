//! Scalar and AVX2+FMA CPU kernels for `GGML_TYPE_NVFP4` (type 40).
//!
//! Each 36-byte block encodes 64 values across 4 sub-blocks of 16 elements:
//! - `block[0..4]`: 4 unsigned E4M3FN (`UE4M3`) sub-block scales `d[s]`.
//! - `block[4..36]`: 32 packed FP4 E2M1 nibble bytes (`8` bytes per sub-block `s`).
//!   Within sub-block `s` (`0..4`), byte `qs[s * 8 + j]` (`j = 0..8`) stores:
//!   - low nibble (`& 0x0f`): element `s * 16 + j`
//!   - high nibble (`>> 4`): element `s * 16 + 8 + j`

/// Exact 16-entry FP4 E2M1 value table.
pub(crate) const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decodes one `UE4M3` scale byte into `f32`, matching GGML `block_nvfp4`.
#[inline]
pub(crate) fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let e = u32::from((x >> 3) & 0x0f);
    let m = u32::from(x & 0x07);
    if e == 0 {
        (m as f32) * (1.0 / 512.0)
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

/// Emits all 64 coefficients of one `NVFP4` block in ascending column order.
pub(crate) fn decode_block(block: &[u8], emit: &mut impl FnMut(f32)) {
    let qs = &block[4..36];
    for sub in 0..4 {
        let d = ue4m3_to_f32(block[sub]);
        let sub_qs = &qs[sub * 8..sub * 8 + 8];
        for &byte in sub_qs {
            emit(d * FP4_E2M1[usize::from(byte & 0x0f)]);
        }
        for &byte in sub_qs {
            emit(d * FP4_E2M1[usize::from(byte >> 4)]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::ue4m3_to_f32;
    use std::arch::x86_64::*;

    /// 2× exact signed FP4 E2M1 integer LUT (fits in `i8`, range `-12..=12`).
    const FP4_2X_LUT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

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
    unsafe fn lut8_to_f32(nibbles8: __m128i, lut: __m128i) -> __m256 {
        let vals_i8 = _mm_shuffle_epi8(lut, nibbles8);
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals_i8))
    }

    /// AVX2+FMA single-row dot product for `NVFP4`.
    #[target_feature(enable = "avx2,fma")]
    pub(in crate::cpu) unsafe fn dot_nvfp4_avx2(row: &[u8], x: &[f32]) -> f32 {
        // SAFETY: caller ensures AVX2 + FMA support and validated 64-elem block alignment.
        let lut = unsafe { _mm_loadu_si128(FP4_2X_LUT.as_ptr().cast()) };
        let mask_lo = _mm_set1_epi8(0x0f);
        let mut total = 0.0_f32;
        for (blk, xs) in row.chunks_exact(36).zip(x.chunks_exact(64)) {
            let qs = &blk[4..36];
            for (sub, &scale_byte) in blk.iter().enumerate().take(4) {
                let d_half = 0.5_f32 * ue4m3_to_f32(scale_byte);
                let raw8 = unsafe { _mm_loadl_epi64(qs.as_ptr().add(sub * 8).cast()) };
                let lo_nibs = _mm_and_si128(raw8, mask_lo);
                let hi_nibs = _mm_and_si128(_mm_srli_epi16::<4>(raw8), mask_lo);
                let w_lo = unsafe { lut8_to_f32(lo_nibs, lut) };
                let w_hi = unsafe { lut8_to_f32(hi_nibs, lut) };
                let xp = unsafe { xs.as_ptr().add(sub * 16) };
                let x_lo = unsafe { _mm256_loadu_ps(xp) };
                let x_hi = unsafe { _mm256_loadu_ps(xp.add(8)) };
                let prod = _mm256_fmadd_ps(w_lo, x_lo, _mm256_mul_ps(w_hi, x_hi));
                total += d_half * unsafe { hsum256_ps(prod) };
            }
        }
        total
    }

    /// Multi-token (`1..=4`) AVX2+FMA `NVFP4` row-range projection for CPU-executed MoE.
    #[target_feature(enable = "avx2,fma")]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) unsafe fn run_nvfp4_avx2(
        weights: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        inputs: &[&[f32]],
        out: &mut [f32],
        out_stride: usize,
    ) {
        let glen = inputs.len();
        let blocks = row_bytes / 36;
        let lut = unsafe { _mm_loadu_si128(FP4_2X_LUT.as_ptr().cast()) };
        let mask_lo = _mm_set1_epi8(0x0f);
        for r in row_start..row_end {
            let row = unsafe { weights.as_ptr().add(r * row_bytes) };
            let mut acc = [0.0_f32; 4];
            for b in 0..blocks {
                let bp = unsafe { row.add(b * 36) };
                for sub in 0..4 {
                    let d_half = 0.5_f32 * ue4m3_to_f32(unsafe { *bp.add(sub) });
                    let raw8 = unsafe { _mm_loadl_epi64(bp.add(4 + sub * 8).cast()) };
                    let lo_nibs = _mm_and_si128(raw8, mask_lo);
                    let hi_nibs = _mm_and_si128(_mm_srli_epi16::<4>(raw8), mask_lo);
                    let w_lo = unsafe { lut8_to_f32(lo_nibs, lut) };
                    let w_hi = unsafe { lut8_to_f32(hi_nibs, lut) };
                    let col_off = b * 64 + sub * 16;
                    for gi in 0..glen {
                        let xp = unsafe { inputs[gi].as_ptr().add(col_off) };
                        let x_lo = unsafe { _mm256_loadu_ps(xp) };
                        let x_hi = unsafe { _mm256_loadu_ps(xp.add(8)) };
                        let prod = _mm256_fmadd_ps(w_lo, x_lo, _mm256_mul_ps(w_hi, x_hi));
                        acc[gi] += d_half * unsafe { hsum256_ps(prod) };
                    }
                }
            }
            for gi in 0..glen {
                out[gi * out_stride + r] = acc[gi];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(in crate::cpu) use avx2::dot_nvfp4_avx2;
#[cfg(target_arch = "x86_64")]
#[cfg(any(test, feature = "cuda"))]
pub(crate) use avx2::run_nvfp4_avx2;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::projection::encoded;
    use crate::ops::WeightType;

    #[test]
    fn ue4m3_table_matches_exact_spec_across_all_256_bytes() {
        for x in 0..=255_u8 {
            let expected = if x == 0 || x == 0x7f {
                0.0_f32
            } else {
                let e = i32::from((x >> 3) & 0x0f);
                let m = f32::from(x & 0x07);
                if e == 0 {
                    m * 2.0_f32.powi(-9)
                } else {
                    (1.0 + m * 0.125) * 2.0_f32.powi(e - 7)
                }
            };
            assert_eq!(
                ue4m3_to_f32(x).to_bits(),
                expected.to_bits(),
                "UE4M3 mismatch at byte {x:#04x}"
            );
        }
        assert_eq!(ue4m3_to_f32(0x38), 1.0);
        assert_eq!(ue4m3_to_f32(0x7e), 448.0);
        assert_eq!(ue4m3_to_f32(0x01), 1.0 / 512.0);
    }

    #[test]
    fn nvfp4_decode_layout_and_avx2_match_scalar() {
        // One 64-element block exercising all 16 E2M1 codes and 4 distinct UE4M3 scales.
        let mut blk = [0_u8; 36];
        blk[0..4].copy_from_slice(&[0x38, 0x40, 0x30, 0x44]); // 1.0, 2.0, 0.5, 3.0
        for sub in 0..4 {
            for j in 0..8 {
                let lo = ((sub * 3 + j) & 0x0f) as u8;
                let hi = ((sub * 5 + j + 8) & 0x0f) as u8;
                blk[4 + sub * 8 + j] = lo | (hi << 4);
            }
        }
        let mut vals = [0.0_f32; 64];
        encoded::read(WeightType::Nvfp4, &blk, &mut vals);
        for sub in 0..4 {
            let d = ue4m3_to_f32(blk[sub]);
            for j in 0..8 {
                let byte = blk[4 + sub * 8 + j];
                assert_eq!(vals[sub * 16 + j], d * FP4_E2M1[usize::from(byte & 0x0f)]);
                assert_eq!(vals[sub * 16 + 8 + j], d * FP4_E2M1[usize::from(byte >> 4)]);
            }
        }

        // Multi-block dot parity between scalar and AVX2 paths.
        let cols = 256;
        let rows = 5;
        let row_bytes = WeightType::Nvfp4.row_bytes(cols).unwrap();
        let mut weights = vec![0_u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..(cols / 64) {
                let dst = &mut weights[r * row_bytes + b * 36..r * row_bytes + (b + 1) * 36];
                for (s, slot) in dst.iter_mut().enumerate().take(4) {
                    *slot = (0x28 + ((r * 7 + b * 5 + s * 3) % 0x30)) as u8;
                }
                for k in 0..32 {
                    dst[4 + k] = ((r * 37 + b * 19 + k * 13) & 0xff) as u8;
                }
            }
        }
        WeightType::Nvfp4.validate(&weights).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.17).sin()) * 0.5).collect();
        let mut expected = vec![0.0_f32; rows];
        for r in 0..rows {
            let row = &weights[r * row_bytes..(r + 1) * row_bytes];
            expected[r] = encoded::project(WeightType::Nvfp4, row, &x);
        }

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            for r in 0..rows {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                let got = unsafe { dot_nvfp4_avx2(row, &x) };
                assert!(
                    (got - expected[r]).abs() <= 1e-4 * expected[r].abs().max(1.0),
                    "row {r}: avx2={got} vs scalar={}",
                    expected[r]
                );
            }
            let mut out = vec![0.0_f32; rows];
            unsafe {
                run_nvfp4_avx2(&weights, row_bytes, 0, rows, &[&x], &mut out, rows);
            }
            for r in 0..rows {
                assert!(
                    (out[r] - expected[r]).abs() <= 1e-4 * expected[r].abs().max(1.0),
                    "multi row {r}: {} vs {}",
                    out[r],
                    expected[r]
                );
            }
        }
    }
}
