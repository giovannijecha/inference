//! Scalar-order F32 products over column-packed original Q8_0 weights.

mod decode;
mod prefill;

use super::packed::{LANES, Packed};
use std::arch::x86_64::*;

/// The caller has detected AVX2 and F16C and validated all shapes.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn project(packed: &Packed, input: &[f32], output: &mut [f32]) {
    let columns = packed.columns();
    if packed.exact_only {
        for (x, dst) in input
            .chunks_exact(columns)
            .zip(output.chunks_exact_mut(packed.rows))
        {
            packed.project_scalar(x, dst);
        }
    } else if input.len() == columns {
        // SAFETY: one complete token and the detected features.
        unsafe { decode::project(packed, input, output) };
    } else {
        // SAFETY: complete tokens at the validated matrix width.
        unsafe { prefill::project(packed, input, output) };
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn expand(bytes: &[u8]) -> __m256 {
    debug_assert_eq!(bytes.len(), LANES);
    // SAFETY: one complete group of eight signed weight bytes.
    let packed = unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) };
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn factors(scales: &[u16; LANES]) -> __m256 {
    // SAFETY: exactly eight binary16 values; unaligned load permitted.
    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(scales.as_ptr().cast()) })
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_group(output: &mut [f32], row: usize, value: __m256) {
    let valid = (output.len() - row).min(LANES);
    let target = &mut output[row..row + valid];
    if valid == LANES {
        // SAFETY: complete output group of eight floats.
        unsafe { _mm256_storeu_ps(target.as_mut_ptr(), value) };
    } else {
        let mut padded = [0.0; LANES];
        // SAFETY: eight local floats; copy only the valid tail.
        unsafe { _mm256_storeu_ps(padded.as_mut_ptr(), value) };
        target.copy_from_slice(&padded[..valid]);
    }
}
