//! Scalar-order F32 products over column-packed original Q8_0 weights.

mod decode;
mod prefill;

use super::packed::{LANES, Packed};
pub(in crate::cpu) use decode::project_groups as project_decode_groups;
pub(in crate::cpu) use decode::short_groups;
pub(in crate::cpu) use prefill::{prepare, project_groups as project_prefill_groups};
use std::arch::x86_64::*;

/// The caller has detected AVX2 and F16C and validated all shapes.
#[target_feature(enable = "avx2,f16c")]
pub(in crate::cpu) unsafe fn project(packed: &Packed, input: &[f32], output: &mut [f32]) {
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
    } else if input.len() / columns <= 4 {
        // Sparse expert batches often contain only two to four real tokens.
        unsafe {
            short_groups(
                packed,
                input,
                output.as_mut_ptr(),
                0,
                packed.rows.div_ceil(LANES),
            )
        };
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
