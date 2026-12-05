//! Single-thread Q8_0 projection with vector products and a lane reduction.

use super::{Q8_BYTES, Q8_VALUES, half};
use std::arch::x86_64::*;

/// The caller must have detected AVX2 on the executing CPU.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn project(weights: &[u8], row_bytes: usize, input: &[f32], output: &mut [f32]) {
    for (row, value) in weights.chunks_exact(row_bytes).zip(output) {
        let mut sum = 0.0;
        for (block, columns) in row
            .chunks_exact(Q8_BYTES)
            .zip(input.chunks_exact(Q8_VALUES))
        {
            let scale = half(u16::from_le_bytes([block[0], block[1]]));
            // Four groups of eight signed bytes and F32 activations. Lanes
            // accumulate separately; their final reduction is not the scalar
            // summation order. Scales and row-level accumulation are unchanged.
            let mut products = _mm256_setzero_ps();
            for i in [0, 8, 16, 24] {
                // SAFETY: chunks_exact gives 34 bytes and 32 floats. This
                // reads bytes 2+i..2+i+8 and floats i..i+8, both unaligned.
                let (packed, activations) = unsafe {
                    (
                        _mm_loadl_epi64(block.as_ptr().add(2 + i).cast()),
                        _mm256_loadu_ps(columns.as_ptr().add(i)),
                    )
                };
                let signed = _mm256_cvtepi8_epi32(packed);
                products = _mm256_add_ps(
                    products,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(signed), activations),
                );
            }
            sum += scale * reduce_products(products);
        }
        *value = sum;
    }
}

/// # Safety
/// The caller must have detected AVX2 and checked that `weights` holds Q8_0
/// rows of `row_bytes` bytes and both buffers hold exactly `TILE`
/// tokens at the matrix's input and output widths.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn project_tile<const TILE: usize>(
    weights: &[u8],
    row_bytes: usize,
    input: &[f32],
    output: &mut [f32],
) {
    let columns = input.len() / TILE;
    let rows = output.len() / TILE;
    for (row_index, row) in weights.chunks_exact(row_bytes).enumerate() {
        let mut sums = [0.0; TILE];
        for (block_index, block) in row.chunks_exact(Q8_BYTES).enumerate() {
            let scale = half(u16::from_le_bytes([block[0], block[1]]));
            let mut products = [_mm256_setzero_ps(); TILE];
            // Share each expanded group across the tile. Each token still
            // accumulates the groups and reduces lanes in the single-token order.
            for i in [0, 8, 16, 24] {
                // SAFETY: block has 34 bytes; 2+i..2+i+8 lies in its weight
                // bytes for each i. The load does not require SIMD alignment.
                let packed = unsafe { _mm_loadl_epi64(block.as_ptr().add(2 + i).cast()) };
                let expanded = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed));
                let column = block_index * Q8_VALUES + i;
                for (token, product) in products.iter_mut().enumerate() {
                    let offset = token * columns + column;
                    // SAFETY: block_index selects a complete 32-float block
                    // in this token, and i+8 <= 32. The load is unaligned.
                    let activations = unsafe { _mm256_loadu_ps(input.as_ptr().add(offset)) };
                    *product = _mm256_add_ps(*product, _mm256_mul_ps(expanded, activations));
                }
            }
            for (sum, product) in sums.iter_mut().zip(products) {
                *sum += scale * reduce_products(product);
            }
        }
        for (token, sum) in sums.into_iter().enumerate() {
            output[token * rows + row_index] = sum;
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn reduce_products(products: __m256) -> f32 {
    let four = _mm_add_ps(
        _mm256_castps256_ps128(products),
        _mm256_extractf128_ps::<1>(products),
    );
    let two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps::<0x55>(two, two)))
}
