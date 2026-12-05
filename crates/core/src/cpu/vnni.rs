//! Integer dot planes with the scalar Q8_0 block/row summation order.

mod activation;

use super::packed::{LANES, Packed, WeightBlock};
use crate::cpu::Q8_VALUES;
use activation::{Block, PLANES};
use std::arch::x86_64::*;

/// The caller has detected AVX-VNNI, AVX2 and F16C and validated the shape.
#[target_feature(enable = "avx2,avxvnni,f16c")]
pub(super) unsafe fn project(packed: &Packed, input: &[f32], output: &mut [f32]) {
    let columns = packed.columns();
    let count = input.len() / columns;
    if packed.exact_only {
        for (x, dst) in input
            .chunks_exact(columns)
            .zip(output.chunks_exact_mut(packed.rows))
        {
            packed.project_scalar(x, dst);
        }
        return;
    }
    #[cfg(feature = "cpu-timing")]
    let preparation_start = std::time::Instant::now();
    let prepared = input
        .chunks_exact(Q8_VALUES)
        .map(Block::new)
        .collect::<Option<Vec<_>>>();
    #[cfg(feature = "cpu-timing")]
    crate::cpu_timing::record_activation_preparation(preparation_start.elapsed());
    let Some(prepared) = prepared else {
        if count == 1 {
            packed.project_scalar(input, output);
        } else {
            // Preserve token-local arithmetic on mixed ordinary/exceptional input.
            for (x, dst) in input
                .chunks_exact(columns)
                .zip(output.chunks_exact_mut(packed.rows))
            {
                // SAFETY: same detected features, now one complete token.
                unsafe { project(packed, x, dst) };
            }
        }
        return;
    };
    for row in (0..packed.rows).step_by(LANES) {
        let first = (row / LANES) * packed.blocks;
        let scales = &packed.scales[first..first + packed.blocks];
        let weights = &packed.weights[first..first + packed.blocks];
        // Four tokens with two planes each retain eight independent dot chains.
        // A larger causal tile reuses this row group for successive microtiles.
        let mut token = 0;
        while token + 4 <= count {
            let inputs = std::array::from_fn(|i| {
                &prepared[(token + i) * packed.blocks..(token + i + 1) * packed.blocks]
            });
            // SAFETY: complete packed rows, blocks and the corresponding activation planes.
            let sums = unsafe { rows::<4>(weights, scales, inputs) };
            store_rows(output, packed.rows, row, token, sums);
            token += 4;
        }
        if token + 2 <= count {
            let inputs = std::array::from_fn(|i| {
                &prepared[(token + i) * packed.blocks..(token + i + 1) * packed.blocks]
            });
            // SAFETY: complete packed rows and the two-token tail.
            let sums = unsafe { rows::<2>(weights, scales, inputs) };
            store_rows(output, packed.rows, row, token, sums);
            token += 2;
        }
        if token < count {
            let inputs = [&prepared[token * packed.blocks..(token + 1) * packed.blocks]];
            // SAFETY: same validated shape as above, for a single token.
            let sums = unsafe { rows::<1>(weights, scales, inputs) };
            store_rows(output, packed.rows, row, token, sums);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn rows<const T: usize>(
    weights: &[WeightBlock],
    scales: &[[u16; LANES]],
    inputs: [&[Block]; T],
) -> [__m256; T] {
    let mut sums = [_mm256_setzero_ps(); T];
    for (index, (weights, scale)) in weights.iter().zip(scales).enumerate() {
        let blocks: [&Block; T] = std::array::from_fn(|i| &inputs[i][index]);
        let mut dot = [[_mm256_setzero_si256(); PLANES]; T];
        for (group, weights) in weights.0.chunks_exact(16).enumerate() {
            // SAFETY: aligned block and 16-byte groups; sign extension preserves
            // every original byte as a signed 16-bit lane in the register.
            let weights = _mm256_cvtepi8_epi16(unsafe { _mm_load_si128(weights.as_ptr().cast()) });
            for token in 0..T {
                for (accumulator, &input) in dot[token].iter_mut().zip(&blocks[token].groups[group])
                {
                    let input = _mm256_set1_epi32(input as i32);
                    *accumulator = _mm256_dpwssd_avx_epi32(*accumulator, weights, input);
                }
            }
        }
        // SAFETY: exactly eight binary16 scales; unaligned load permitted.
        let scale = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(scale.as_ptr().cast()) });
        for token in 0..T {
            let combined = combine(dot[token]);
            let act_dot = _mm256_mul_ps(combined, _mm256_set1_ps(blocks[token].step));
            sums[token] = _mm256_add_ps(sums[token], _mm256_mul_ps(scale, act_dot));
        }
    }
    sums
}

#[inline]
#[target_feature(enable = "avx2")]
fn combine(dot: [__m256i; PLANES]) -> __m256 {
    // Each plane is exact i32; the reconstructed integer dot fits in F64.
    // Form it before rounding once to F32, avoiding cancellation between planes.
    let lo = combine4(dot.map(|value| _mm256_castsi256_si128(value)));
    let hi = combine4(dot.map(|value| _mm256_extracti128_si256::<1>(value)));
    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
}

#[inline]
#[target_feature(enable = "avx2")]
fn combine4(dot: [__m128i; PLANES]) -> __m128 {
    let [low, high] = dot.map(|value| _mm256_cvtepi32_pd(value));
    _mm256_cvtpd_ps(_mm256_add_pd(
        _mm256_mul_pd(high, _mm256_set1_pd(65_536.0)),
        low,
    ))
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_rows<const T: usize>(
    output: &mut [f32],
    rows: usize,
    row: usize,
    token: usize,
    sums: [__m256; T],
) {
    let valid = (rows - row).min(LANES);
    for (i, sum) in sums.into_iter().enumerate() {
        let start = (token + i) * rows + row;
        let mut values = [0.0; LANES];
        // SAFETY: exactly eight F32 slots, unaligned store permitted.
        unsafe { _mm256_storeu_ps(values.as_mut_ptr(), sum) };
        output[start..start + valid].copy_from_slice(&values[..valid]);
    }
}
