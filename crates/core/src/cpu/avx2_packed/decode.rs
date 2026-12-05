//! Vectorize the sequential block dot across output rows for one token.

use super::{expand, factors, store_group};
use crate::cpu::{
    Q8_VALUES,
    packed::{LANES, Packed, WeightBlock},
};
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn project(packed: &Packed, input: &[f32], output: &mut [f32]) {
    let groups = packed.rows.div_ceil(LANES);
    let mut first = 0;
    while first + 4 <= groups {
        // SAFETY: four complete packed groups (the final group may have padded rows).
        let values = unsafe { rows::<4>(packed, first, input) };
        for (i, value) in values.into_iter().enumerate() {
            store_group(output, (first + i) * LANES, value);
        }
        first += 4;
    }
    while first < groups {
        // SAFETY: one complete packed group.
        let [value] = unsafe { rows::<1>(packed, first, input) };
        store_group(output, first * LANES, value);
        first += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn rows<const R: usize>(packed: &Packed, first: usize, input: &[f32]) -> [__m256; R] {
    let weights: [&[WeightBlock]; R] = std::array::from_fn(|r| {
        let start = (first + r) * packed.blocks;
        &packed.weights[start..start + packed.blocks]
    });
    let scales: [&[[u16; LANES]]; R] = std::array::from_fn(|r| {
        let start = (first + r) * packed.blocks;
        &packed.scales[start..start + packed.blocks]
    });
    let mut sums = [_mm256_setzero_ps(); R];
    for (block, input) in input.chunks_exact(Q8_VALUES).enumerate() {
        let weights: [&WeightBlock; R] = std::array::from_fn(|r| &weights[r][block]);
        let mut dots = [_mm256_setzero_ps(); R];
        for (column, &input) in input.iter().enumerate() {
            let activation = _mm256_set1_ps(input);
            let start = column * LANES;
            for (dot, weight) in dots.iter_mut().zip(weights) {
                let weight = expand(&weight.0[start..start + LANES]);
                *dot = _mm256_add_ps(*dot, _mm256_mul_ps(weight, activation));
            }
        }
        for ((sum, dot), scale) in sums.iter_mut().zip(dots).zip(scales) {
            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(factors(&scale[block]), dot));
        }
    }
    sums
}
