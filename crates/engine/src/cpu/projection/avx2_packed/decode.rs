//! Vectorize the sequential block dot across output rows for one token.

use super::{expand, factors};
use crate::cpu::{
    Q8_VALUES,
    packed::{LANES, Packed, WeightBlock},
};
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn project(packed: &Packed, input: &[f32], output: &mut [f32]) {
    // SAFETY: the complete output belongs to this caller.
    unsafe {
        project_groups(
            packed,
            input,
            output.as_mut_ptr(),
            0,
            packed.rows.div_ceil(LANES),
        )
    };
}

/// Writes complete, nonoverlapping eight-row groups into the full output.
#[target_feature(enable = "avx2,f16c")]
pub(crate) unsafe fn project_groups(
    packed: &Packed,
    input: &[f32],
    output: *mut f32,
    first_group: usize,
    end_group: usize,
) {
    let groups = packed.rows.div_ceil(LANES);
    let mut first = first_group;
    let end = end_group.min(groups);
    while first + 4 <= end {
        // SAFETY: four complete packed groups (the final group may have padded rows).
        let values = unsafe { rows::<4>(packed, first, input) };
        for (i, value) in values.into_iter().enumerate() {
            // SAFETY: assigned group has at most eight valid output rows.
            unsafe { store_group_ptr(output, packed.rows, (first + i) * LANES, value) };
        }
        first += 4;
    }
    while first < end {
        // SAFETY: one complete packed group.
        let [value] = unsafe { rows::<1>(packed, first, input) };
        // SAFETY: assigned group has at most eight valid output rows.
        unsafe { store_group_ptr(output, packed.rows, first * LANES, value) };
        first += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn store_group_ptr(output: *mut f32, rows: usize, first: usize, value: __m256) {
    let valid = (rows - first).min(LANES);
    if valid == LANES {
        // SAFETY: the assigned range contains eight output floats.
        unsafe { _mm256_storeu_ps(output.add(first), value) };
    } else {
        let mut tail = [0.0; LANES];
        unsafe { _mm256_storeu_ps(tail.as_mut_ptr(), value) };
        for (i, &v) in tail[..valid].iter().enumerate() {
            unsafe { *output.add(first + i) = v };
        }
    }
}

/// Reuse each eight-row weight vector for every real token in a small batch.
/// The caller owns [first, end) row groups, exactly as for decode.
#[target_feature(enable = "avx2,f16c")]
pub(crate) unsafe fn short_groups(
    packed: &Packed,
    input: &[f32],
    output: *mut f32,
    first: usize,
    end: usize,
) {
    match input.len() / packed.columns() {
        2 => unsafe { short::<2>(packed, input, output, first, end) },
        3 => unsafe { short::<3>(packed, input, output, first, end) },
        4 => unsafe { short::<4>(packed, input, output, first, end) },
        _ => unreachable!("small packed projection shape"),
    }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn short<const N: usize>(
    packed: &Packed,
    input: &[f32],
    output: *mut f32,
    first: usize,
    end: usize,
) {
    let columns = packed.columns();
    for group in first..end {
        let start = group * packed.blocks;
        let mut sums = [_mm256_setzero_ps(); N];
        for b in 0..packed.blocks {
            let mut dots = [_mm256_setzero_ps(); N];
            let block = &packed.weights[start + b].0;
            let tokens: [&[f32]; N] =
                std::array::from_fn(|t| &input[t * columns + b * Q8_VALUES..][..Q8_VALUES]);
            for (k, bytes) in block.chunks_exact(LANES).enumerate() {
                let weight = expand(bytes);
                for (dot, token) in dots.iter_mut().zip(tokens) {
                    *dot = _mm256_add_ps(*dot, _mm256_mul_ps(weight, _mm256_set1_ps(token[k])));
                }
            }
            let scale = factors(&packed.scales[start + b]);
            for (sum, dot) in sums.iter_mut().zip(dots) {
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, dot));
            }
        }
        for (t, sum) in sums.into_iter().enumerate() {
            // SAFETY: the caller checked the token-major output and assigned
            // this complete row group (including a possible final row tail).
            unsafe {
                store_group_ptr(output.add(t * packed.rows), packed.rows, group * LANES, sum)
            };
        }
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
