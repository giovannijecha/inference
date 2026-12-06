//! Eight-token by eight-output-row scalar-order kernel with an ephemeral input panel.

use super::{expand, factors};
use crate::cpu::{
    Q8_VALUES,
    packed::{LANES, Packed},
};
use std::arch::x86_64::*;

type VectorRow = [f32; LANES];

#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn project(packed: &Packed, input: &[f32], output: &mut [f32]) {
    let columns = packed.columns();
    let count = input.len() / columns;
    let groups = count.div_ceil(LANES);
    #[cfg(feature = "cpu-timing")]
    let start = std::time::Instant::now();
    // Token groups are vector lanes; each column holds eight exact F32 inputs.
    let mut panel = vec![[0.0; LANES]; groups * columns];
    prepare(input, columns, &mut panel);
    #[cfg(feature = "cpu-timing")]
    crate::cpu_timing::record_activation_preparation(start.elapsed());

    let mut sums = vec![[0.0; LANES]; groups * LANES];
    // SAFETY: all output rows belong to this caller and the validated buffer is complete.
    unsafe {
        project_groups(
            packed,
            &panel,
            count,
            output.as_mut_ptr(),
            0,
            packed.rows.div_ceil(LANES),
            &mut sums,
        )
    };
}

pub(crate) fn prepare(input: &[f32], columns: usize, panel: &mut [[f32; LANES]]) {
    panel.fill([0.0; LANES]);
    for (token, input) in input.chunks_exact(columns).enumerate() {
        let group = (token / LANES) * columns;
        let lane = token % LANES;
        for (column, &value) in panel[group..group + columns].iter_mut().zip(input) {
            column[lane] = value;
        }
    }
}

/// The caller owns disjoint eight-row groups and keeps all pointed-to buffers alive.
#[target_feature(enable = "avx2,f16c")]
pub(crate) unsafe fn project_groups(
    packed: &Packed,
    panel: &[[f32; LANES]],
    count: usize,
    output: *mut f32,
    first_group: usize,
    end_group: usize,
    sums: &mut Vec<[f32; LANES]>,
) {
    let columns = packed.columns();
    let groups = count.div_ceil(LANES);
    sums.resize(groups * LANES, [0.0; LANES]);
    for row in (first_group * LANES..end_group * LANES).step_by(LANES) {
        if row >= packed.rows {
            break;
        }
        sums.fill([0.0; LANES]);
        let first = (row / LANES) * packed.blocks;
        for block in 0..packed.blocks {
            let mut weights = [[0.0; LANES]; Q8_VALUES];
            let raw = &packed.weights[first + block].0;
            for (column, raw) in weights.iter_mut().zip(raw.chunks_exact(LANES)) {
                // SAFETY: one complete eight-F32 panel row.
                unsafe { _mm256_storeu_ps(column.as_mut_ptr(), expand(raw)) };
            }
            let mut scale = [0.0; LANES];
            // SAFETY: eight local factors.
            unsafe { _mm256_storeu_ps(scale.as_mut_ptr(), factors(&packed.scales[first + block])) };
            let mut group = 0;
            while group + 2 <= groups {
                let begin = group * columns + block * Q8_VALUES;
                let left = &panel[begin..begin + Q8_VALUES];
                let right = &panel[begin + columns..begin + columns + Q8_VALUES];
                let pair = &mut sums[group * LANES..(group + 2) * LANES];
                dot_pair::<0>(&weights, left, right, pair, &scale);
                dot_pair::<4>(&weights, left, right, pair, &scale);
                group += 2;
            }
            if group < groups {
                let begin = group * columns + block * Q8_VALUES;
                let input = &panel[begin..begin + Q8_VALUES];
                let dots = dot8(&weights, input);
                let sums = &mut sums[group * LANES..(group + 1) * LANES];
                accumulate(sums, dots, &scale);
            }
        }
        // Transpose only the real rows/tokens back into the shared token-major buffer.
        let valid_rows = (packed.rows - row).min(LANES);
        for token in 0..count {
            let group = (token / LANES) * LANES;
            let lane = token % LANES;
            let start = token * packed.rows + row;
            for (offset, sum) in sums[group..group + valid_rows].iter().enumerate() {
                // SAFETY: one unique token/output-row cell within the validated output.
                unsafe { *output.add(start + offset) = sum[lane] };
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn dot_pair<const ROW: usize>(
    weights: &[VectorRow; Q8_VALUES],
    left: &[VectorRow],
    right: &[VectorRow],
    sums: &mut [VectorRow],
    scale: &[f32; LANES],
) {
    let mut a = [_mm256_setzero_ps(); 4];
    let mut b = [_mm256_setzero_ps(); 4];
    for ((weights, left), right) in weights.iter().zip(left).zip(right) {
        // SAFETY: both input rows hold eight complete token activations.
        let left = unsafe { _mm256_loadu_ps(left.as_ptr()) };
        let right = unsafe { _mm256_loadu_ps(right.as_ptr()) };
        for row in 0..4 {
            let weight = _mm256_set1_ps(weights[ROW + row]);
            a[row] = _mm256_add_ps(a[row], _mm256_mul_ps(weight, left));
            b[row] = _mm256_add_ps(b[row], _mm256_mul_ps(weight, right));
        }
    }
    let scale = &scale[ROW..ROW + 4];
    accumulate(&mut sums[ROW..ROW + 4], a, scale);
    accumulate(&mut sums[LANES + ROW..LANES + ROW + 4], b, scale);
}

#[inline]
#[target_feature(enable = "avx2")]
fn accumulate<const R: usize>(sums: &mut [VectorRow], dots: [__m256; R], scale: &[f32]) {
    for ((sum, dot), &scale) in sums.iter_mut().zip(dots).zip(scale) {
        // SAFETY: one complete eight-token sum row.
        let prior = unsafe { _mm256_loadu_ps(sum.as_ptr()) };
        let next = _mm256_add_ps(prior, _mm256_mul_ps(_mm256_set1_ps(scale), dot));
        unsafe { _mm256_storeu_ps(sum.as_mut_ptr(), next) };
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn dot8(weights: &[VectorRow; Q8_VALUES], input: &[VectorRow]) -> [__m256; LANES] {
    let mut dots = [_mm256_setzero_ps(); LANES];
    for (weights, input) in weights.iter().zip(input) {
        // SAFETY: one complete vector of eight token activations.
        let activation = unsafe { _mm256_loadu_ps(input.as_ptr()) };
        for (dot, &weight) in dots.iter_mut().zip(weights) {
            let weight = _mm256_set1_ps(weight);
            // Maintain the original multiply rounding, then add in column order.
            *dot = _mm256_add_ps(*dot, _mm256_mul_ps(weight, activation));
        }
    }
    dots
}
