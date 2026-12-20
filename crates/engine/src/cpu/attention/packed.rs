//! Eight key positions per AVX2 vector, preserving column order in each dot.

use super::History;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub(super) unsafe fn scores(
    keys: &[f32],
    mut slot: usize,
    stride: usize,
    head: usize,
    query: &[f32],
    scale: f32,
    mut scores: &mut [f32],
) {
    let capacity = keys.len() / stride;
    let scale = _mm256_set1_ps(scale);
    while !scores.is_empty() {
        let begin = (slot / 8 * stride + head) * 8;
        let lane = slot % 8;
        let n = if lane == 0 && scores.len() >= 32 && capacity - slot >= 32 {
            32
        } else {
            scores.len().min(8 - lane)
        };
        let (output, rest) = scores.split_at_mut(n);
        if n == 32 {
            // Four independent key panels share each query broadcast.
            let dots = unsafe { dot_groups::<4>(&keys[begin..], stride, query) };
            for (dst, dot) in output.chunks_exact_mut(8).zip(dots) {
                unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_mul_ps(dot, scale)) };
            }
        } else {
            let [dot] = unsafe { dot_groups::<1>(&keys[begin..], stride, query) };
            let result = _mm256_mul_ps(dot, scale);
            if n == 8 {
                unsafe { _mm256_storeu_ps(output.as_mut_ptr(), result) };
            } else {
                let mut values = [0.0; 8];
                unsafe { _mm256_storeu_ps(values.as_mut_ptr(), result) };
                output.copy_from_slice(&values[lane..lane + n]);
            }
        }
        scores = rest;
        slot += n;
        if slot == capacity {
            slot = 0;
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_groups<const N: usize>(keys: &[f32], stride: usize, query: &[f32]) -> [__m256; N] {
    let columns: [&[f32]; N] = std::array::from_fn(|i| {
        let offset = i * 8 * stride;
        &keys[offset..offset + query.len() * 8]
    });
    let mut dots = [_mm256_setzero_ps(); N];
    for (column, &q) in query.iter().enumerate() {
        let q = _mm256_set1_ps(q);
        for (sum, panel) in dots.iter_mut().zip(columns) {
            // SAFETY: each panel contains all query columns with eight key positions each.
            let keys = unsafe { _mm256_loadu_ps(panel.as_ptr().add(column * 8)) };
            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(q, keys));
        }
    }
    dots
}

#[cfg(test)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scores_pair(
    keys: &[f32],
    mut slot: usize,
    stride: usize,
    head: usize,
    queries: [&[f32]; 2],
    scale: f32,
    scores: [&mut [f32]; 2],
) {
    let capacity = keys.len() / stride;
    let scale = _mm256_set1_ps(scale);
    let [mut left, mut right] = scores;
    while !left.is_empty() {
        let begin = (slot / 8 * stride + head) * 8;
        let lane = slot % 8;
        let n = if lane == 0 && left.len() >= 32 && capacity - slot >= 32 {
            32
        } else {
            left.len().min(8 - lane)
        };
        let (output_left, rest_left) = left.split_at_mut(n);
        let (output_right, rest_right) = right.split_at_mut(n);
        if n == 32 {
            let [a, b] = unsafe { dot_groups_pair::<4>(&keys[begin..], stride, queries) };
            for ((dst_a, dst_b), (dot_a, dot_b)) in output_left
                .chunks_exact_mut(8)
                .zip(output_right.chunks_exact_mut(8))
                .zip(a.into_iter().zip(b))
            {
                unsafe {
                    _mm256_storeu_ps(dst_a.as_mut_ptr(), _mm256_mul_ps(dot_a, scale));
                    _mm256_storeu_ps(dst_b.as_mut_ptr(), _mm256_mul_ps(dot_b, scale));
                }
            }
        } else {
            let [[a], [b]] = unsafe { dot_groups_pair::<1>(&keys[begin..], stride, queries) };
            let a = _mm256_mul_ps(a, scale);
            let b = _mm256_mul_ps(b, scale);
            if n == 8 {
                unsafe {
                    _mm256_storeu_ps(output_left.as_mut_ptr(), a);
                    _mm256_storeu_ps(output_right.as_mut_ptr(), b);
                }
            } else {
                let mut values_a = [0.0; 8];
                let mut values_b = [0.0; 8];
                unsafe {
                    _mm256_storeu_ps(values_a.as_mut_ptr(), a);
                    _mm256_storeu_ps(values_b.as_mut_ptr(), b);
                }
                output_left.copy_from_slice(&values_a[lane..lane + n]);
                output_right.copy_from_slice(&values_b[lane..lane + n]);
            }
        }
        left = rest_left;
        right = rest_right;
        slot += n;
        if slot == capacity {
            slot = 0;
        }
    }
}

#[cfg(test)]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_groups_pair<const N: usize>(
    keys: &[f32],
    stride: usize,
    queries: [&[f32]; 2],
) -> [[__m256; N]; 2] {
    let columns: [&[f32]; N] = std::array::from_fn(|i| {
        let offset = i * 8 * stride;
        &keys[offset..offset + queries[0].len() * 8]
    });
    let mut a = [_mm256_setzero_ps(); N];
    let mut b = [_mm256_setzero_ps(); N];
    for (column, (&left, &right)) in queries[0].iter().zip(queries[1]).enumerate() {
        let left = _mm256_set1_ps(left);
        let right = _mm256_set1_ps(right);
        for ((sum_a, sum_b), panel) in a.iter_mut().zip(&mut b).zip(columns) {
            let key = unsafe { _mm256_loadu_ps(panel.as_ptr().add(column * 8)) };
            *sum_a = _mm256_add_ps(*sum_a, _mm256_mul_ps(left, key));
            *sum_b = _mm256_add_ps(*sum_b, _mm256_mul_ps(right, key));
        }
    }
    [a, b]
}

/// Keep 32 value channels in registers across a bounded run of consecutive
/// probabilities. Cache and staged rows retain their absolute sequence order.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn values(
    history: History<'_>,
    first: usize,
    stride: usize,
    head: usize,
    probabilities: &[f32],
    past: usize,
    out: &mut [f32],
) {
    let cache = history.cache;
    let capacity = cache.capacity(stride);
    let slot = first % capacity;
    let (past, staged) = probabilities.split_at(past);
    let (before_wrap, after_wrap) = past.split_at(past.len().min(capacity - slot));
    if !before_wrap.is_empty() {
        unsafe {
            mix(
                &cache.values[slot * stride + head..],
                stride,
                before_wrap,
                out,
            )
        };
    }
    if !after_wrap.is_empty() {
        unsafe { mix(&cache.values[head..], stride, after_wrap, out) };
    }
    if !staged.is_empty() {
        let tail = history.tail.expect("staged value rows");
        let offset = first.saturating_sub(tail.start) * stride + head;
        unsafe { mix(&tail.values[offset..], stride, staged, out) };
    }
}

#[cfg(test)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn values_pair(
    history: History<'_>,
    first: usize,
    stride: usize,
    head: usize,
    probabilities: [&[f32]; 2],
    past: usize,
    out: [&mut [f32]; 2],
) {
    let cache = history.cache;
    let capacity = cache.capacity(stride);
    let slot = first % capacity;
    let [left, right] = probabilities;
    let [mut out_left, mut out_right] = out;
    let (past_left, staged_left) = left.split_at(past);
    let (past_right, staged_right) = right.split_at(past);
    let before = past.min(capacity - slot);
    if before != 0 {
        unsafe {
            mix_pair(
                &cache.values[slot * stride + head..],
                stride,
                [&past_left[..before], &past_right[..before]],
                [&mut out_left, &mut out_right],
            )
        };
    }
    if before < past {
        unsafe {
            mix_pair(
                &cache.values[head..],
                stride,
                [&past_left[before..], &past_right[before..]],
                [&mut out_left, &mut out_right],
            )
        };
    }
    if !staged_left.is_empty() {
        let tail = history.tail.expect("staged value rows");
        let offset = first.saturating_sub(tail.start) * stride + head;
        unsafe {
            mix_pair(
                &tail.values[offset..],
                stride,
                [staged_left, staged_right],
                [&mut out_left, &mut out_right],
            )
        };
    }
}

#[cfg(test)]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mix_pair(rows: &[f32], stride: usize, probabilities: [&[f32]; 2], out: [&mut [f32]; 2]) {
    let [left, right] = probabilities;
    let [out_left, out_right] = out;
    debug_assert_eq!(left.len(), right.len());
    debug_assert_eq!(out_left.len(), out_right.len());
    assert!((left.len() - 1) * stride + out_left.len() <= rows.len());
    for (tile, (weights_a, weights_b)) in left.chunks(32).zip(right.chunks(32)).enumerate() {
        let first = tile * 32 * stride;
        for (block, (dst_a, dst_b)) in out_left
            .chunks_exact_mut(32)
            .zip(out_right.chunks_exact_mut(32))
            .enumerate()
        {
            unsafe {
                let mut sums_a =
                    std::array::from_fn::<_, 4, _>(|i| _mm256_loadu_ps(dst_a.as_ptr().add(i * 8)));
                let mut sums_b =
                    std::array::from_fn::<_, 4, _>(|i| _mm256_loadu_ps(dst_b.as_ptr().add(i * 8)));
                for (i, (&weight_a, &weight_b)) in weights_a.iter().zip(weights_b).enumerate() {
                    let value = rows.as_ptr().add(first + i * stride + block * 32);
                    let weight_a = _mm256_set1_ps(weight_a);
                    let weight_b = _mm256_set1_ps(weight_b);
                    for j in 0..4 {
                        let value = _mm256_loadu_ps(value.add(j * 8));
                        sums_a[j] = _mm256_add_ps(sums_a[j], _mm256_mul_ps(weight_a, value));
                        sums_b[j] = _mm256_add_ps(sums_b[j], _mm256_mul_ps(weight_b, value));
                    }
                }
                for j in 0..4 {
                    _mm256_storeu_ps(dst_a.as_mut_ptr().add(j * 8), sums_a[j]);
                    _mm256_storeu_ps(dst_b.as_mut_ptr().add(j * 8), sums_b[j]);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mix(rows: &[f32], stride: usize, probabilities: &[f32], out: &mut [f32]) {
    debug_assert!(out.len().is_multiple_of(32));
    assert!((probabilities.len() - 1) * stride + out.len() <= rows.len());
    for (tile, weights) in probabilities.chunks(32).enumerate() {
        let first = tile * 32 * stride;
        for (block, dst) in out.chunks_exact_mut(32).enumerate() {
            // SAFETY: dst has 32 elements and the last accessed source row
            // includes every channel. Registers hold successive F32 sums.
            unsafe {
                let mut sums =
                    std::array::from_fn::<_, 4, _>(|i| _mm256_loadu_ps(dst.as_ptr().add(i * 8)));
                for (i, &weight) in weights.iter().enumerate() {
                    let value = rows.as_ptr().add(first + i * stride + block * 32);
                    let weight = _mm256_set1_ps(weight);
                    for (j, sum) in sums.iter_mut().enumerate() {
                        *sum = _mm256_add_ps(
                            *sum,
                            _mm256_mul_ps(weight, _mm256_loadu_ps(value.add(j * 8))),
                        );
                    }
                }
                for (i, sum) in sums.into_iter().enumerate() {
                    _mm256_storeu_ps(dst.as_mut_ptr().add(i * 8), sum);
                }
            }
        }
    }
}
