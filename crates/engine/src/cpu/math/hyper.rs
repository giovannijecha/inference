//! Generic multi-stream residual (hyper-connection) and gated per-layer
//! embedding math primitives on CPU.

#![allow(dead_code)] // Optional device operation.

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Applies RMSNorm independently to each of `groups` contiguous segments of
/// width `group_width` inside every token row (`row_width = groups * group_width`).
pub(crate) fn grouped_rms_norm(
    input: &[f32],
    weight: &[f32],
    output: &mut [f32],
    count: usize,
    groups: usize,
    group_width: usize,
    eps: f32,
) {
    let row_width = groups * group_width;
    debug_assert_eq!(weight.len(), row_width);
    debug_assert!(input.len() >= count * row_width);
    debug_assert!(output.len() >= count * row_width);
    for t in 0..count {
        let row_in = &input[t * row_width..(t + 1) * row_width];
        let row_out = &mut output[t * row_width..(t + 1) * row_width];
        for g in 0..groups {
            let s = g * group_width;
            let x = &row_in[s..s + group_width];
            let w = &weight[s..s + group_width];
            let y = &mut row_out[s..s + group_width];
            let mean_sq = x.iter().fold(0.0_f32, |acc, &v| acc + v * v) / group_width as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for ((dst, &src), &wt) in y.iter_mut().zip(x).zip(w) {
                *dst = src * inv * wt;
            }
        }
    }
}

/// Replicates `[count, width]` across `streams` contiguous lanes into `[count, streams * width]`.
pub(crate) fn repeat_streams(
    input: &[f32],
    output: &mut [f32],
    count: usize,
    streams: usize,
    width: usize,
) {
    let row_width = streams * width;
    for t in 0..count {
        let src = &input[t * width..(t + 1) * width];
        let dst = &mut output[t * row_width..(t + 1) * row_width];
        for s in 0..streams {
            dst[s * width..(s + 1) * width].copy_from_slice(src);
        }
    }
}

/// Splits a packed `[count, low_rank + inject_count]` projection:
/// - `low_out[t, i] = silu(proj[t, i] / hc_count)` for `i < low_rank`
/// - if `inject_out` is `Some`: `inject_out[t, h] = 2 * sigmoid(proj[t, low_rank + h] / hc_count)`.
pub(crate) fn hc_silu_and_inject(
    proj: &[f32],
    low_out: &mut [f32],
    mut inject_out: Option<&mut [f32]>,
    count: usize,
    hc_count: usize,
    low_rank: usize,
) {
    let inject_cols = if inject_out.is_some() { hc_count } else { 0 };
    let stride = low_rank + inject_cols;
    let inv_hc = 1.0 / hc_count as f32;
    for t in 0..count {
        let p = &proj[t * stride..(t + 1) * stride];
        let l = &mut low_out[t * low_rank..(t + 1) * low_rank];
        for (dst, &v) in l.iter_mut().zip(&p[..low_rank]) {
            *dst = silu(v * inv_hc);
        }
        if let Some(ref mut inj) = inject_out {
            let dst = &mut inj[t * hc_count..(t + 1) * hc_count];
            for (d, &v) in dst.iter_mut().zip(&p[low_rank..low_rank + hc_count]) {
                *d = 2.0 * sigmoid(v * inv_hc);
            }
        }
    }
}

/// Computes `mixed[t, d] = mean_{h=0..hc_count} (sigmoid(up[t, h*W+d]) * normed[t, h*W+d])`.
pub(crate) fn hc_sigmoid_mean(
    up: &[f32],
    normed: &[f32],
    mixed: &mut [f32],
    count: usize,
    hc_count: usize,
    width: usize,
) {
    let row_width = hc_count * width;
    let inv_hc = 1.0 / hc_count as f32;
    for t in 0..count {
        let u = &up[t * row_width..(t + 1) * row_width];
        let n = &normed[t * row_width..(t + 1) * row_width];
        let m = &mut mixed[t * width..(t + 1) * width];
        for (d, dst) in m.iter_mut().enumerate().take(width) {
            let mut sum = 0.0_f32;
            for h in 0..hc_count {
                let idx = h * width + d;
                sum += sigmoid(u[idx]) * n[idx];
            }
            *dst = sum * inv_hc;
        }
    }
}

/// Injects `[count, width]` branch output back into all `hc_count` residual streams:
/// `hyper[t, h*W + d] += branch[t, d] * inject[t, h]`.
pub(crate) fn hc_inject_add(
    hyper: &mut [f32],
    branch: &[f32],
    inject: &[f32],
    count: usize,
    hc_count: usize,
    width: usize,
) {
    let row_width = hc_count * width;
    for t in 0..count {
        let b = &branch[t * width..(t + 1) * width];
        let inj = &inject[t * hc_count..(t + 1) * hc_count];
        let dst = &mut hyper[t * row_width..(t + 1) * row_width];
        for h in 0..hc_count {
            let w = inj[h];
            let lane = &mut dst[h * width..(h + 1) * width];
            for (x, &bv) in lane.iter_mut().zip(b) {
                *x += bv * w;
            }
        }
    }
}

/// Per-layer embedding stream gating:
/// For each token `t` and stream `h`:
///   `raw = dot(key_normed[t, h], query_normed[t, h]) / sqrt(width)`
///   `gate = sigmoid(sqrt(max(|raw|, 1e-6)) * sign(raw))`
///   `gated_out[t, h*W + d] = gate * value[t, d]`
pub(crate) fn ple_gate_value(
    key_normed: &[f32],
    query_normed: &[f32],
    value: &[f32],
    gated_out: &mut [f32],
    count: usize,
    hc_count: usize,
    width: usize,
) {
    let row_width = hc_count * width;
    let inv_sqrt_w = 1.0 / (width as f32).sqrt();
    for t in 0..count {
        let k_row = &key_normed[t * row_width..(t + 1) * row_width];
        let q_row = &query_normed[t * row_width..(t + 1) * row_width];
        let v_row = &value[t * width..(t + 1) * width];
        let out_row = &mut gated_out[t * row_width..(t + 1) * row_width];
        for h in 0..hc_count {
            let s = h * width;
            let dot = k_row[s..s + width]
                .iter()
                .zip(&q_row[s..s + width])
                .fold(0.0_f32, |acc, (&a, &b)| acc + a * b);
            let raw = dot * inv_sqrt_w;
            let sign = if raw > 0.0 {
                1.0_f32
            } else if raw < 0.0 {
                -1.0_f32
            } else {
                0.0_f32
            };
            let g = sigmoid(raw.abs().max(1e-6).sqrt() * sign);
            let dst = &mut out_row[s..s + width];
            for (d, &vv) in dst.iter_mut().zip(v_row) {
                *d = g * vv;
            }
        }
    }
}

/// Adds `sigmoid(scalar_gate[t]) * src[t, d]` into `dst[t, d]`.
pub(crate) fn scale_add_sigmoid_gate(
    dst: &mut [f32],
    src: &[f32],
    scalar_gate: &[f32],
    count: usize,
    width: usize,
) {
    for t in 0..count {
        let g = sigmoid(scalar_gate[t]);
        let d_row = &mut dst[t * width..(t + 1) * width];
        let s_row = &src[t * width..(t + 1) * width];
        for (d, &s) in d_row.iter_mut().zip(s_row) {
            *d += g * s;
        }
    }
}

/// Packs normalized token embedding `[count, width]` with each normalized
/// hyper-connection stream `[count, hc_count * width]` into
/// `[count * hc_count, 2 * width]` (`[e_norm[t], h_norm[t, s]]`).
pub(crate) fn pack_eh_streams(
    e_norm: &[f32],
    h_norm: &[f32],
    out: &mut [f32],
    count: usize,
    hc_count: usize,
    width: usize,
) {
    let pair = 2 * width;
    for t in 0..count {
        let e = &e_norm[t * width..(t + 1) * width];
        for s in 0..hc_count {
            let h = &h_norm[(t * hc_count + s) * width..(t * hc_count + s + 1) * width];
            let dst = &mut out[(t * hc_count + s) * pair..(t * hc_count + s + 1) * pair];
            dst[..width].copy_from_slice(e);
            dst[width..].copy_from_slice(h);
        }
    }
}
