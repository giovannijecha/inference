// Generic multi-stream residual (hyper-connection) and per-layer embedding
// gating kernels. Zero model-specific assumptions.
#pragma once
#include "common/common.cuh"

// One CTA per (token, group): independent RMSNorm over each `group_width` lane.
// Grid: [count * groups, 1, 1], Block: 256.
KERNEL void grouped_rms_norm(const float *input, const float *weight, float *output,
                             u32 groups, u32 group_width, float eps) {
    SHARED float reduction[32];
    const u32 block_id = block_x();
    const u32 token = block_id / groups;
    const u32 group = block_id % groups;
    const u32 row_width = groups * group_width;
    const u32 base = token * row_width + group * group_width;
    const u32 w_base = group * group_width;
    const float *src = input + base;
    float *dst = output + base;
    const float *w = weight + w_base;

    float sum = 0.0f;
    for (u32 i = thread_x(); i < group_width; i += block_size()) {
        const float v = src[i];
        sum += v * v;
    }
    const float inv = 1.0f / root(reduce_sum(sum, reduction) / static_cast<float>(group_width) + eps);
    for (u32 i = thread_x(); i < group_width; i += block_size()) {
        dst[i] = src[i] * inv * w[i];
    }
}

// Replicate [count, width] into [count, streams * width].
// Grid: [ceil(count * streams * width / 256), 1, 1], Block: 256.
KERNEL void repeat_streams(const float *input, float *output,
                           u32 count, u32 streams, u32 width) {
    const u32 idx = block_x() * block_size() + thread_x();
    const u32 row_width = streams * width;
    if (idx >= count * row_width) return;
    const u32 token = idx / row_width;
    const u32 d = idx % width;
    output[idx] = input[token * width + d];
}

// Split packed projection [count, low_rank + inject_cols]:
//   low_out[t, i] = silu(proj[t, i] / hc_count)
//   if inject_out != nullptr: inject_out[t, h] = 2 * sigmoid(proj[t, low_rank + h] / hc_count)
// Grid: [ceil(count * stride / 256), 1, 1], Block: 256.
KERNEL void hc_silu_and_inject(const float *proj, float *low_out, float *inject_out,
                               u32 count, u32 hc_count, u32 low_rank, u32 has_inject) {
    const u32 stride = low_rank + (has_inject ? hc_count : 0u);
    const u32 idx = block_x() * block_size() + thread_x();
    if (idx >= count * stride) return;
    const u32 t = idx / stride;
    const u32 col = idx % stride;
    const float v = proj[idx] / static_cast<float>(hc_count);
    if (col < low_rank) {
        low_out[t * low_rank + col] = v / (1.0f + exponential(-v));
    } else if (has_inject) {
        inject_out[t * hc_count + (col - low_rank)] = 2.0f / (1.0f + exponential(-v));
    }
}

// mixed[t, d] = mean_{h=0..hc_count} (sigmoid(up[t, h*W+d]) * normed[t, h*W+d]).
// Grid: [ceil(count * width / 256), 1, 1], Block: 256.
KERNEL void hc_sigmoid_mean(const float *up, const float *normed, float *mixed,
                            u32 count, u32 hc_count, u32 width) {
    const u32 idx = block_x() * block_size() + thread_x();
    if (idx >= count * width) return;
    const u32 t = idx / width;
    const u32 d = idx % width;
    const u32 row_base = t * hc_count * width + d;
    float sum = 0.0f;
    for (u32 h = 0; h < hc_count; ++h) {
        const u32 pos = row_base + h * width;
        const float sig = 1.0f / (1.0f + exponential(-up[pos]));
        sum += sig * normed[pos];
    }
    mixed[idx] = sum / static_cast<float>(hc_count);
}

// hyper[t, h*W + d] += branch[t, d] * inject[t, h].
// Grid: [ceil(count * hc_count * width / 256), 1, 1], Block: 256.
KERNEL void hc_inject_add(float *hyper, const float *branch, const float *inject,
                          u32 count, u32 hc_count, u32 width) {
    const u32 row_width = hc_count * width;
    const u32 idx = block_x() * block_size() + thread_x();
    if (idx >= count * row_width) return;
    const u32 t = idx / row_width;
    const u32 rem = idx % row_width;
    const u32 h = rem / width;
    const u32 d = rem % width;
    hyper[idx] += branch[t * width + d] * inject[t * hc_count + h];
}

// Per-layer embedding stream gating: one CTA per (token, stream).
// Grid: [count * hc_count, 1, 1], Block: 256.
KERNEL void ple_gate_value(const float *key_normed, const float *query_normed,
                           const float *value, float *gated_out,
                           u32 hc_count, u32 width) {
    SHARED float reduction[32];
    const u32 block_id = block_x();
    const u32 t = block_id / hc_count;
    const u32 h = block_id % hc_count;
    const u32 base = (t * hc_count + h) * width;
    const float *k = key_normed + base;
    const float *q = query_normed + base;
    const float *v = value + t * width;
    float *dst = gated_out + base;

    float dot = 0.0f;
    for (u32 i = thread_x(); i < width; i += block_size()) {
        dot += k[i] * q[i];
    }
    const float raw = reduce_sum(dot, reduction) / root(static_cast<float>(width));
    const float mag = raw >= 0.0f ? raw : -raw;
    const float sign = raw > 0.0f ? 1.0f : (raw < 0.0f ? -1.0f : 0.0f);
    const float clipped = mag > 1e-6f ? mag : 1e-6f;
    const float g = 1.0f / (1.0f + exponential(-(root(clipped) * sign)));
    for (u32 i = thread_x(); i < width; i += block_size()) {
        dst[i] = g * v[i];
    }
}

// dst[t, d] += sigmoid(scalar_gate[t]) * src[t, d].
// Grid: [ceil(count * width / 256), 1, 1], Block: 256.
KERNEL void scale_add_sigmoid_gate(float *dst, const float *src, const float *scalar_gate,
                                   u32 count, u32 width) {
    const u32 idx = block_x() * block_size() + thread_x();
    if (idx >= count * width) return;
    const u32 t = idx / width;
    const float g = 1.0f / (1.0f + exponential(-scalar_gate[t]));
    dst[idx] += g * src[idx];
}

// Pack [count, width] + [count, hc_count * width] -> [count * hc_count, 2 * width]
// with [e_norm[t], h_norm[t, s]] per stream.
// Grid: [ceil(count * hc_count * 2 * width / 256), 1, 1], Block: 256.
KERNEL void pack_eh_streams(const float *e_norm, const float *h_norm, float *out,
                            u32 count, u32 hc_count, u32 width) {
    const u32 pair = 2u * width;
    const u32 total = count * hc_count * pair;
    const u32 idx = block_x() * block_size() + thread_x();
    if (idx >= total) return;
    const u32 row = idx / pair;
    const u32 col = idx % pair;
    const u32 t = row / hc_count;
    if (col < width) {
        out[idx] = e_norm[static_cast<u64>(t) * width + col];
    } else {
        out[idx] = h_norm[static_cast<u64>(row) * width + (col - width)];
    }
}
