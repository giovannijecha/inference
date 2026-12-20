// Generic depth-attention residual (Block AttnRes), low-rank gated state mixing,
// causal short convolutions (static & dynamic per-head), per-head L2-clip / RMSNorm /
// log-scaling, sigmoid output gating, and logit softcapping.
#pragma once
#include "common/common.cuh"

DEVICE float tanh_f32(float x) {
    const float ax = x < 0.0f ? -x : x;
    if (ax < 0.25f) {
        const float x2 = x * x;
        return x * (1.0f + x2 * (-0.33333334f + x2 * (0.13333334f - 0.053968254f * x2)));
    }
    if (ax >= 10.0f) {
        return x < 0.0f ? -1.0f : 1.0f;
    }
    const float e = exponential(-2.0f * ax);
    const float y = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -y : y;
}

DEVICE float log_f32(float x) {
    float l2;
    asm("lg2.approx.f32 %0, %1;" : "=f"(l2) : "f"(x));
    return l2 * 0.6931471805599453f;
}

// Block AttnRes depth-attention across `n_bank` stored block tensors plus an
// optional `partial` block (`has_partial != 0`), supporting `num_queries` (1..=4).
// Bank layout: `bank[(s * bank_tok_stride + t) * width + c]` for `s in 0..n_bank`.
// Partial layout: `partial[t * width + c]`.
// Output layout: `out[(q * count + t) * width + c]`.
// Grid: [count, 1, 1], Block: [256, 1, 1].
KERNEL void attn_res_mix(const float *bank, const float *partial, const float *queries,
                         float *out, u32 width, u32 count, u32 bank_tok_stride,
                         u32 n_bank, u32 has_partial, u32 num_queries, float eps) {
    SHARED float s_inv_rms[16];
    SHARED float s_weights[4][16];
    SHARED float s_red[32];

    const u32 t = block_x();
    const u32 tid = thread_x();
    if (t >= count) return;

    const u32 total = n_bank + (has_partial != 0u ? 1u : 0u);
    if (total == 0u || total > 16u || num_queries == 0u || num_queries > 4u) return;

    const float inv_width = 1.0f / static_cast<float>(width);
    const float inv_sqrt_w = 1.0f / root(static_cast<float>(width));

    // Pass 1: compute per-source inverse RMS and dot(query[q], source[s]) * inv_rms / sqrt(width).
    for (u32 s = 0u; s < total; ++s) {
        const float *src = (s < n_bank)
            ? (bank + (static_cast<unsigned long long>(s) * bank_tok_stride + t) * width)
            : (partial + static_cast<unsigned long long>(t) * width);
        float sq = 0.0f;
        for (u32 c = tid; c < width; c += block_size()) {
            const float v = src[c];
            sq += v * v;
        }
        const float sum_sq = reduce_sum(sq, s_red);
        const float inv_rms = 1.0f / root(sum_sq * inv_width + eps);
        if (tid == 0u) s_inv_rms[s] = inv_rms;

        if (total > 1u) {
            for (u32 q = 0u; q < num_queries; ++q) {
                const float *qv = queries + static_cast<unsigned long long>(q) * width;
                float d = 0.0f;
                for (u32 c = tid; c < width; c += block_size()) {
                    d += qv[c] * src[c];
                }
                const float dot_val = reduce_sum(d, s_red);
                if (tid == 0u) s_weights[q][s] = dot_val * inv_rms * inv_sqrt_w;
            }
        }
    }
    barrier();

    // Softmax per query over `s in 0..total`.
    if (tid == 0u) {
        for (u32 q = 0u; q < num_queries; ++q) {
            if (total == 1u) {
                s_weights[q][0] = 1.0f;
            } else {
                float mx = s_weights[q][0];
                for (u32 s = 1u; s < total; ++s) {
                    if (s_weights[q][s] > mx) mx = s_weights[q][s];
                }
                float denom = 0.0f;
                for (u32 s = 0u; s < total; ++s) {
                    const float e = exponential(s_weights[q][s] - mx);
                    s_weights[q][s] = e;
                    denom += e;
                }
                const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                for (u32 s = 0u; s < total; ++s) {
                    s_weights[q][s] *= inv_d;
                }
            }
        }
    }
    barrier();

    // Pass 2: weighted sum of RMS-normalized sources into `out[(q * count + t) * width + c]`.
    for (u32 c = tid; c < width; c += block_size()) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (u32 s = 0u; s < total; ++s) {
            const float *src = (s < n_bank)
                ? (bank + (static_cast<unsigned long long>(s) * bank_tok_stride + t) * width)
                : (partial + static_cast<unsigned long long>(t) * width);
            const float norm_v = src[c] * s_inv_rms[s];
            a0 += s_weights[0][s] * norm_v;
            if (num_queries > 1u) a1 += s_weights[1][s] * norm_v;
            if (num_queries > 2u) a2 += s_weights[2][s] * norm_v;
            if (num_queries > 3u) a3 += s_weights[3][s] * norm_v;
        }
        out[static_cast<unsigned long long>(t) * width + c] = a0;
        if (num_queries > 1u) out[(static_cast<unsigned long long>(count) + t) * width + c] = a1;
        if (num_queries > 2u) out[(static_cast<unsigned long long>(2u * count) + t) * width + c] = a2;
        if (num_queries > 3u) out[(static_cast<unsigned long long>(3u * count) + t) * width + c] = a3;
    }
}

// Pack `[RMSNorm(h); RMSNorm(m)]` into `out[t * 2 * width]` for low-rank gated mixing.
// Grid: [count, 1, 1], Block: [256, 1, 1].
KERNEL void pack_unorm_pair(const float *h, const float *m, float *out,
                            u32 width, u32 count, float eps) {
    SHARED float s_red[32];
    const u32 t = block_x();
    const u32 tid = thread_x();
    if (t >= count) return;
    const float *ht = h + static_cast<unsigned long long>(t) * width;
    const float *mt = m + static_cast<unsigned long long>(t) * width;
    float *dst = out + static_cast<unsigned long long>(t) * (2u * width);
    const float inv_w = 1.0f / static_cast<float>(width);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (u32 c = tid; c < width; c += block_size()) {
        sq_h += ht[c] * ht[c];
        sq_m += mt[c] * mt[c];
    }
    const float inv_h = 1.0f / root(reduce_sum(sq_h, s_red) * inv_w + eps);
    const float inv_m = 1.0f / root(reduce_sum(sq_m, s_red) * inv_w + eps);
    for (u32 c = tid; c < width; c += block_size()) {
        dst[c] = ht[c] * inv_h;
        dst[width + c] = mt[c] * inv_m;
    }
}

// Apply `(1 - tanh(forget[i])) * h[i] + tanh(gain[i]) * m[i]` in-place into `h`.
// Grid: [ceil(len / 256), 1, 1], Block: [256, 1, 1].
KERNEL void loop_ctrl_apply(float *h, const float *m, const float *forget,
                            const float *gain, u32 len) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= len) return;
    h[i] = (1.0f - tanh_f32(forget[i])) * h[i] + tanh_f32(gain[i]) * m[i];
}

// Causal depthwise short convolution with residual & variance divisor:
//   - Static (`dyn_w == nullptr`): `out = (x + sum_{k=0..lc-1} w[c*lc + k] * x[t-(lc-1-k)]) / sqrt(1 + lc)`
//   - Dynamic (`dyn_w != nullptr`): adds per-head dynamic tap `dyn_w[t, h*lc + lag]` (`lag = lc-1-k`)
//     and divides by `sqrt(1 + 2*lc)`.
// Mode 1 (`batch_seqs == 0`): single sequence of `count` contiguous tokens (`state` is `[(lc-1) * channels]`,
//   read before commit; call `sconv_commit_seq` after to update `state`).
// Mode 2 (`batch_seqs != 0`): `count` independent 1-token sequences indexed by `seq_ids[t]` (`state` is
//   `[max_seqs, (lc-1) * channels]`, updated in-place race-free per thread!).
// Grid: [ceil(channels / 256), count, 1], Block: [256, 1, 1].
KERNEL void sconv_causal_f32(const float *input, float *state, const float *static_w,
                             const float *dyn_w, const u32 *seq_ids, float *out,
                             u32 channels, u32 count, u32 l_cache, u32 head_dim,
                             u32 batch_seqs) {
    const u32 c = block_x() * block_size() + thread_x();
    const u32 t = block_y();
    if (c >= channels || t >= count) return;

    const u32 hist = l_cache - 1u;
    const float inv_div = dyn_w != nullptr
        ? (1.0f / root(1.0f + 2.0f * static_cast<float>(l_cache)))
        : (1.0f / root(1.0f + static_cast<float>(l_cache)));
    const u32 h = head_dim > 0u ? (c / head_dim) : 0u;
    const float *sw = static_w + static_cast<unsigned long long>(c) * l_cache;
    const float *dw = dyn_w != nullptr
        ? (dyn_w + static_cast<unsigned long long>(t) * ((channels / head_dim) * l_cache)
                 + static_cast<unsigned long long>(h) * l_cache)
        : nullptr;

    if (batch_seqs != 0u) {
        float *st = (batch_seqs == 2u)
            ? reinterpret_cast<float *>(reinterpret_cast<const unsigned long long *>(state)[t])
            : (state + static_cast<unsigned long long>(seq_ids[t]) * hist * channels);
        const float x_cur = input[static_cast<unsigned long long>(t) * channels + c];
        float h0 = hist >= 1u ? st[0u * channels + c] : 0.0f;
        float h1 = hist >= 2u ? st[1u * channels + c] : 0.0f;
        float h2 = hist >= 3u ? st[2u * channels + c] : 0.0f;
        float acc = x_cur;
        // lag 3 -> h0 (k=0), lag 2 -> h1 (k=1), lag 1 -> h2 (k=2), lag 0 -> x_cur (k=3)
        if (l_cache == 4u) {
            const float w0 = sw[0] + (dw != nullptr ? dw[3] : 0.0f);
            const float w1 = sw[1] + (dw != nullptr ? dw[2] : 0.0f);
            const float w2 = sw[2] + (dw != nullptr ? dw[1] : 0.0f);
            const float w3 = sw[3] + (dw != nullptr ? dw[0] : 0.0f);
            acc += w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_cur;
            st[0u * channels + c] = h1;
            st[1u * channels + c] = h2;
            st[2u * channels + c] = x_cur;
        } else {
            for (u32 k = 0u; k < hist; ++k) {
                const u32 lag = hist - k;
                const float wk = sw[k] + (dw != nullptr ? dw[lag] : 0.0f);
                acc += wk * st[static_cast<unsigned long long>(k) * channels + c];
            }
            const float w_cur = sw[hist] + (dw != nullptr ? dw[0] : 0.0f);
            acc += w_cur * x_cur;
            for (u32 k = 0u; k + 1u < hist; ++k) {
                st[static_cast<unsigned long long>(k) * channels + c] =
                    st[static_cast<unsigned long long>(k + 1u) * channels + c];
            }
            if (hist > 0u) {
                st[static_cast<unsigned long long>(hist - 1u) * channels + c] = x_cur;
            }
        }
        out[static_cast<unsigned long long>(t) * channels + c] = acc * inv_div;
        return;
    }

    const float x_cur = input[static_cast<unsigned long long>(t) * channels + c];
    float acc = x_cur;
    for (u32 k = 0u; k < l_cache; ++k) {
        const u32 lag = hist - k;
        float xv;
        if (t >= lag) {
            xv = input[static_cast<unsigned long long>(t - lag) * channels + c];
        } else {
            const u32 slot = hist - (lag - t);
            xv = state[static_cast<unsigned long long>(slot) * channels + c];
        }
        const float wk = sw[k] + (dw != nullptr ? dw[lag] : 0.0f);
        acc += wk * xv;
    }
    out[static_cast<unsigned long long>(t) * channels + c] = acc * inv_div;
}

// Commit the trailing `l_cache - 1` rows of `input[0..count]` into `state[(l_cache-1) * channels]`.
// Grid: [ceil(channels / 256), 1, 1], Block: [256, 1, 1].
KERNEL void sconv_commit_seq(const float *input, float *state,
                             u32 channels, u32 count, u32 l_cache) {
    const u32 c = block_x() * block_size() + thread_x();
    if (c >= channels || l_cache <= 1u || count == 0u) return;
    const u32 hist = l_cache - 1u;
    if (hist == 3u) {
        const float n0 = count >= 3u
            ? input[static_cast<unsigned long long>(count - 3u) * channels + c]
            : state[static_cast<unsigned long long>(count) * channels + c];
        const float n1 = count >= 2u
            ? input[static_cast<unsigned long long>(count - 2u) * channels + c]
            : state[static_cast<unsigned long long>(count + 1u) * channels + c];
        const float n2 = input[static_cast<unsigned long long>(count - 1u) * channels + c];
        state[0u * channels + c] = n0;
        state[1u * channels + c] = n1;
        state[2u * channels + c] = n2;
        return;
    }
    float next_st[8];
    for (u32 s = 0u; s < hist; ++s) {
        // New slot s represents token (count - hist + s)
        if (count + s >= hist) {
            const u32 src_t = count + s - hist;
            next_st[s] = input[static_cast<unsigned long long>(src_t) * channels + c];
        } else {
            const u32 old_s = s + count;
            next_st[s] = state[static_cast<unsigned long long>(old_s) * channels + c];
        }
    }
    for (u32 s = 0u; s < hist; ++s) {
        state[static_cast<unsigned long long>(s) * channels + c] = next_st[s];
    }
}

// Per-head optional elementwise scale -> L2-norm clip -> optional log-scale tau(pos).
// `vec`: [count, num_heads * head_dim] (modified in-place).
// `scale_w`: optional [num_heads * head_dim] (nullptr -> 1.0).
// `positions`: optional [count] (used when `tau_alpha != 0.0f`).
// Grid: [num_heads, count, 1], Block: [128, 1, 1] (supports head_dim <= 128).
KERNEL void head_l2_clip_scale_tau(float *vec, const float *scale_w, const u32 *positions,
                                   u32 num_heads, u32 head_dim, u32 count,
                                   float clip, float eps, u32 tau_floor, float tau_alpha) {
    SHARED float s_red[32];
    const u32 h = block_x();
    const u32 t = block_y();
    const u32 tid = thread_x();
    if (h >= num_heads || t >= count) return;

    float *row = vec + static_cast<unsigned long long>(t * num_heads + h) * head_dim;
    const float *sw = scale_w != nullptr ? (scale_w + static_cast<unsigned long long>(h) * head_dim) : nullptr;
    float v = 0.0f;
    if (tid < head_dim) {
        v = row[tid] * (sw != nullptr ? sw[tid] : 1.0f);
    }
    const float sum_sq = reduce_sum(v * v, s_red);
    const float norm = root(sum_sq);
    float fac = clip / (norm + eps);
    if (fac > 1.0f) fac = 1.0f;
    if (tau_alpha != 0.0f && tau_floor > 0u) {
        const float ratio = static_cast<float>(positions[t] + 1u) / static_cast<float>(tau_floor);
        if (ratio > 1.0f) {
            fac *= 1.0f + tau_alpha * log_f32(ratio);
        }
    }
    if (tid < head_dim) {
        row[tid] = v * fac;
    }
}

// Per-head parameter-free RMSNorm in-place: `v / sqrt(mean(v^2) + eps)`.
// Grid: [num_heads, count, 1], Block: [128, 1, 1] (supports head_dim <= 128).
KERNEL void head_rms_norm_inplace(float *vec, u32 num_heads, u32 head_dim, u32 count, float eps) {
    SHARED float s_red[32];
    const u32 h = block_x();
    const u32 t = block_y();
    const u32 tid = thread_x();
    if (h >= num_heads || t >= count) return;
    float *row = vec + static_cast<unsigned long long>(t * num_heads + h) * head_dim;
    const float v = tid < head_dim ? row[tid] : 0.0f;
    const float sum_sq = reduce_sum(v * v, s_red);
    const float inv = 1.0f / root(sum_sq / static_cast<float>(head_dim) + eps);
    if (tid < head_dim) {
        row[tid] = v * inv;
    }
}

// Elementwise sigmoid gate: `out[i] *= sigmoid(gate[i])`.
// Grid: [ceil(len / 256), 1, 1], Block: [256, 1, 1].
KERNEL void apply_sigmoid_gate(float *out, const float *gate, u32 len) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i < len) out[i] *= sigmoid(gate[i]);
}

// Elementwise logit softcapping: `logits[i] = cap * tanh(logits[i] / cap)`.
// Grid: [ceil(len / 256), 1, 1], Block: [256, 1, 1].
KERNEL void logit_softcap(float *logits, u32 len, float cap) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i < len) logits[i] = cap * tanh_f32(logits[i] / cap);
}
