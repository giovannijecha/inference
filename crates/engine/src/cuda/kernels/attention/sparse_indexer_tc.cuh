// Balanced F16 compressed sparse-indexer kernels:
// - F16 compressed key storage (`160 MiB` total across 10 layers at 1M tokens)
// - Vectorized F16 decode scorer (`count < 16`)
// - Tiled 64x64 F16 Tensor-Core prefill scorer (`mma.sync.aligned.m16n8k16`)
#pragma once
#include "common/common.cuh"
#include "elementwise/elementwise.cuh"

// Compress newly completed `compress_ratio`-token blocks into F16 `comp_k`:
// mean-pool raw keys in F32 -> RMSNorm(k_norm) -> partial RoPE -> F16 store.
// Grid: [num_new_blocks, 1, 1], Block: [256, 1, 1].
KERNEL void sparse_index_compress_k_f16(const float *k_in, const float *tail_k,
                                        const float *k_norm, const float *freqs,
                                        u16 *comp_k, u32 prev_len, u32 head_dim,
                                        u32 rotary_dim, u32 compress_ratio, float eps) {
    SHARED float vec[256];
    SHARED float reduction[32];
    const u32 tid = thread_x();
    const u32 first_block = prev_len / compress_ratio;
    const u32 g = first_block + block_x();
    const u32 group_start = g * compress_ratio;
    const float inv_cr = 1.0f / static_cast<float>(compress_ratio);

    float sq = 0.0f;
    for (u32 d = tid; d < head_dim; d += block_size()) {
        float acc = 0.0f;
        for (u32 s = 0; s < compress_ratio; ++s) {
            const u32 p = group_start + s;
            if (p < prev_len) {
                acc += tail_k[static_cast<unsigned long long>(p % compress_ratio) * head_dim + d];
            } else {
                acc += k_in[static_cast<unsigned long long>(p - prev_len) * head_dim + d];
            }
        }
        const float v = acc * inv_cr;
        vec[d] = v;
        sq += v * v;
    }
    const float rms = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(head_dim) + eps);
    for (u32 d = tid; d < head_dim; d += block_size()) {
        vec[d] = vec[d] * rms * k_norm[d];
    }
    barrier();

    u16 *dst = comp_k + static_cast<unsigned long long>(g) * head_dim;
    const u32 half = rotary_dim >> 1;
    for (u32 d = tid; d < half; d += block_size()) {
        float sc[2];
        const float angle = static_cast<float>(static_cast<double>(group_start)
                                               * static_cast<double>(freqs[d]));
        rotation_pair(angle, sc);
        const float a = vec[d];
        const float b = vec[d + half];
        dst[d] = f32_to_f16(a * sc[1] - b * sc[0]);
        dst[d + half] = f32_to_f16(b * sc[1] + a * sc[0]);
    }
    for (u32 d = rotary_dim + tid; d < head_dim; d += block_size()) {
        dst[d] = f32_to_f16(vec[d]);
    }
}

// Compute block relevance scores against F16 `comp_k` for decode / small batches (`count < 16`).
// Loads each compressed key block `comp_k[g]` once into registers across all `count` queries
// and `num_q_heads` heads (4x less `comp_k` reads for count=1, 12x less for count=3).
// Grid: [ceil(max_blocks / 8), 1, 1], Block: [256, 1, 1] (1 warp per block).
KERNEL void sparse_index_score_q_f16(const float *q_prepped, const u16 *comp_k, float *scores,
                                     u32 start_pos, u32 count, u32 score_stride,
                                     u32 num_q_heads, u32 head_dim, u32 compress_ratio) {
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 g = block_x() * 8u + warp;
    const u32 max_complete = (start_pos + count) / compress_ratio;
    if (g >= max_complete) return;

    const u16 *k = comp_k + static_cast<unsigned long long>(g) * head_dim;
    const float inv_scale = 1.0f / root(static_cast<float>(head_dim));
    if (head_dim == 128u) {
        const float k0 = half_value(k[lane]);
        const float k1 = half_value(k[lane + 32u]);
        const float k2 = half_value(k[lane + 64u]);
        const float k3 = half_value(k[lane + 96u]);
        for (u32 t = 0u; t < count; ++t) {
            const u32 complete_blocks = (start_pos + t + 1u) / compress_ratio;
            if (g >= complete_blocks) continue;
            const float *qt = q_prepped + static_cast<unsigned long long>(t * num_q_heads) * 128u;
            float total = 0.0f;
            for (u32 h = 0u; h < num_q_heads; ++h) {
                const float *qh = qt + static_cast<unsigned long long>(h) * 128u;
                float dot = qh[lane] * k0 + qh[lane + 32u] * k1
                          + qh[lane + 64u] * k2 + qh[lane + 96u] * k3;
                dot = warp_sum(dot);
                if (dot > 0.0f) total += dot;
            }
            if (lane == 0u) {
                scores[static_cast<unsigned long long>(t) * score_stride + g] = total * inv_scale;
            }
        }
        return;
    }

    for (u32 t = 0u; t < count; ++t) {
        const u32 complete_blocks = (start_pos + t + 1u) / compress_ratio;
        if (g >= complete_blocks) continue;
        const float *qt = q_prepped + static_cast<unsigned long long>(t * num_q_heads) * head_dim;
        float total = 0.0f;
        for (u32 h = 0u; h < num_q_heads; ++h) {
            const float *qh = qt + static_cast<unsigned long long>(h) * head_dim;
            float dot = 0.0f;
            for (u32 d = lane; d < head_dim; d += 32u) {
                dot += qh[d] * half_value(k[d]);
            }
            dot = warp_sum(dot);
            if (dot > 0.0f) total += dot;
        }
        if (lane == 0u) {
            scores[static_cast<unsigned long long>(t) * score_stride + g] = total * inv_scale;
        }
    }
}

// Tiled 64Q x 64B F16 Tensor-Core indexer scorer (`head_dim == 128`).
// Reuses each 64-block F16 `comp_k` tile across all 64 queries and all `num_q_heads`
// query heads (64x fewer global reads than scalar scoring; 128x vs F32 scalar).
// Grid: [ceil(max_complete / 64), ceil(count / 64), 1], Block: [256, 1, 1] (8 warps = 4x2).
KERNEL void sparse_index_score_q_tc(const float *q_prepped, const u16 *comp_k, float *scores,
                                    u32 start_pos, u32 count, u32 max_complete,
                                    u32 score_stride, u32 num_q_heads, u32 compress_ratio) {
    static constexpr u32 S_D = 136;
    SHARED u16 sh_k[64][S_D];
    SHARED u16 sh_q[64][S_D];

    const u32 g_base = block_x() * 64u;
    const u32 t_base = block_y() * 64u;
    if (t_base >= count) return;
    const u32 max_t = (t_base + 63u < count) ? (t_base + 63u) : (count - 1u);
    const u32 max_cb = (start_pos + max_t + 1u) / compress_ratio;
    if (g_base >= max_cb) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 wm = warp >> 1; // 0..3 -> 16 query rows each
    const u32 wn = warp & 1;  // 0..1 -> 32 block cols each

    // 1. Load comp_k[g_base..g_base+64][0..128] (u16) once into sh_k (64*32 = 2048 u32x2 loads).
    for (u32 idx = tid; idx < 64u * 32u; idx += 256u) {
        const u32 r = idx >> 5;
        const u32 c4 = idx & 31u;
        const u32 g = g_base + r;
        if (g < max_complete) {
            const u32 *src = reinterpret_cast<const u32 *>(
                comp_k + static_cast<unsigned long long>(g) * 128u + c4 * 4u);
            u32 *dst = reinterpret_cast<u32 *>(&sh_k[r][c4 * 4u]);
            dst[0] = src[0];
            dst[1] = src[1];
        } else {
            u32 *dst = reinterpret_cast<u32 *>(&sh_k[r][c4 * 4u]);
            dst[0] = 0u;
            dst[1] = 0u;
        }
    }

    float acc_total[4][4] = {};

    // 2. For each query head, load Q[64 x 128] as F16, run Tensor-Core GEMM, apply ReLU in F32.
    for (u32 h = 0; h < num_q_heads; ++h) {
        for (u32 idx = tid; idx < 64u * 32u; idx += 256u) {
            const u32 r = idx >> 5;
            const u32 c4 = idx & 31u;
            const u32 t = t_base + r;
            if (t < count) {
                const F32x4 qv = *reinterpret_cast<const F32x4 *>(
                    q_prepped
                    + static_cast<unsigned long long>(t * num_q_heads + h) * 128u
                    + c4 * 4u);
                sh_q[r][c4 * 4u + 0u] = f32_to_f16(qv[0]);
                sh_q[r][c4 * 4u + 1u] = f32_to_f16(qv[1]);
                sh_q[r][c4 * 4u + 2u] = f32_to_f16(qv[2]);
                sh_q[r][c4 * 4u + 3u] = f32_to_f16(qv[3]);
            } else {
                u32 *dst = reinterpret_cast<u32 *>(&sh_q[r][c4 * 4u]);
                dst[0] = 0u;
                dst[1] = 0u;
            }
        }
        barrier();

        float dot_h[4][4] = {};
        const u32 r0 = wm * 16u + group;
        #pragma unroll
        for (u32 k0 = 0; k0 < 128u; k0 += 16u) {
            const u32 a0 = *reinterpret_cast<const u32 *>(&sh_q[r0][k0 + part * 2u]);
            const u32 a1 = *reinterpret_cast<const u32 *>(&sh_q[r0 + 8u][k0 + part * 2u]);
            const u32 a2 = *reinterpret_cast<const u32 *>(&sh_q[r0][k0 + 8u + part * 2u]);
            const u32 a3 = *reinterpret_cast<const u32 *>(&sh_q[r0 + 8u][k0 + 8u + part * 2u]);
            const u32 a[4] = {a0, a1, a2, a3};
            #pragma unroll
            for (u32 ni = 0; ni < 4u; ++ni) {
                const u32 c0 = wn * 32u + ni * 8u + group;
                const u32 b0 = *reinterpret_cast<const u32 *>(&sh_k[c0][k0 + part * 2u]);
                const u32 b1 = *reinterpret_cast<const u32 *>(&sh_k[c0][k0 + 8u + part * 2u]);
                const u32 b[2] = {b0, b1};
                mma_f16_m16n8k16(dot_h[ni], a, b);
            }
        }
        #pragma unroll
        for (u32 ni = 0; ni < 4u; ++ni) {
            #pragma unroll
            for (u32 j = 0; j < 4u; ++j) {
                if (dot_h[ni][j] > 0.0f) acc_total[ni][j] += dot_h[ni][j];
            }
        }
        barrier();
    }

    // 3. Scale by 1 / sqrt(128) and write causal scores.
    const float inv_sqrt = 1.0f / root(128.0f);
    const u32 t0 = t_base + wm * 16u + group;
    const u32 t1 = t0 + 8u;
    const u32 cb0 = (t0 < count) ? ((start_pos + t0 + 1u) / compress_ratio) : 0u;
    const u32 cb1 = (t1 < count) ? ((start_pos + t1 + 1u) / compress_ratio) : 0u;
    #pragma unroll
    for (u32 ni = 0; ni < 4u; ++ni) {
        const u32 g0 = g_base + wn * 32u + ni * 8u + part * 2u;
        if (t0 < count) {
            if (g0 < cb0) {
                scores[static_cast<unsigned long long>(t0) * score_stride + g0] =
                    acc_total[ni][0] * inv_sqrt;
            }
            if (g0 + 1u < cb0) {
                scores[static_cast<unsigned long long>(t0) * score_stride + g0 + 1u] =
                    acc_total[ni][1] * inv_sqrt;
            }
        }
        if (t1 < count) {
            if (g0 < cb1) {
                scores[static_cast<unsigned long long>(t1) * score_stride + g0] =
                    acc_total[ni][2] * inv_sqrt;
            }
            if (g0 + 1u < cb1) {
                scores[static_cast<unsigned long long>(t1) * score_stride + g0 + 1u] =
                    acc_total[ni][3] * inv_sqrt;
            }
        }
    }
}
