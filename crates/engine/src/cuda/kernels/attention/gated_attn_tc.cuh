// Tensor-Core F16 FlashAttention-2 for gated full-attention prefill & decode (sm_120).
// Computes 16 query tokens x 32 KV tokens per tile using mma.sync.m16n8k16.f32.f16
// with a single online softmax rescale per 32-token KV block and output sigmoid gate.
#pragma once
#include "common/common.cuh"

// Grid: [num_q, ceil(count / 16), 1], Block: 128 (4 warps).
// Requires head_dim <= 256 and head_dim % 16 == 0.
KERNEL void gated_attn_f16_tc(const float *q, const float *gate,
                                    const u16 *k_cache, const u16 *v_cache,
                                    float *out, const u32 *cursor,
                                    u32 count, u32 num_q, u32 num_kv, u32 head_dim) {
    static constexpr u32 STRIDE = 264;       // 256 + 8 u16 pad to avoid bank conflicts
    SHARED u16 sh_q[16][STRIDE];             // 8448 B
    SHARED u16 sh_kv[32][STRIDE];            // 16896 B (reused for K then V)
    SHARED float sh_s[16][32];               // 2048 B
    SHARED u16 sh_p[16][32];                 // 1024 B
    SHARED float sh_m[16];
    SHARED float sh_l[16];
    SHARED float sh_alpha[16];

    const u32 h = block_x();
    const u32 t_base = block_y() * 16;
    if (t_base >= count) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;             // 0..7
    const u32 part = lane & 3;               // 0..3

    const u32 kv_h = h / (num_q / num_kv);
    const u32 base_pos = cursor[0];
    const u32 last_t = (t_base + 15 < count) ? (t_base + 15) : (count - 1);
    const u32 max_pos = base_pos + last_t;
    const float scale = 1.0f / root(static_cast<float>(head_dim));
    const u32 vec8 = head_dim >> 3;          // 128-bit = 8 f16 per vectorized load

    // Load 16 query rows into sh_q as F16 once per CTA (F32x4 vectorized).
    const u32 vec4 = head_dim >> 2;
    for (u32 idx = tid; idx < 16 * vec4; idx += 128) {
        const u32 r = idx / vec4;
        const u32 q4 = idx % vec4;
        const u32 t = t_base + r;
        if (t < count) {
            const float *qp = q + static_cast<unsigned long long>(t * num_q + h) * head_dim + q4 * 4;
            const F32x4 v = *reinterpret_cast<const F32x4 *>(qp);
            sh_q[r][q4 * 4 + 0] = f32_to_f16(v[0]);
            sh_q[r][q4 * 4 + 1] = f32_to_f16(v[1]);
            sh_q[r][q4 * 4 + 2] = f32_to_f16(v[2]);
            sh_q[r][q4 * 4 + 3] = f32_to_f16(v[3]);
        } else {
            reinterpret_cast<u64 *>(&sh_q[r][q4 * 4])[0] = 0;
        }
    }
    if (tid < 16) {
        sh_m[tid] = negative_infinity();
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 0.0f;
    }
    barrier();

    float o_acc[8][4] = {};
    const u32 d_base = warp * 64;

    for (u32 s0 = 0; s0 <= max_pos; s0 += 32) {
        const u32 tile_len = (max_pos + 1 - s0) < 32 ? (max_pos + 1 - s0) : 32;

        // 1. Load K[s0 .. s0+tile_len] into sh_kv (128-bit vectorized = 8 f16/thread).
        for (u32 idx = tid; idx < 32 * vec8; idx += 128) {
            const u32 st = idx / vec8;
            const u32 v = idx % vec8;
            u32 *dst = reinterpret_cast<u32 *>(&sh_kv[st][v * 8]);
            if (st < tile_len) {
                const unsigned long long kv_off =
                    static_cast<unsigned long long>((s0 + st) * num_kv + kv_h) * head_dim + v * 8;
                u32 tmp[4];
                int8_load4(reinterpret_cast<const u8 *>(k_cache + kv_off), tmp);
                dst[0] = tmp[0]; dst[1] = tmp[1]; dst[2] = tmp[2]; dst[3] = tmp[3];
            } else {
                dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
            }
        }
        barrier();

        // 2. S[16 x 32] = Q[16 x D] * K[32 x D]^T; warp w owns 8 KV columns [w*8 .. w*8+7].
        const u32 n_base = warp * 8;
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 k0 = 0; k0 < head_dim; k0 += 16) {
            const u32 a[4] = {
                *reinterpret_cast<const u32 *>(&sh_q[group][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_q[group + 8][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_q[group][k0 + part * 2 + 8]),
                *reinterpret_cast<const u32 *>(&sh_q[group + 8][k0 + part * 2 + 8])
            };
            const u32 b[2] = {
                *reinterpret_cast<const u32 *>(&sh_kv[n_base + group][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_kv[n_base + group][k0 + part * 2 + 8])
            };
            mma_f16_m16n8k16(s_acc, a, b);
        }
        sh_s[group][n_base + part * 2]         = s_acc[0] * scale;
        sh_s[group][n_base + part * 2 + 1]     = s_acc[1] * scale;
        sh_s[group + 8][n_base + part * 2]     = s_acc[2] * scale;
        sh_s[group + 8][n_base + part * 2 + 1] = s_acc[3] * scale;
        barrier();

        // 3. Load V into sh_kv (128-bit vectorized) AND compute online softmax over sh_s -> sh_p.
        for (u32 idx = tid; idx < 32 * vec8; idx += 128) {
            const u32 st = idx / vec8;
            const u32 v = idx % vec8;
            u32 *dst = reinterpret_cast<u32 *>(&sh_kv[st][v * 8]);
            if (st < tile_len) {
                const unsigned long long kv_off =
                    static_cast<unsigned long long>((s0 + st) * num_kv + kv_h) * head_dim + v * 8;
                u32 tmp[4];
                int8_load4(reinterpret_cast<const u8 *>(v_cache + kv_off), tmp);
                dst[0] = tmp[0]; dst[1] = tmp[1]; dst[2] = tmp[2]; dst[3] = tmp[3];
            } else {
                dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
            }
        }

        #pragma unroll
        for (u32 ri = 0; ri < 4; ++ri) {
            const u32 row = warp * 4 + ri;
            const u32 t = t_base + row;
            const bool active = (t < count) && (lane < tile_len) && (s0 + lane <= base_pos + t);
            const float val = active ? sh_s[row][lane] : negative_infinity();
            const float row_max = warp_max_f32(val);
            const float m_old = sh_m[row];
            const float m_new = row_max > m_old ? row_max : m_old;
            const bool valid_m = m_new > -1.0e30f;
            const float alpha = (valid_m && m_old > -1.0e30f) ? exponential(m_old - m_new) : 0.0f;
            const float p = (active && valid_m) ? exponential(val - m_new) : 0.0f;
            const float p_sum = warp_sum(p);
            sh_p[row][lane] = f32_to_f16(p);
            if (lane == 0) {
                sh_alpha[row] = alpha;
                sh_m[row] = m_new;
                sh_l[row] = sh_l[row] * alpha + p_sum;
            }
        }
        barrier();

        // 4. Rescale O and accumulate O += P[16 x 32] * V[32 x D].
        const float a0 = sh_alpha[group];
        const float a1 = sh_alpha[group + 8];
        #pragma unroll
        for (u32 ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= a0;
            o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1;
            o_acc[ni][3] *= a1;
        }

        #pragma unroll
        for (u32 ks = 0; ks < 2; ++ks) {
            const u32 k0 = ks * 16;
            const u32 p_frag[4] = {
                *reinterpret_cast<const u32 *>(&sh_p[group][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_p[group + 8][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_p[group][k0 + part * 2 + 8]),
                *reinterpret_cast<const u32 *>(&sh_p[group + 8][k0 + part * 2 + 8])
            };
            #pragma unroll
            for (u32 ni = 0; ni < 8; ++ni) {
                const u32 d0 = d_base + ni * 8;
                if (d0 >= head_dim) break;
                const u32 col = d0 + group;
                const u32 v_frag[2] = {
                    static_cast<u32>(sh_kv[k0 + part * 2][col])
                        | (static_cast<u32>(sh_kv[k0 + part * 2 + 1][col]) << 16),
                    static_cast<u32>(sh_kv[k0 + part * 2 + 8][col])
                        | (static_cast<u32>(sh_kv[k0 + part * 2 + 9][col]) << 16)
                };
                mma_f16_m16n8k16(o_acc[ni], p_frag, v_frag);
            }
        }
        barrier();
    }

    // 5. Finalize: normalize by 1/l and apply sigmoid(gate).
    const float inv_l0 = sh_l[group] > 0.0f ? (1.0f / sh_l[group]) : 0.0f;
    const float inv_l1 = sh_l[group + 8] > 0.0f ? (1.0f / sh_l[group + 8]) : 0.0f;
    const u32 t0 = t_base + group;
    const u32 t1 = t_base + group + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 8; ++ni) {
        const u32 d0 = d_base + ni * 8 + part * 2;
        if (d0 >= head_dim) break;
        if (t0 < count) {
            const unsigned long long off0 = static_cast<unsigned long long>(t0 * num_q + h) * head_dim + d0;
            out[off0]     = o_acc[ni][0] * inv_l0 * sigmoid(gate[off0]);
            out[off0 + 1] = o_acc[ni][1] * inv_l0 * sigmoid(gate[off0 + 1]);
        }
        if (t1 < count) {
            const unsigned long long off1 = static_cast<unsigned long long>(t1 * num_q + h) * head_dim + d0;
            out[off1]     = o_acc[ni][2] * inv_l1 * sigmoid(gate[off1]);
            out[off1 + 1] = o_acc[ni][3] * inv_l1 * sigmoid(gate[off1 + 1]);
        }
    }
}

// 4-CTA x 8-warp split-KV F16 FlashDecoding for single-token (count == 1) attention.
// Launches 4 * num_q CTAs (= 64 CTAs on 16-head models -> 91% SM utilization!).
// Grid: [num_q, 4, 1], Block: 256 (8 warps). Fixed split count is CUDA-Graph safe.
KERNEL void gated_attn_f16_split(const float *q, const u16 *k_cache,
                                       const u16 *v_cache, float *scratch,
                                       const u32 *cursor, u32 num_q,
                                       u32 num_kv, u32 head_dim) {
    SHARED float sh_m[8];
    SHARED float sh_l[8];
    SHARED float sh_o[8][256];

    const u32 h = block_x();
    const u32 split = block_y();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 pos = cursor[0];
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));
    const u32 d0 = lane * 8;
    const bool active_lane = d0 < head_dim;

    float q_reg[8] = {};
    float acc[8] = {};
    const unsigned long long q_off = static_cast<unsigned long long>(h) * head_dim;
    if (active_lane) {
        const F32x4 q0 = *reinterpret_cast<const F32x4 *>(q + q_off + d0);
        const F32x4 q1 = *reinterpret_cast<const F32x4 *>(q + q_off + d0 + 4);
        q_reg[0] = q0[0]; q_reg[1] = q0[1]; q_reg[2] = q0[2]; q_reg[3] = q0[3];
        q_reg[4] = q1[0]; q_reg[5] = q1[1]; q_reg[6] = q1[2]; q_reg[7] = q1[3];
    }

    float m = negative_infinity();
    float l = 0.0f;

    for (u32 s = split * 8 + warp; s <= pos; s += 32) {
        float dot = 0.0f;
        const unsigned long long kv_off =
            static_cast<unsigned long long>(s * num_kv + kv_h) * head_dim + d0;
        if (active_lane) {
            u32 kw[4];
            int8_load4(reinterpret_cast<const u8 *>(k_cache + kv_off), kw);
            dot += q_reg[0] * half_value(static_cast<u16>(kw[0] & 0xffffu))
                 + q_reg[1] * half_value(static_cast<u16>(kw[0] >> 16))
                 + q_reg[2] * half_value(static_cast<u16>(kw[1] & 0xffffu))
                 + q_reg[3] * half_value(static_cast<u16>(kw[1] >> 16))
                 + q_reg[4] * half_value(static_cast<u16>(kw[2] & 0xffffu))
                 + q_reg[5] * half_value(static_cast<u16>(kw[2] >> 16))
                 + q_reg[6] * half_value(static_cast<u16>(kw[3] & 0xffffu))
                 + q_reg[7] * half_value(static_cast<u16>(kw[3] >> 16));
        }
        dot = warp_sum(dot) * scale;
        const float m_new = dot > m ? dot : m;
        const float alpha = (m > -1.0e30f) ? exponential(m - m_new) : 0.0f;
        const float p = exponential(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        if (active_lane) {
            u32 vw[4];
            int8_load4(reinterpret_cast<const u8 *>(v_cache + kv_off), vw);
            acc[0] = acc[0] * alpha + p * half_value(static_cast<u16>(vw[0] & 0xffffu));
            acc[1] = acc[1] * alpha + p * half_value(static_cast<u16>(vw[0] >> 16));
            acc[2] = acc[2] * alpha + p * half_value(static_cast<u16>(vw[1] & 0xffffu));
            acc[3] = acc[3] * alpha + p * half_value(static_cast<u16>(vw[1] >> 16));
            acc[4] = acc[4] * alpha + p * half_value(static_cast<u16>(vw[2] & 0xffffu));
            acc[5] = acc[5] * alpha + p * half_value(static_cast<u16>(vw[2] >> 16));
            acc[6] = acc[6] * alpha + p * half_value(static_cast<u16>(vw[3] & 0xffffu));
            acc[7] = acc[7] * alpha + p * half_value(static_cast<u16>(vw[3] >> 16));
        }
    }

    if (lane == 0) {
        sh_m[warp] = m;
        sh_l[warp] = l;
    }
    if (active_lane) {
        #pragma unroll
        for (u32 i = 0; i < 8; ++i) sh_o[warp][d0 + i] = acc[i];
    }
    barrier();

    float *dst = scratch + static_cast<unsigned long long>(h * 4 + split) * (head_dim + 2);
    if (tid < head_dim) {
        float g_max = negative_infinity();
        #pragma unroll
        for (u32 w = 0; w < 8; ++w) {
            if (sh_l[w] > 0.0f && sh_m[w] > g_max) g_max = sh_m[w];
        }
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (u32 w = 0; w < 8; ++w) {
            if (sh_l[w] > 0.0f) {
                const float scale_w = exponential(sh_m[w] - g_max);
                num += sh_o[w][tid] * scale_w;
                den += sh_l[w] * scale_w;
            }
        }
        if (tid == 0) {
            dst[0] = g_max;
            dst[1] = den;
        }
        dst[2 + tid] = num;
    }
}

// Merge 4 split-KV FlashDecoding partials and apply sigmoid(gate).
// Grid: [num_q, 1, 1], Block: 256.
KERNEL void gated_attn_f16_merge(const float *scratch, const float *gate,
                                       float *out, u32 head_dim) {
    const u32 h = block_x();
    const u32 d = thread_x();
    if (d >= head_dim) return;
    const u32 stride = head_dim + 2;
    const float *base = scratch + static_cast<unsigned long long>(h * 4) * stride;

    float g_max = negative_infinity();
    #pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        const float ls = base[s * stride + 1];
        const float ms = base[s * stride];
        if (ls > 0.0f && ms > g_max) g_max = ms;
    }
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        const float ls = base[s * stride + 1];
        if (ls > 0.0f) {
            const float w = exponential(base[s * stride] - g_max);
            num += base[s * stride + 2 + d] * w;
            den += ls * w;
        }
    }
    const unsigned long long off = static_cast<unsigned long long>(h) * head_dim + d;
    out[off] = (num / den) * sigmoid(gate[off]);
}
