// Tensor-Core F16 FlashAttention-2 prefill for width=128 F32 KV architectures
// (sliding + full GQA). Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
// Grid: [num_q, ceil(count / 16), 1], Block: 128 (4 warps).
#pragma once
#include "common/common.cuh"

KERNEL void attention_tc_width128(const float *q, const float *k_in, const float *v_in,
                                  const float *k_cache, const float *v_cache,
                                  const float *gates,
                                  float *out, const u32 *ids,
                                  u32 num_q, u32 num_kv, u32 window,
                                  u32 capacity, u32 ring_mask, u32 count) {
    static constexpr u32 S_D = 136;
    static constexpr u32 S_P = 40;
    SHARED u16 sh_q[16][S_D];
    SHARED u16 sh_k[32][S_D];
    SHARED u16 sh_v[32][S_D];
    SHARED u16 sh_p[16][S_P];
    SHARED float sh_s[16][32];
    SHARED float sh_m[16];
    SHARED float sh_l[16];
    SHARED float sh_alpha[16];

    const u32 h = block_x();
    const u32 t_base = block_y() * 16;
    if (t_base >= count) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;

    const u32 start = ids[0];
    const u32 max_t = (t_base + 15 < count) ? (t_base + 15) : (count - 1);
    const u32 max_pos = start + max_t;
    const u32 min_pos = (window > 0 && start + t_base + 1 > window)
        ? (start + t_base + 1 - window) : 0;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(128.0f);

    // 1. Load Q[16 x 128] into sh_q as f16 (16 rows x 32 F32x4 = 512 loads -> 4/thread).
    for (u32 idx = tid; idx < 16 * 32; idx += 128) {
        const u32 r = idx >> 5;
        const u32 c4 = idx & 31;
        const u32 t = t_base + r;
        if (t < count) {
            const F32x4 qv = *reinterpret_cast<const F32x4 *>(
                q + static_cast<unsigned long long>(t * num_q + h) * 128 + c4 * 4);
            sh_q[r][c4 * 4 + 0] = f32_to_f16(qv[0]);
            sh_q[r][c4 * 4 + 1] = f32_to_f16(qv[1]);
            sh_q[r][c4 * 4 + 2] = f32_to_f16(qv[2]);
            sh_q[r][c4 * 4 + 3] = f32_to_f16(qv[3]);
        } else {
            sh_q[r][c4 * 4 + 0] = 0; sh_q[r][c4 * 4 + 1] = 0;
            sh_q[r][c4 * 4 + 2] = 0; sh_q[r][c4 * 4 + 3] = 0;
        }
    }
    if (tid < 16) {
        sh_m[tid] = negative_infinity();
        sh_l[tid] = 0.0f;
    }
    barrier();

    float o_acc[4][4] = {};
    const u32 d_base = warp * 32;

    for (u32 s0 = min_pos; s0 <= max_pos; s0 += 32) {
        const u32 tile_len = (max_pos + 1 - s0) < 32 ? (max_pos + 1 - s0) : 32;

        // 2. Load K[32 x 128] and V[32 x 128] into sh_k/sh_v as f16.
        for (u32 idx = tid; idx < 32 * 32; idx += 128) {
            const u32 r = idx >> 5;
            const u32 c4 = idx & 31;
            if (r < tile_len) {
                const u32 s = s0 + r;
                const float *kp;
                const float *vp;
                if (window > 0 && s >= start) {
                    const unsigned long long off =
                        static_cast<unsigned long long>((s - start) * num_kv + kv_h) * 128 + c4 * 4;
                    kp = k_in + off;
                    vp = v_in + off;
                } else {
                    const u32 slot = (ring_mask != 0xffffffffu) ? (s & ring_mask) : (s % capacity);
                    const unsigned long long off =
                        static_cast<unsigned long long>(slot * num_kv + kv_h) * 128 + c4 * 4;
                    kp = k_cache + off;
                    vp = v_cache + off;
                }
                const F32x4 kv = *reinterpret_cast<const F32x4 *>(kp);
                const F32x4 vv = *reinterpret_cast<const F32x4 *>(vp);
                sh_k[r][c4 * 4 + 0] = f32_to_f16(kv[0]);
                sh_k[r][c4 * 4 + 1] = f32_to_f16(kv[1]);
                sh_k[r][c4 * 4 + 2] = f32_to_f16(kv[2]);
                sh_k[r][c4 * 4 + 3] = f32_to_f16(kv[3]);
                sh_v[r][c4 * 4 + 0] = f32_to_f16(vv[0]);
                sh_v[r][c4 * 4 + 1] = f32_to_f16(vv[1]);
                sh_v[r][c4 * 4 + 2] = f32_to_f16(vv[2]);
                sh_v[r][c4 * 4 + 3] = f32_to_f16(vv[3]);
            } else {
                sh_k[r][c4 * 4 + 0] = 0; sh_k[r][c4 * 4 + 1] = 0;
                sh_k[r][c4 * 4 + 2] = 0; sh_k[r][c4 * 4 + 3] = 0;
                sh_v[r][c4 * 4 + 0] = 0; sh_v[r][c4 * 4 + 1] = 0;
                sh_v[r][c4 * 4 + 2] = 0; sh_v[r][c4 * 4 + 3] = 0;
            }
        }
        barrier();

        // 3. QK^T: 4 warps compute 4 x (16 x 8) = 16 x 32 scores.
        const u32 k_col = warp * 8;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 k0 = 0; k0 < 128; k0 += 16) {
            const u32 a0 = *reinterpret_cast<const u32 *>(&sh_q[group][k0 + part * 2]);
            const u32 a1 = *reinterpret_cast<const u32 *>(&sh_q[group + 8][k0 + part * 2]);
            const u32 a2 = *reinterpret_cast<const u32 *>(&sh_q[group][k0 + 8 + part * 2]);
            const u32 a3 = *reinterpret_cast<const u32 *>(&sh_q[group + 8][k0 + 8 + part * 2]);
            const u32 b0 = *reinterpret_cast<const u32 *>(&sh_k[k_col + group][k0 + part * 2]);
            const u32 b1 = *reinterpret_cast<const u32 *>(&sh_k[k_col + group][k0 + 8 + part * 2]);
            const u32 a[4] = {a0, a1, a2, a3};
            const u32 b[2] = {b0, b1};
            mma_f16_m16n8k16(sc, a, b);
        }
        sh_s[group][k_col + part * 2]         = sc[0] * scale;
        sh_s[group][k_col + part * 2 + 1]     = sc[1] * scale;
        sh_s[group + 8][k_col + part * 2]     = sc[2] * scale;
        sh_s[group + 8][k_col + part * 2 + 1] = sc[3] * scale;
        barrier();

        // 4. Online causal + sliding-window softmax over 16 rows x 32 keys.
        #pragma unroll
        for (u32 ri = 0; ri < 4; ++ri) {
            const u32 r = warp * 4 + ri;
            const u32 t = t_base + r;
            const u32 q_pos = start + t;
            const u32 s = s0 + lane;
            const bool valid = (t < count) && (lane < tile_len) && (s <= q_pos)
                && (window == 0 || s + window > q_pos);
            const float val = valid ? sh_s[r][lane] : negative_infinity();
            float rmax = val;
            #pragma unroll
            for (u32 bit = 16; bit != 0; bit >>= 1) {
                const float o = shuffle_xor(rmax, bit);
                rmax = o > rmax ? o : rmax;
            }
            const float m_old = sh_m[r];
            const float m_new = rmax > m_old ? rmax : m_old;
            const float alpha = (m_old > -1.0e30f && m_new > -1.0e30f)
                ? exponential(m_old - m_new) : 0.0f;
            const float p = valid ? exponential(val - m_new) : 0.0f;
            const float psum = warp_sum(p);
            sh_p[r][lane] = f32_to_f16(p);
            if (lane == 0) {
                sh_m[r] = m_new;
                sh_l[r] = sh_l[r] * alpha + psum;
                sh_alpha[r] = alpha;
            }
        }
        barrier();

        // 5. Rescale accumulators and P @ V (4 warps x 32 dims = 128).
        const float al0 = sh_alpha[group];
        const float al1 = sh_alpha[group + 8];
        #pragma unroll
        for (u32 ni = 0; ni < 4; ++ni) {
            o_acc[ni][0] *= al0; o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al1; o_acc[ni][3] *= al1;
        }
        #pragma unroll
        for (u32 s_step = 0; s_step < 32; s_step += 16) {
            const u32 a0 = *reinterpret_cast<const u32 *>(&sh_p[group][s_step + part * 2]);
            const u32 a1 = *reinterpret_cast<const u32 *>(&sh_p[group + 8][s_step + part * 2]);
            const u32 a2 = *reinterpret_cast<const u32 *>(&sh_p[group][s_step + 8 + part * 2]);
            const u32 a3 = *reinterpret_cast<const u32 *>(&sh_p[group + 8][s_step + 8 + part * 2]);
            const u32 a[4] = {a0, a1, a2, a3};
            #pragma unroll
            for (u32 ni = 0; ni < 4; ++ni) {
                const u32 dc = d_base + ni * 8 + group;
                const u32 b0 = static_cast<u32>(sh_v[s_step + part * 2][dc])
                             | (static_cast<u32>(sh_v[s_step + part * 2 + 1][dc]) << 16);
                const u32 b1 = static_cast<u32>(sh_v[s_step + 8 + part * 2][dc])
                             | (static_cast<u32>(sh_v[s_step + 8 + part * 2 + 1][dc]) << 16);
                const u32 b[2] = {b0, b1};
                mma_f16_m16n8k16(o_acc[ni], a, b);
            }
        }
        barrier();
    }

    float inv_l0 = sh_l[group] > 0.0f ? (1.0f / sh_l[group]) : 0.0f;
    float inv_l1 = sh_l[group + 8] > 0.0f ? (1.0f / sh_l[group + 8]) : 0.0f;
    const u32 t0 = t_base + group;
    const u32 t1 = t_base + group + 8;
    if (gates != nullptr) {
        if (t0 < count) {
            inv_l0 /= (1.0f + exponential(-gates[static_cast<unsigned long long>(t0) * num_q + h]));
        }
        if (t1 < count) {
            inv_l1 /= (1.0f + exponential(-gates[static_cast<unsigned long long>(t1) * num_q + h]));
        }
    }
    #pragma unroll
    for (u32 ni = 0; ni < 4; ++ni) {
        const u32 d0 = d_base + ni * 8 + part * 2;
        if (t0 < count) {
            const unsigned long long off0 = static_cast<unsigned long long>(t0 * num_q + h) * 128 + d0;
            out[off0]     = o_acc[ni][0] * inv_l0;
            out[off0 + 1] = o_acc[ni][1] * inv_l0;
        }
        if (t1 < count) {
            const unsigned long long off1 = static_cast<unsigned long long>(t1 * num_q + h) * 128 + d0;
            out[off1]     = o_acc[ni][2] * inv_l1;
            out[off1 + 1] = o_acc[ni][3] * inv_l1;
        }
    }
}
