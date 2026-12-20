// Tensor-Core F16 FlashAttention-2 paged prefill (32Q x 32K, zero-spill)
// over Q8_0 and Q4_0 B=16 blocks.
// Computes 32 query tokens x 32 KV tokens (= 2 physical paged blocks) per CTA
// using 8 warps (2 Q-groups of 16 rows x 4 warps splitting K-cols [4x8] and
// head_dim [4x64]) via `mma.sync.aligned.m16n8k16` with F32 accumulation,
// zero duplicate Q*K^T, vectorized Q8_0/Q4_0 loads, optional sliding window,
// and gate modes 0 (none), 1 (scalar/head), 2 (elementwise).
// Grid: [num_q, ceil(count / 32), 1], Block: [256, 1, 1] (8 warps).
#pragma once
#include "attention/kv_q4.cuh"

DEVICE u32 pack_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

template <bool IS_Q4>
DEVICE void load_kv_32_to_smem(u16 (&sh_kv)[32][264], const u8 *src_q, const u16 *src_s,
                               u32 phys0, u32 phys1, u32 tile_len, u32 kv_h, u32 num_kv,
                               u32 head_dim, u32 tid) {
    const u32 groups = head_dim >> 5;
    if constexpr (!IS_Q4) {
        const u32 vec4 = head_dim >> 2;
        const u32 total = 32u * vec4;
        for (u32 idx = tid; idx < total; idx += 256u) {
            const u32 st = idx / vec4;
            const u32 q4 = idx % vec4;
            u32 *dst = reinterpret_cast<u32 *>(&sh_kv[st][q4 * 4u]);
            if (st < tile_len) {
                const u32 phys = (st < 16u) ? phys0 : phys1;
                const unsigned long long slot =
                    static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS + (st & 15u);
                const unsigned long long row = slot * num_kv + kv_h;
                const float sc = half_value(src_s[row * groups + (q4 >> 3)]);
                const u32 packed =
                    *reinterpret_cast<const u32 *>(src_q + row * head_dim + q4 * 4u);
                const float v0 = static_cast<float>(static_cast<signed char>(packed)) * sc;
                const float v1 = static_cast<float>(static_cast<signed char>(packed >> 8)) * sc;
                const float v2 = static_cast<float>(static_cast<signed char>(packed >> 16)) * sc;
                const float v3 = static_cast<float>(static_cast<signed char>(packed >> 24)) * sc;
                dst[0] = pack_f16x2(v0, v1);
                dst[1] = pack_f16x2(v2, v3);
            } else {
                dst[0] = 0u;
                dst[1] = 0u;
            }
        }
    } else {
        const u32 vec8 = head_dim >> 3;
        const u32 total = 32u * vec8;
        const u32 row_bytes = head_dim >> 1;
        for (u32 idx = tid; idx < total; idx += 256u) {
            const u32 st = idx / vec8;
            const u32 w = idx % vec8;
            const u32 g = w >> 2;
            const u32 sub = (w & 3u) * 4u;
            u32 *dst_lo = reinterpret_cast<u32 *>(&sh_kv[st][g * 32u + sub]);
            u32 *dst_hi = reinterpret_cast<u32 *>(&sh_kv[st][g * 32u + 16u + sub]);
            if (st < tile_len) {
                const u32 phys = (st < 16u) ? phys0 : phys1;
                const unsigned long long slot =
                    static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS + (st & 15u);
                const unsigned long long row = slot * num_kv + kv_h;
                const float sc = half_value(src_s[row * groups + g]);
                const u32 packed =
                    *reinterpret_cast<const u32 *>(src_q + row * row_bytes + g * 16u + sub);
                const float l0 = static_cast<float>(static_cast<int>(packed & 0x0fu) - 8) * sc;
                const float l1 = static_cast<float>(static_cast<int>((packed >> 8) & 0x0fu) - 8) * sc;
                const float l2 = static_cast<float>(static_cast<int>((packed >> 16) & 0x0fu) - 8) * sc;
                const float l3 = static_cast<float>(static_cast<int>((packed >> 24) & 0x0fu) - 8) * sc;
                const float h0 = static_cast<float>(static_cast<int>((packed >> 4) & 0x0fu) - 8) * sc;
                const float h1 = static_cast<float>(static_cast<int>((packed >> 12) & 0x0fu) - 8) * sc;
                const float h2 = static_cast<float>(static_cast<int>((packed >> 20) & 0x0fu) - 8) * sc;
                const float h3 = static_cast<float>(static_cast<int>((packed >> 28) & 0x0fu) - 8) * sc;
                dst_lo[0] = pack_f16x2(l0, l1);
                dst_lo[1] = pack_f16x2(l2, l3);
                dst_hi[0] = pack_f16x2(h0, h1);
                dst_hi[1] = pack_f16x2(h2, h3);
            } else {
                dst_lo[0] = 0u; dst_lo[1] = 0u;
                dst_hi[0] = 0u; dst_hi[1] = 0u;
            }
        }
    }
}

template <bool IS_Q4>
DEVICE void paged_prefill_quant_tc_impl(const float *q, const float *gate,
                                        const u8 *k_q, const u16 *k_s,
                                        const u8 *v_q, const u16 *v_s,
                                        float *out, const u32 *block_table,
                                        u32 start_pos, u32 count,
                                        u32 num_q, u32 num_kv, u32 head_dim,
                                        u32 window, u32 gate_mode) {
    static constexpr u32 STRIDE = 264;
    SHARED u16 sh_q[32][STRIDE];    // 16,896 B
    SHARED u16 sh_kv[32][STRIDE];   // 16,896 B
    SHARED float sh_s[32][32];      //  4,096 B
    SHARED u16 sh_p[32][32];        //  2,048 B
    SHARED float sh_m[32];
    SHARED float sh_l[32];
    SHARED float sh_alpha[32];      // Total ~40.3 KiB < 48 KiB

    const u32 h = block_x();
    const u32 cta_t_base = block_y() * 32u;
    if (cta_t_base >= count) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 q_half = warp >> 2;   // 0 or 1 (2 x 16 = 32 query rows)
    const u32 sub_w = warp & 3u;    // 0..3 (splits 32 K-cols into 4x8 and D into 4x64)
    const u32 group = lane >> 2;    // 0..7
    const u32 part = lane & 3u;     // 0..3

    const u32 kv_h = h / (num_q / num_kv);
    const u32 cta_last_t = (cta_t_base + 31u < count) ? (cta_t_base + 31u) : (count - 1u);
    const u32 max_pos = start_pos + cta_last_t;
    const u32 min_pos = start_pos + cta_t_base;
    const u32 s_first =
        (window > 0u && min_pos + 1u > window) ? ((min_pos + 1u - window) & ~31u) : 0u;
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    // 1. Load 32 query rows into sh_q as F16 once per CTA (F32x4 vectorized).
    const u32 vec4 = head_dim >> 2;
    for (u32 idx = tid; idx < 32u * vec4; idx += 256u) {
        const u32 r = idx / vec4;
        const u32 q4 = idx % vec4;
        const u32 t = cta_t_base + r;
        u32 *dst = reinterpret_cast<u32 *>(&sh_q[r][q4 * 4u]);
        if (t < count) {
            const float *qp =
                q + static_cast<unsigned long long>(t * num_q + h) * head_dim + q4 * 4u;
            const F32x4 v = *reinterpret_cast<const F32x4 *>(qp);
            dst[0] = pack_f16x2(v[0], v[1]);
            dst[1] = pack_f16x2(v[2], v[3]);
        } else {
            dst[0] = 0u;
            dst[1] = 0u;
        }
    }
    if (tid < 32u) {
        sh_m[tid] = negative_infinity();
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 0.0f;
    }
    barrier();

    const u32 q_row_base = q_half * 16u;
    const u32 d_base = sub_w * 64u;
    // Scalarized accumulator registers (8 x 4 = 32 floats) -> guaranteed zero .local spill!
    float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
    float o4[4] = {}, o5[4] = {}, o6[4] = {}, o7[4] = {};

    for (u32 s0 = s_first; s0 <= max_pos; s0 += 32u) {
        const u32 tile_len = (max_pos + 1u - s0) < 32u ? (max_pos + 1u - s0) : 32u;
        const u32 phys0 = block_table[s0 >> 4];
        const u32 phys1 = (tile_len > 16u) ? block_table[(s0 >> 4) + 1u] : phys0;

        // 2. Cooperatively dequantize K[32 x D] into sh_kv.
        load_kv_32_to_smem<IS_Q4>(
            sh_kv, k_q, k_s, phys0, phys1, tile_len, kv_h, num_kv, head_dim, tid);
        barrier();

        // 3. S[32 x 32] = Q[32 x D] * K[32 x D]^T (zero duplicate FLOPs).
        const u32 n_base = sub_w * 8u;
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 k0 = 0; k0 < head_dim; k0 += 16u) {
            const u32 qa[4] = {
                *reinterpret_cast<const u32 *>(&sh_q[q_row_base + group][k0 + part * 2u]),
                *reinterpret_cast<const u32 *>(&sh_q[q_row_base + group + 8u][k0 + part * 2u]),
                *reinterpret_cast<const u32 *>(&sh_q[q_row_base + group][k0 + part * 2u + 8u]),
                *reinterpret_cast<const u32 *>(&sh_q[q_row_base + group + 8u][k0 + part * 2u + 8u])
            };
            const u32 kb[2] = {
                *reinterpret_cast<const u32 *>(&sh_kv[n_base + group][k0 + part * 2u]),
                *reinterpret_cast<const u32 *>(&sh_kv[n_base + group][k0 + part * 2u + 8u])
            };
            mma_f16_m16n8k16(s_acc, qa, kb);
        }
        sh_s[q_row_base + group][n_base + part * 2u] = s_acc[0] * scale;
        sh_s[q_row_base + group][n_base + part * 2u + 1u] = s_acc[1] * scale;
        sh_s[q_row_base + group + 8u][n_base + part * 2u] = s_acc[2] * scale;
        sh_s[q_row_base + group + 8u][n_base + part * 2u + 1u] = s_acc[3] * scale;
        barrier();

        // 4. Online causal/window softmax over 32 rows (8 warps x 4 rows each) + load V into sh_kv.
        #pragma unroll
        for (u32 ri = 0; ri < 4u; ++ri) {
            const u32 row = warp * 4u + ri;
            const u32 t = cta_t_base + row;
            const u32 q_pos = start_pos + t;
            const u32 s = s0 + lane;
            const bool active = (t < count) && (lane < tile_len) && (s <= q_pos)
                && (window == 0u || s + window > q_pos);
            const float val = active ? sh_s[row][lane] : negative_infinity();
            const float row_max = warp_max_f32(val);
            const float m_old = sh_m[row];
            const float m_new = row_max > m_old ? row_max : m_old;
            const bool valid_m = m_new > -1.0e30f;
            const float alpha = (valid_m && m_old > -1.0e30f) ? exponential(m_old - m_new) : 0.0f;
            const float p = (active && valid_m) ? exponential(val - m_new) : 0.0f;
            const float p_sum = warp_sum(p);
            sh_p[row][lane] = f32_to_f16(p);
            if (lane == 0u) {
                sh_alpha[row] = alpha;
                sh_m[row] = m_new;
                sh_l[row] = sh_l[row] * alpha + p_sum;
            }
        }
        load_kv_32_to_smem<IS_Q4>(
            sh_kv, v_q, v_s, phys0, phys1, tile_len, kv_h, num_kv, head_dim, tid);
        barrier();

        // 5. Rescale O and accumulate O += P[16 x 32] * V[32 x 64] (zero spills).
        if (d_base < head_dim) {
            const float a0 = sh_alpha[q_row_base + group];
            const float a1 = sh_alpha[q_row_base + group + 8u];
            auto scale_o = [&](float acc[4]) {
                acc[0] *= a0; acc[1] *= a0; acc[2] *= a1; acc[3] *= a1;
            };
            scale_o(o0); scale_o(o1); scale_o(o2); scale_o(o3);
            scale_o(o4); scale_o(o5); scale_o(o6); scale_o(o7);

            #pragma unroll
            for (u32 ks = 0; ks < 2u; ++ks) {
                const u32 k0 = ks * 16u;
                const u32 pf[4] = {
                    *reinterpret_cast<const u32 *>(&sh_p[q_row_base + group][k0 + part * 2u]),
                    *reinterpret_cast<const u32 *>(&sh_p[q_row_base + group + 8u][k0 + part * 2u]),
                    *reinterpret_cast<const u32 *>(&sh_p[q_row_base + group][k0 + part * 2u + 8u]),
                    *reinterpret_cast<const u32 *>(&sh_p[q_row_base + group + 8u][k0 + part * 2u + 8u])
                };
                auto mma_col = [&](float acc[4], u32 ni) {
                    const u32 col = d_base + ni * 8u + group;
                    const u32 vf[2] = {
                        static_cast<u32>(sh_kv[k0 + part * 2u][col])
                            | (static_cast<u32>(sh_kv[k0 + part * 2u + 1u][col]) << 16),
                        static_cast<u32>(sh_kv[k0 + part * 2u + 8u][col])
                            | (static_cast<u32>(sh_kv[k0 + part * 2u + 9u][col]) << 16)
                    };
                    mma_f16_m16n8k16(acc, pf, vf);
                };
                mma_col(o0, 0u); mma_col(o1, 1u); mma_col(o2, 2u); mma_col(o3, 3u);
                mma_col(o4, 4u); mma_col(o5, 5u); mma_col(o6, 6u); mma_col(o7, 7u);
            }
        }
        barrier();
    }

    if (d_base >= head_dim) return;

    // 6. Normalize and apply optional gate.
    const u32 t0 = cta_t_base + q_row_base + group;
    const u32 t1 = cta_t_base + q_row_base + group + 8u;
    float inv_l0 = sh_l[q_row_base + group] > 0.0f ? (1.0f / sh_l[q_row_base + group]) : 0.0f;
    float inv_l1 = sh_l[q_row_base + group + 8u] > 0.0f ? (1.0f / sh_l[q_row_base + group + 8u]) : 0.0f;
    if (gate_mode == 1u) {
        if (t0 < count) inv_l0 *= sigmoid(gate[static_cast<unsigned long long>(t0) * num_q + h]);
        if (t1 < count) inv_l1 *= sigmoid(gate[static_cast<unsigned long long>(t1) * num_q + h]);
    }
    auto store_o = [&](const float acc[4], u32 ni) {
        const u32 d0 = d_base + ni * 8u + part * 2u;
        if (d0 >= head_dim) return;
        if (t0 < count) {
            const unsigned long long off0 =
                static_cast<unsigned long long>(t0 * num_q + h) * head_dim + d0;
            float y0 = acc[0] * inv_l0;
            float y1 = acc[1] * inv_l0;
            if (gate_mode == 2u) { y0 *= sigmoid(gate[off0]); y1 *= sigmoid(gate[off0 + 1u]); }
            out[off0] = y0;
            out[off0 + 1u] = y1;
        }
        if (t1 < count) {
            const unsigned long long off1 =
                static_cast<unsigned long long>(t1 * num_q + h) * head_dim + d0;
            float y0 = acc[2] * inv_l1;
            float y1 = acc[3] * inv_l1;
            if (gate_mode == 2u) { y0 *= sigmoid(gate[off1]); y1 *= sigmoid(gate[off1 + 1u]); }
            out[off1] = y0;
            out[off1 + 1u] = y1;
        }
    };
    store_o(o0, 0u); store_o(o1, 1u); store_o(o2, 2u); store_o(o3, 3u);
    store_o(o4, 4u); store_o(o5, 5u); store_o(o6, 6u); store_o(o7, 7u);
}

KERNEL void paged_attn_prefill_q8_tc(const float *q, const float *gate,
                                     const u8 *k_q, const u16 *k_s,
                                     const u8 *v_q, const u16 *v_s,
                                     float *out, const u32 *block_table,
                                     u32 start_pos, u32 count,
                                     u32 num_q, u32 num_kv, u32 head_dim,
                                     u32 window, u32 gate_mode) {
    paged_prefill_quant_tc_impl<false>(
        q, gate, k_q, k_s, v_q, v_s, out, block_table,
        start_pos, count, num_q, num_kv, head_dim, window, gate_mode);
}

KERNEL void paged_attn_prefill_q4_tc(const float *q, const float *gate,
                                     const u8 *k_q, const u16 *k_s,
                                     const u8 *v_q, const u16 *v_s,
                                     float *out, const u32 *block_table,
                                     u32 start_pos, u32 count,
                                     u32 num_q, u32 num_kv, u32 head_dim,
                                     u32 window, u32 gate_mode) {
    paged_prefill_quant_tc_impl<true>(
        q, gate, k_q, k_s, v_q, v_s, out, block_table,
        start_pos, count, num_q, num_kv, head_dim, window, gate_mode);
}
