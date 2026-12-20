// GQA-shared (3 or 6 query heads per CTA) dynamic split-KV FlashDecoding over
// B = 16 paged F16, Q8_0, and Q4_0 KV caches (head_dim = 128).
// Eliminates 3x..6x redundant DRAM KV reads across GQA query heads and scales
// split-KV parallelism proportionally to sequence length (up to 64 splits).
// Grid: [num_q / G_HEADS, batch, num_splits], Block: [256, 1, 1] (8 warps).
#pragma once
#include "attention/paged_decode_gqa.cuh"

// MODE: 0 = F16, 1 = Q8_0, 2 = Q4_0.
template <u32 MODE, u32 G_HEADS>
DEVICE void paged_decode_gqa_d128_impl(const float *q,
                                       const void *k_data, const u16 *k_s,
                                       const void *v_data, const u16 *v_s,
                                       float *partials, const u32 *seq_lens,
                                       const u32 *block_tables, u32 max_blocks,
                                       u32 num_q, u32 num_kv, u32 window, u32 num_splits) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][128];

    const bool direct_out = (num_splits == 0u);
    const u32 eff_splits = direct_out ? 1u : num_splits;
    const u32 h0 = block_x() * G_HEADS;
    const u32 b = block_y();
    const u32 split = block_z();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;

    const u32 total_len = seq_lens[b];
    const u32 first = (window > 0u && total_len > window) ? (total_len - window) : 0u;
    const u32 first_blk = first >> 4;
    const u32 last_blk = (total_len + 15u) >> 4;
    const u32 n_blks = (last_blk > first_blk) ? (last_blk - first_blk) : 0u;
    const u32 blks_per_split = (n_blks + eff_splits - 1u) / eff_splits;
    const u32 sb = first_blk + split * blks_per_split;
    const u32 se = (sb + blks_per_split < last_blk) ? (sb + blks_per_split) : last_blk;

    const u32 kv_h = h0 / (num_q / num_kv);
    const u32 *bt = block_tables + static_cast<unsigned long long>(b) * max_blocks;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Lane-to-dimension mapping (4 dims per lane across 32 lanes = 128 dims):
    // F16/Q8_0: contiguous [lane*4 .. lane*4 + 3], group = lane >> 3 (0..3).
    // Q4_0: 2 low-nibble dims [grp*32 + sub*2 .. +1] and 2 high-nibble dims [+16..+17].
    const u32 grp = lane >> 3;
    const u32 sub = lane & 7u;
    const u32 d_lo = (MODE == 2u) ? (grp * 32u + sub * 2u) : (lane * 4u);
    const u32 d_hi = (MODE == 2u) ? (d_lo + 16u) : (d_lo + 2u);

    float q_reg[G_HEADS][4];
    float acc[G_HEADS][4];
    float m[G_HEADS];
    float l[G_HEADS];
    #pragma unroll
    for (u32 g = 0u; g < G_HEADS; ++g) {
        const unsigned long long q_off =
            static_cast<unsigned long long>(b * num_q + h0 + g) * 128ull;
        q_reg[g][0] = q[q_off + d_lo + 0u] * scale;
        q_reg[g][1] = q[q_off + d_lo + 1u] * scale;
        q_reg[g][2] = q[q_off + d_hi + 0u] * scale;
        q_reg[g][3] = q[q_off + d_hi + 1u] * scale;
        acc[g][0] = 0.0f;
        acc[g][1] = 0.0f;
        acc[g][2] = 0.0f;
        acc[g][3] = 0.0f;
        m[g] = negative_infinity();
        l[g] = 0.0f;
    }

    for (u32 blk = sb; blk < se; ++blk) {
        const unsigned long long phys_base =
            static_cast<unsigned long long>(bt[blk]) * KV_BLOCK_TOKENS;
        const u32 tok_blk = blk * KV_BLOCK_TOKENS;
        #pragma unroll
        for (u32 half_blk = 0u; half_blk < 2u; ++half_blk) {
            const u32 t_in_blk = half_blk * 8u + warp;
            const u32 s = tok_blk + t_in_blk;
            if (s < first || s >= total_len) continue;
            const unsigned long long row = (phys_base + t_in_blk) * num_kv + kv_h;

            float kf0, kf1, kf2, kf3;
            if constexpr (MODE == 0u) {
                const u16 *kp = static_cast<const u16 *>(k_data) + row * 128ull + lane * 4u;
                const U32x2 pk = *reinterpret_cast<const U32x2 *>(kp);
                kf0 = half_value(static_cast<u16>(pk.x));
                kf1 = half_value(static_cast<u16>(pk.x >> 16));
                kf2 = half_value(static_cast<u16>(pk.y));
                kf3 = half_value(static_cast<u16>(pk.y >> 16));
            } else if constexpr (MODE == 1u) {
                const float ks = half_value(k_s[row * 4ull + grp]);
                const u8 *kp = static_cast<const u8 *>(k_data) + row * 128ull + lane * 4u;
                const u32 pk = *reinterpret_cast<const u32 *>(kp);
                kf0 = static_cast<float>(static_cast<signed char>(pk)) * ks;
                kf1 = static_cast<float>(static_cast<signed char>(pk >> 8)) * ks;
                kf2 = static_cast<float>(static_cast<signed char>(pk >> 16)) * ks;
                kf3 = static_cast<float>(static_cast<signed char>(pk >> 24)) * ks;
            } else {
                const float ks = half_value(k_s[row * 4ull + grp]);
                const u8 *kp = static_cast<const u8 *>(k_data) + row * 64ull + grp * 16u + sub * 2u;
                const u16 pk = *reinterpret_cast<const u16 *>(kp);
                kf0 = static_cast<float>(static_cast<int>(pk & 0x0fu) - 8) * ks;
                kf1 = static_cast<float>(static_cast<int>((pk >> 8) & 0x0fu) - 8) * ks;
                kf2 = static_cast<float>(static_cast<int>((pk >> 4) & 0x0fu) - 8) * ks;
                kf3 = static_cast<float>(static_cast<int>((pk >> 12) & 0x0fu) - 8) * ks;
            }

            float p_w[G_HEADS];
            #pragma unroll
            for (u32 g = 0u; g < G_HEADS; ++g) {
                float dot = q_reg[g][0] * kf0 + q_reg[g][1] * kf1
                          + q_reg[g][2] * kf2 + q_reg[g][3] * kf3;
                dot = warp_sum(dot);
                const float m_new = dot > m[g] ? dot : m[g];
                const float alpha = l[g] == 0.0f ? 0.0f : exponential(m[g] - m_new);
                const float p = exponential(dot - m_new);
                l[g] = l[g] * alpha + p;
                m[g] = m_new;
                acc[g][0] *= alpha;
                acc[g][1] *= alpha;
                acc[g][2] *= alpha;
                acc[g][3] *= alpha;
                p_w[g] = p;
            }

            float vf0, vf1, vf2, vf3;
            if constexpr (MODE == 0u) {
                const u16 *vp = static_cast<const u16 *>(v_data) + row * 128ull + lane * 4u;
                const U32x2 pv = *reinterpret_cast<const U32x2 *>(vp);
                vf0 = half_value(static_cast<u16>(pv.x));
                vf1 = half_value(static_cast<u16>(pv.x >> 16));
                vf2 = half_value(static_cast<u16>(pv.y));
                vf3 = half_value(static_cast<u16>(pv.y >> 16));
            } else if constexpr (MODE == 1u) {
                const float vs = half_value(v_s[row * 4ull + grp]);
                const u8 *vp = static_cast<const u8 *>(v_data) + row * 128ull + lane * 4u;
                const u32 pv = *reinterpret_cast<const u32 *>(vp);
                vf0 = static_cast<float>(static_cast<signed char>(pv)) * vs;
                vf1 = static_cast<float>(static_cast<signed char>(pv >> 8)) * vs;
                vf2 = static_cast<float>(static_cast<signed char>(pv >> 16)) * vs;
                vf3 = static_cast<float>(static_cast<signed char>(pv >> 24)) * vs;
            } else {
                const float vs = half_value(v_s[row * 4ull + grp]);
                const u8 *vp = static_cast<const u8 *>(v_data) + row * 64ull + grp * 16u + sub * 2u;
                const u16 pv = *reinterpret_cast<const u16 *>(vp);
                vf0 = static_cast<float>(static_cast<int>(pv & 0x0fu) - 8) * vs;
                vf1 = static_cast<float>(static_cast<int>((pv >> 8) & 0x0fu) - 8) * vs;
                vf2 = static_cast<float>(static_cast<int>((pv >> 4) & 0x0fu) - 8) * vs;
                vf3 = static_cast<float>(static_cast<int>((pv >> 12) & 0x0fu) - 8) * vs;
            }

            #pragma unroll
            for (u32 g = 0u; g < G_HEADS; ++g) {
                const float p = p_w[g];
                acc[g][0] += p * vf0;
                acc[g][1] += p * vf1;
                acc[g][2] += p * vf2;
                acc[g][3] += p * vf3;
            }
        }
    }

    const u32 p_stride = 130u; // 128 + 2
    #pragma unroll
    for (u32 g = 0u; g < G_HEADS; ++g) {
        if (lane == 0u) {
            s_m[warp] = m[g];
            s_l[warp] = l[g];
        }
        s_acc[warp][d_lo + 0u] = acc[g][0];
        s_acc[warp][d_lo + 1u] = acc[g][1];
        s_acc[warp][d_hi + 0u] = acc[g][2];
        s_acc[warp][d_hi + 1u] = acc[g][3];
        barrier();

        if (tid < 128u) {
            float gm = negative_infinity();
            for (u32 w = 0u; w < 8u; ++w) {
                if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
            }
            float gl = 0.0f;
            float gacc = 0.0f;
            for (u32 w = 0u; w < 8u; ++w) {
                if (s_l[w] > 0.0f) {
                    const float fac = exponential(s_m[w] - gm);
                    gl += s_l[w] * fac;
                    gacc += s_acc[w][tid] * fac;
                }
            }
            if (direct_out) {
                float *dst = partials + static_cast<unsigned long long>(b * num_q + h0 + g) * 128ull;
                dst[tid] = gl > 0.0f ? (gacc / gl) : 0.0f;
            } else {
                float *dst = partials
                    + static_cast<unsigned long long>((b * num_q + h0 + g) * eff_splits + split)
                          * p_stride;
                dst[tid] = gacc;
                if (tid == 0u) {
                    dst[128u] = gm;
                    dst[129u] = gl;
                }
            }
        }
        barrier();
    }
}

KERNEL void paged_attn_decode_f16_gqa6_d128(const float *q, const u16 *k_arena,
                                            const u16 *v_arena, float *partials,
                                            const u32 *seq_lens, const u32 *block_tables,
                                            u32 max_blocks, u32 num_q, u32 num_kv,
                                            u32 window, u32 num_splits) {
    paged_decode_gqa_d128_impl<0u, 6u>(q, k_arena, nullptr, v_arena, nullptr, partials,
                                       seq_lens, block_tables, max_blocks, num_q, num_kv,
                                       window, num_splits);
}

KERNEL void paged_attn_decode_q8_gqa6_d128(const float *q, const u8 *k_q, const u16 *k_s,
                                           const u8 *v_q, const u16 *v_s, float *partials,
                                           const u32 *seq_lens, const u32 *block_tables,
                                           u32 max_blocks, u32 num_q, u32 num_kv,
                                           u32 window, u32 num_splits) {
    paged_decode_gqa_d128_impl<1u, 6u>(q, k_q, k_s, v_q, v_s, partials, seq_lens, block_tables,
                                       max_blocks, num_q, num_kv, window, num_splits);
}

KERNEL void paged_attn_decode_q4_gqa6_d128(const float *q, const u8 *k_q, const u16 *k_s,
                                           const u8 *v_q, const u16 *v_s, float *partials,
                                           const u32 *seq_lens, const u32 *block_tables,
                                           u32 max_blocks, u32 num_q, u32 num_kv,
                                           u32 window, u32 num_splits) {
    paged_decode_gqa_d128_impl<2u, 6u>(q, k_q, k_s, v_q, v_s, partials, seq_lens, block_tables,
                                       max_blocks, num_q, num_kv, window, num_splits);
}

KERNEL void paged_attn_decode_f16_gqa3_d128(const float *q, const u16 *k_arena,
                                            const u16 *v_arena, float *partials,
                                            const u32 *seq_lens, const u32 *block_tables,
                                            u32 max_blocks, u32 num_q, u32 num_kv,
                                            u32 window, u32 num_splits) {
    paged_decode_gqa_d128_impl<0u, 3u>(q, k_arena, nullptr, v_arena, nullptr, partials,
                                       seq_lens, block_tables, max_blocks, num_q, num_kv,
                                       window, num_splits);
}

KERNEL void paged_attn_decode_q8_gqa3_d128(const float *q, const u8 *k_q, const u16 *k_s,
                                           const u8 *v_q, const u16 *v_s, float *partials,
                                           const u32 *seq_lens, const u32 *block_tables,
                                           u32 max_blocks, u32 num_q, u32 num_kv,
                                           u32 window, u32 num_splits) {
    paged_decode_gqa_d128_impl<1u, 3u>(q, k_q, k_s, v_q, v_s, partials, seq_lens, block_tables,
                                       max_blocks, num_q, num_kv, window, num_splits);
}

KERNEL void paged_attn_decode_q4_gqa3_d128(const float *q, const u8 *k_q, const u16 *k_s,
                                           const u8 *v_q, const u16 *v_s, float *partials,
                                           const u32 *seq_lens, const u32 *block_tables,
                                           u32 max_blocks, u32 num_q, u32 num_kv,
                                           u32 window, u32 num_splits) {
    paged_decode_gqa_d128_impl<2u, 3u>(q, k_q, k_s, v_q, v_s, partials, seq_lens, block_tables,
                                       max_blocks, num_q, num_kv, window, num_splits);
}
