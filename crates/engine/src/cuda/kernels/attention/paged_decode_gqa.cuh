// GQA-shared (4 query heads per CTA) dynamic split-KV FlashDecoding over
// B = 16 paged Q8_0 and Q4_0 KV caches (head_dim = 256).
// Eliminates 4x redundant DRAM KV reads across GQA query heads and scales
// split-KV parallelism proportionally to sequence length (up to 64 splits).
// Grid: [num_q / 4, batch, num_splits], Block: [256, 1, 1] (8 warps).
#pragma once
#include "attention/kv_q4.cuh"

struct alignas(8) U32x2 {
    u32 x;
    u32 y;
};

template <bool IS_Q4>
DEVICE void paged_decode_gqa4_d256_impl(const float *q, const u8 *k_q, const u16 *k_s,
                                        const u8 *v_q, const u16 *v_s,
                                        float *partials, const u32 *seq_lens,
                                        const u32 *block_tables, u32 max_blocks,
                                        u32 num_q, u32 num_kv, u32 window, u32 num_splits) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 h0 = block_x() * 4u;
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
    const u32 blks_per_split = (n_blks + num_splits - 1u) / num_splits;
    const u32 sb = first_blk + split * blks_per_split;
    const u32 se = (sb + blks_per_split < last_blk) ? (sb + blks_per_split) : last_blk;

    const u32 kv_h = h0 / (num_q / num_kv);
    const u32 *bt = block_tables + static_cast<unsigned long long>(b) * max_blocks;
    const float scale = 0.0625f; // 1 / sqrt(256)

    // Lane-to-dimension mapping:
    // Q8_0: 8 contiguous dims [lane*8 .. lane*8 + 7], all inside group `grp = lane >> 2`.
    // Q4_0: 4 low-nibble dims [grp*32 + sub*4 + 0..3] and 4 high-nibble dims [+16..+19].
    const u32 grp = lane >> 2;
    const u32 sub = lane & 3u;
    const u32 d_lo = IS_Q4 ? (grp * 32u + sub * 4u) : (lane * 8u);
    const u32 d_hi = IS_Q4 ? (d_lo + 16u) : (d_lo + 4u);

    float q_reg[4][8];
    float acc[4][8];
    float m[4];
    float l[4];
    #pragma unroll
    for (u32 g = 0; g < 4u; ++g) {
        const unsigned long long q_off =
            static_cast<unsigned long long>(b * num_q + h0 + g) * 256ull;
        q_reg[g][0] = q[q_off + d_lo + 0u] * scale;
        q_reg[g][1] = q[q_off + d_lo + 1u] * scale;
        q_reg[g][2] = q[q_off + d_lo + 2u] * scale;
        q_reg[g][3] = q[q_off + d_lo + 3u] * scale;
        q_reg[g][4] = q[q_off + d_hi + 0u] * scale;
        q_reg[g][5] = q[q_off + d_hi + 1u] * scale;
        q_reg[g][6] = q[q_off + d_hi + 2u] * scale;
        q_reg[g][7] = q[q_off + d_hi + 3u] * scale;
        #pragma unroll
        for (u32 r = 0; r < 8u; ++r) acc[g][r] = 0.0f;
        m[g] = negative_infinity();
        l[g] = 0.0f;
    }

    for (u32 blk = sb; blk < se; ++blk) {
        const unsigned long long phys_base =
            static_cast<unsigned long long>(bt[blk]) * KV_BLOCK_TOKENS;
        const u32 tok_blk = blk * KV_BLOCK_TOKENS;
        #pragma unroll
        for (u32 half_blk = 0; half_blk < 2u; ++half_blk) {
            const u32 t_in_blk = half_blk * 8u + warp;
            const u32 s = tok_blk + t_in_blk;
            if (s < first || s >= total_len) continue;
            const unsigned long long row = (phys_base + t_in_blk) * num_kv + kv_h;
            const float ks = half_value(k_s[row * 8ull + grp]);
            float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
            if constexpr (!IS_Q4) {
                const U32x2 pk =
                    *reinterpret_cast<const U32x2 *>(k_q + row * 256ull + lane * 8u);
                kf0 = static_cast<float>(static_cast<signed char>(pk.x)) * ks;
                kf1 = static_cast<float>(static_cast<signed char>(pk.x >> 8)) * ks;
                kf2 = static_cast<float>(static_cast<signed char>(pk.x >> 16)) * ks;
                kf3 = static_cast<float>(static_cast<signed char>(pk.x >> 24)) * ks;
                kf4 = static_cast<float>(static_cast<signed char>(pk.y)) * ks;
                kf5 = static_cast<float>(static_cast<signed char>(pk.y >> 8)) * ks;
                kf6 = static_cast<float>(static_cast<signed char>(pk.y >> 16)) * ks;
                kf7 = static_cast<float>(static_cast<signed char>(pk.y >> 24)) * ks;
            } else {
                const u32 pk =
                    *reinterpret_cast<const u32 *>(k_q + row * 128ull + grp * 16u + sub * 4u);
                kf0 = static_cast<float>(static_cast<int>(pk & 0x0fu) - 8) * ks;
                kf1 = static_cast<float>(static_cast<int>((pk >> 8) & 0x0fu) - 8) * ks;
                kf2 = static_cast<float>(static_cast<int>((pk >> 16) & 0x0fu) - 8) * ks;
                kf3 = static_cast<float>(static_cast<int>((pk >> 24) & 0x0fu) - 8) * ks;
                kf4 = static_cast<float>(static_cast<int>((pk >> 4) & 0x0fu) - 8) * ks;
                kf5 = static_cast<float>(static_cast<int>((pk >> 12) & 0x0fu) - 8) * ks;
                kf6 = static_cast<float>(static_cast<int>((pk >> 20) & 0x0fu) - 8) * ks;
                kf7 = static_cast<float>(static_cast<int>((pk >> 28) & 0x0fu) - 8) * ks;
            }

            float p_w[4];
            float alpha_w[4];
            #pragma unroll
            for (u32 g = 0; g < 4u; ++g) {
                float d = q_reg[g][0] * kf0 + q_reg[g][1] * kf1
                        + q_reg[g][2] * kf2 + q_reg[g][3] * kf3
                        + q_reg[g][4] * kf4 + q_reg[g][5] * kf5
                        + q_reg[g][6] * kf6 + q_reg[g][7] * kf7;
                d = warp_sum(d);
                const float m_new = (d > m[g]) ? d : m[g];
                const float a = (l[g] == 0.0f) ? 0.0f : exponential(m[g] - m_new);
                const float pw = exponential(d - m_new);
                l[g] = l[g] * a + pw;
                m[g] = m_new;
                alpha_w[g] = a;
                p_w[g] = pw;
            }

            const float vs = half_value(v_s[row * 8ull + grp]);
            float vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7;
            if constexpr (!IS_Q4) {
                const U32x2 pv =
                    *reinterpret_cast<const U32x2 *>(v_q + row * 256ull + lane * 8u);
                vf0 = static_cast<float>(static_cast<signed char>(pv.x)) * vs;
                vf1 = static_cast<float>(static_cast<signed char>(pv.x >> 8)) * vs;
                vf2 = static_cast<float>(static_cast<signed char>(pv.x >> 16)) * vs;
                vf3 = static_cast<float>(static_cast<signed char>(pv.x >> 24)) * vs;
                vf4 = static_cast<float>(static_cast<signed char>(pv.y)) * vs;
                vf5 = static_cast<float>(static_cast<signed char>(pv.y >> 8)) * vs;
                vf6 = static_cast<float>(static_cast<signed char>(pv.y >> 16)) * vs;
                vf7 = static_cast<float>(static_cast<signed char>(pv.y >> 24)) * vs;
            } else {
                const u32 pv =
                    *reinterpret_cast<const u32 *>(v_q + row * 128ull + grp * 16u + sub * 4u);
                vf0 = static_cast<float>(static_cast<int>(pv & 0x0fu) - 8) * vs;
                vf1 = static_cast<float>(static_cast<int>((pv >> 8) & 0x0fu) - 8) * vs;
                vf2 = static_cast<float>(static_cast<int>((pv >> 16) & 0x0fu) - 8) * vs;
                vf3 = static_cast<float>(static_cast<int>((pv >> 24) & 0x0fu) - 8) * vs;
                vf4 = static_cast<float>(static_cast<int>((pv >> 4) & 0x0fu) - 8) * vs;
                vf5 = static_cast<float>(static_cast<int>((pv >> 12) & 0x0fu) - 8) * vs;
                vf6 = static_cast<float>(static_cast<int>((pv >> 20) & 0x0fu) - 8) * vs;
                vf7 = static_cast<float>(static_cast<int>((pv >> 28) & 0x0fu) - 8) * vs;
            }

            #pragma unroll
            for (u32 g = 0; g < 4u; ++g) {
                const float a = alpha_w[g];
                const float pw = p_w[g];
                acc[g][0] = acc[g][0] * a + pw * vf0;
                acc[g][1] = acc[g][1] * a + pw * vf1;
                acc[g][2] = acc[g][2] * a + pw * vf2;
                acc[g][3] = acc[g][3] * a + pw * vf3;
                acc[g][4] = acc[g][4] * a + pw * vf4;
                acc[g][5] = acc[g][5] * a + pw * vf5;
                acc[g][6] = acc[g][6] * a + pw * vf6;
                acc[g][7] = acc[g][7] * a + pw * vf7;
            }
        }
    }

    // Reduce the 8 warps per query head sequentially, reusing 8 KiB shared memory.
    const u32 p_stride = 258u;
    #pragma unroll
    for (u32 g = 0; g < 4u; ++g) {
        if (lane == 0u) {
            s_m[warp] = m[g];
            s_l[warp] = l[g];
        }
        s_acc[warp][d_lo + 0u] = acc[g][0];
        s_acc[warp][d_lo + 1u] = acc[g][1];
        s_acc[warp][d_lo + 2u] = acc[g][2];
        s_acc[warp][d_lo + 3u] = acc[g][3];
        s_acc[warp][d_hi + 0u] = acc[g][4];
        s_acc[warp][d_hi + 1u] = acc[g][5];
        s_acc[warp][d_hi + 2u] = acc[g][6];
        s_acc[warp][d_hi + 3u] = acc[g][7];
        barrier();

        float *dst = partials
            + static_cast<unsigned long long>((b * num_q + h0 + g) * num_splits + split)
                * p_stride;
        float gm = negative_infinity();
        #pragma unroll
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        #pragma unroll
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        dst[tid] = gacc;
        if (tid == 0u) {
            dst[256] = gm;
            dst[257] = gl;
        }
        barrier();
    }
}

KERNEL void paged_attn_decode_q8_gqa4_d256(const float *q, const u8 *k_q, const u16 *k_s,
                                           const u8 *v_q, const u16 *v_s,
                                           float *partials, const u32 *seq_lens,
                                           const u32 *block_tables, u32 max_blocks,
                                           u32 num_q, u32 num_kv, u32 window, u32 num_splits) {
    paged_decode_gqa4_d256_impl<false>(q, k_q, k_s, v_q, v_s, partials, seq_lens, block_tables,
                                       max_blocks, num_q, num_kv, window, num_splits);
}

KERNEL void paged_attn_decode_q4_gqa4_d256(const float *q, const u8 *k_q, const u16 *k_s,
                                           const u8 *v_q, const u16 *v_s,
                                           float *partials, const u32 *seq_lens,
                                           const u32 *block_tables, u32 max_blocks,
                                           u32 num_q, u32 num_kv, u32 window, u32 num_splits) {
    paged_decode_gqa4_d256_impl<true>(q, k_q, k_s, v_q, v_s, partials, seq_lens, block_tables,
                                      max_blocks, num_q, num_kv, window, num_splits);
}

// Merge `num_splits` (1..=64) split-KV partitions per (head, seq) with optional output gate.
// Grid: [num_q, batch, 1], Block: [256, 1, 1].
KERNEL void paged_attn_decode_merge_splits(const float *partials, const float *gate,
                                           float *out, u32 num_q, u32 head_dim,
                                           u32 gate_mode, u32 num_splits) {
    const u32 h = block_x();
    const u32 b = block_y();
    const u32 d = thread_x();
    if (d >= head_dim) return;
    const u32 p_stride = head_dim + 2u;
    const float *base =
        partials + static_cast<unsigned long long>((b * num_q + h) * num_splits) * p_stride;
    float gm = negative_infinity();
    for (u32 s = 0; s < num_splits; ++s) {
        const float ls = base[s * p_stride + head_dim + 1u];
        const float ms = base[s * p_stride + head_dim];
        if (ls > 0.0f && ms > gm) gm = ms;
    }
    float gl = 0.0f;
    float gacc = 0.0f;
    for (u32 s = 0; s < num_splits; ++s) {
        const float ls = base[s * p_stride + head_dim + 1u];
        if (ls > 0.0f) {
            const float ms = base[s * p_stride + head_dim];
            const float fac = exponential(ms - gm);
            gl += ls * fac;
            gacc += base[s * p_stride + d] * fac;
        }
    }
    float y = gl > 0.0f ? (gacc / gl) : 0.0f;
    const unsigned long long out_off = static_cast<unsigned long long>(b * num_q + h) * head_dim;
    if (gate_mode == 1u) {
        y *= sigmoid(gate[static_cast<unsigned long long>(b) * num_q + h]);
    } else if (gate_mode == 2u) {
        y *= sigmoid(gate[out_off + d]);
    }
    out[out_off + d] = y;
}
