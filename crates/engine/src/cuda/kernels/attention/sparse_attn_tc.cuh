// Bit-exact F32 GQA-4 selected-row causal gated GQA over paged Q4_0 KV (`head_dim == 256`).
// One CTA per `(q_group_of_4, query_token)` dequantizes each selected Q4_0 K and V vector ONCE
// and shares it across 4 query heads sharing the same KV head (4x less KV bandwidth and 4x less
// Q4_0 dequantization than per-head attention, ZERO local-memory register spills), using the
// exact same 8-warp `idx += 8` online-softmax summation order as `paged_sparse_attn_q4` (0-ULP!).
// Grid: [num_q / 4, count, 1], Block: [256, 1, 1] (8 warps).
#pragma once
#include "attention/kv_q4.cuh"
#include "attention/sparse_attn.cuh"

KERNEL void paged_sparse_attn_q4_gqa4(const float *q, const float *gate,
                                      const u8 *k_q, const u16 *k_s,
                                      const u8 *v_q, const u16 *v_s,
                                      float *out, const u32 *block_table,
                                      const u32 *selected_blocks, const u32 *selected_counts,
                                      u32 start_pos, u32 top_blocks, u32 compress_ratio,
                                      u32 num_q, u32 num_kv, u32 has_gate) {
    SHARED float sh_q[4][256];
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 q_grp = block_x();
    const u32 t = block_y();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 h_base = q_grp * 4u;
    const u32 kv_h = h_base / (num_q / num_kv);
    const float scale = 1.0f / root(256.0f);

    const u32 q_pos = start_pos + t;
    const u32 complete_blocks = (q_pos + 1u) / compress_ratio;
    const u32 tail_start = complete_blocks * compress_ratio;
    const u32 tail_len = (q_pos + 1u) - tail_start;
    const u32 n_sel = selected_counts[t];
    const u32 total_tokens = n_sel * compress_ratio + tail_len;
    const u32 *sel = selected_blocks + static_cast<unsigned long long>(t) * top_blocks;

    // 1. Load Q[4 heads x 256] in exact F32 into shared memory (256 F32x4 loads -> 1/thread).
    {
        const u32 r = tid >> 6;
        const u32 c4 = tid & 63u;
        const F32x4 qv = *reinterpret_cast<const F32x4 *>(
            q + static_cast<unsigned long long>(t * num_q + h_base + r) * 256u + c4 * 4u);
        sh_q[r][c4 * 4u + 0u] = qv[0];
        sh_q[r][c4 * 4u + 1u] = qv[1];
        sh_q[r][c4 * 4u + 2u] = qv[2];
        sh_q[r][c4 * 4u + 3u] = qv[3];
    }
    barrier();

    float m0 = negative_infinity(), m1 = negative_infinity();
    float m2 = negative_infinity(), m3 = negative_infinity();
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float a0[8] = {}, a1[8] = {}, a2[8] = {}, a3[8] = {};

    // 2. Each of the 8 warps strides `idx += 8` (identical to `paged_sparse_attn_q4`),
    // reusing each dequantized K and V vector across all 4 query heads in registers.
    for (u32 idx = warp; idx < total_tokens; idx += 8u) {
        const u32 pos = sparse_logical_pos(sel, n_sel, compress_ratio, tail_start, idx);
        const unsigned long long slot =
            static_cast<unsigned long long>(block_table[pos >> 4]) * KV_BLOCK_TOKENS + (pos & 15u);
        const unsigned long long q_base = (slot * num_kv + kv_h) * 128u;
        const unsigned long long s_base = (slot * num_kv + kv_h) * 8u;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8u; ++r) {
            const float kv = dequant_q4_lane(k_q + q_base + r * 16u, k_s[s_base + r], lane);
            const u32 col = r * 32u + lane;
            d0 += sh_q[0][col] * kv;
            d1 += sh_q[1][col] * kv;
            d2 += sh_q[2][col] * kv;
            d3 += sh_q[3][col] * kv;
        }
        d0 = warp_sum(d0) * scale;
        d1 = warp_sum(d1) * scale;
        d2 = warp_sum(d2) * scale;
        d3 = warp_sum(d3) * scale;

        const float mn0 = d0 > m0 ? d0 : m0;
        const float al0 = l0 == 0.0f ? 0.0f : exponential(m0 - mn0);
        const float p0 = exponential(d0 - mn0);
        l0 = l0 * al0 + p0; m0 = mn0;

        const float mn1 = d1 > m1 ? d1 : m1;
        const float al1 = l1 == 0.0f ? 0.0f : exponential(m1 - mn1);
        const float p1 = exponential(d1 - mn1);
        l1 = l1 * al1 + p1; m1 = mn1;

        const float mn2 = d2 > m2 ? d2 : m2;
        const float al2 = l2 == 0.0f ? 0.0f : exponential(m2 - mn2);
        const float p2 = exponential(d2 - mn2);
        l2 = l2 * al2 + p2; m2 = mn2;

        const float mn3 = d3 > m3 ? d3 : m3;
        const float al3 = l3 == 0.0f ? 0.0f : exponential(m3 - mn3);
        const float p3 = exponential(d3 - mn3);
        l3 = l3 * al3 + p3; m3 = mn3;

        // Explicit fma.rn.f32(a, al, p*vv) matches paged_sparse_attn_q4 contraction across all 4 heads.
        #pragma unroll
        for (u32 r = 0; r < 8u; ++r) {
            const float vv = dequant_q4_lane(v_q + q_base + r * 16u, v_s[s_base + r], lane);
            const float pv0 = p0 * vv;
            const float pv1 = p1 * vv;
            const float pv2 = p2 * vv;
            const float pv3 = p3 * vv;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a0[r]) : "f"(a0[r]), "f"(al0), "f"(pv0));
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a1[r]) : "f"(a1[r]), "f"(al1), "f"(pv1));
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a2[r]) : "f"(a2[r]), "f"(al2), "f"(pv2));
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a3[r]) : "f"(a3[r]), "f"(al3), "f"(pv3));
        }
    }

    // 3. Merge 8 warp online-softmax accumulators head-by-head and apply optional sigmoid gate.
    const float ms[4] = {m0, m1, m2, m3};
    const float ls[4] = {l0, l1, l2, l3};
    #pragma unroll
    for (u32 h = 0; h < 4u; ++h) {
        if (lane == 0) {
            s_m[warp] = ms[h];
            s_l[warp] = ls[h];
        }
        const float *ah = (h == 0u) ? a0 : (h == 1u ? a1 : (h == 2u ? a2 : a3));
        #pragma unroll
        for (u32 r = 0; r < 8u; ++r) {
            s_acc[warp][r * 32u + lane] = ah[r];
        }
        barrier();

        const unsigned long long q_off =
            static_cast<unsigned long long>(t * num_q + h_base + h) * 256u;
        float gm = negative_infinity();
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        float y = gl > 0.0f ? (gacc / gl) : 0.0f;
        if (has_gate) y *= sigmoid(gate[q_off + tid]);
        out[q_off + tid] = y;
        barrier();
    }
}

// Split-K GQA-4 partial pass over paged Q4_0 KV (`head_dim == 256`, `count = 1..=4`).
// Reuses each dequantized Q4_0 K and V vector across 4 query heads (4x less KV DRAM
// traffic) while splitting selected tokens across `splits` CTAs for full SM occupancy.
// Grid: [num_q / 4, splits, count], Block: [256, 1, 1] (8 warps).
KERNEL void paged_sparse_attn_q4_gqa4_partial(
    const float *q, const u8 *k_q, const u16 *k_s, const u8 *v_q, const u16 *v_s,
    float *partials, const u32 *block_table,
    const u32 *selected_blocks, const u32 *selected_counts,
    u32 start_pos, u32 top_blocks, u32 compress_ratio,
    u32 num_q, u32 num_kv, u32 splits) {
    SHARED float sh_q[4][256];
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 q_grp = block_x();
    const u32 split = block_y();
    const u32 t = block_z();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 h_base = q_grp * 4u;
    const u32 kv_h = h_base / (num_q / num_kv);
    const float scale = 1.0f / root(256.0f);

    const u32 q_pos = start_pos + t;
    const u32 complete_blocks = (q_pos + 1u) / compress_ratio;
    const u32 tail_start = complete_blocks * compress_ratio;
    const u32 tail_len = (q_pos + 1u) - tail_start;
    const u32 n_sel = selected_counts[t];
    const u32 total_tokens = n_sel * compress_ratio + tail_len;
    const u32 chunk = (total_tokens + splits - 1u) / splits;
    const u32 idx_start = split * chunk;
    const u32 idx_end = idx_start + chunk < total_tokens ? idx_start + chunk : total_tokens;
    const u32 stride = 258u;

    if (idx_start >= idx_end) {
        if (tid < 4u) {
            const unsigned long long row_h = static_cast<unsigned long long>(t) * num_q + h_base + tid;
            float *dst = partials + (row_h * splits + split) * stride;
            dst[0] = negative_infinity();
            dst[1] = 0.0f;
        }
        return;
    }

    const u32 *sel = selected_blocks + static_cast<unsigned long long>(t) * top_blocks;
    {
        const u32 r = tid >> 6;
        const u32 c4 = tid & 63u;
        const F32x4 qv = *reinterpret_cast<const F32x4 *>(
            q + static_cast<unsigned long long>(t * num_q + h_base + r) * 256u + c4 * 4u);
        sh_q[r][c4 * 4u + 0u] = qv[0];
        sh_q[r][c4 * 4u + 1u] = qv[1];
        sh_q[r][c4 * 4u + 2u] = qv[2];
        sh_q[r][c4 * 4u + 3u] = qv[3];
    }
    barrier();

    float m0 = negative_infinity(), m1 = negative_infinity();
    float m2 = negative_infinity(), m3 = negative_infinity();
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float a0[8] = {}, a1[8] = {}, a2[8] = {}, a3[8] = {};

    for (u32 idx = idx_start + warp; idx < idx_end; idx += 8u) {
        const u32 pos = sparse_logical_pos(sel, n_sel, compress_ratio, tail_start, idx);
        const unsigned long long slot =
            static_cast<unsigned long long>(block_table[pos >> 4]) * KV_BLOCK_TOKENS + (pos & 15u);
        const unsigned long long q_base = (slot * num_kv + kv_h) * 128u;
        const unsigned long long s_base = (slot * num_kv + kv_h) * 8u;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8u; ++r) {
            const float kv = dequant_q4_lane(k_q + q_base + r * 16u, k_s[s_base + r], lane);
            const u32 col = r * 32u + lane;
            d0 += sh_q[0][col] * kv;
            d1 += sh_q[1][col] * kv;
            d2 += sh_q[2][col] * kv;
            d3 += sh_q[3][col] * kv;
        }
        d0 = warp_sum(d0) * scale;
        d1 = warp_sum(d1) * scale;
        d2 = warp_sum(d2) * scale;
        d3 = warp_sum(d3) * scale;

        const float mn0 = d0 > m0 ? d0 : m0;
        const float al0 = l0 == 0.0f ? 0.0f : exponential(m0 - mn0);
        const float p0 = exponential(d0 - mn0);
        l0 = l0 * al0 + p0; m0 = mn0;

        const float mn1 = d1 > m1 ? d1 : m1;
        const float al1 = l1 == 0.0f ? 0.0f : exponential(m1 - mn1);
        const float p1 = exponential(d1 - mn1);
        l1 = l1 * al1 + p1; m1 = mn1;

        const float mn2 = d2 > m2 ? d2 : m2;
        const float al2 = l2 == 0.0f ? 0.0f : exponential(m2 - mn2);
        const float p2 = exponential(d2 - mn2);
        l2 = l2 * al2 + p2; m2 = mn2;

        const float mn3 = d3 > m3 ? d3 : m3;
        const float al3 = l3 == 0.0f ? 0.0f : exponential(m3 - mn3);
        const float p3 = exponential(d3 - mn3);
        l3 = l3 * al3 + p3; m3 = mn3;

        #pragma unroll
        for (u32 r = 0; r < 8u; ++r) {
            const float vv = dequant_q4_lane(v_q + q_base + r * 16u, v_s[s_base + r], lane);
            const float pv0 = p0 * vv;
            const float pv1 = p1 * vv;
            const float pv2 = p2 * vv;
            const float pv3 = p3 * vv;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a0[r]) : "f"(a0[r]), "f"(al0), "f"(pv0));
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a1[r]) : "f"(a1[r]), "f"(al1), "f"(pv1));
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a2[r]) : "f"(a2[r]), "f"(al2), "f"(pv2));
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(a3[r]) : "f"(a3[r]), "f"(al3), "f"(pv3));
        }
    }

    const float ms[4] = {m0, m1, m2, m3};
    const float ls[4] = {l0, l1, l2, l3};
    #pragma unroll
    for (u32 h = 0; h < 4u; ++h) {
        if (lane == 0) {
            s_m[warp] = ms[h];
            s_l[warp] = ls[h];
        }
        const float *ah = (h == 0u) ? a0 : (h == 1u ? a1 : (h == 2u ? a2 : a3));
        #pragma unroll
        for (u32 r = 0; r < 8u; ++r) {
            s_acc[warp][r * 32u + lane] = ah[r];
        }
        barrier();

        float gm = negative_infinity();
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        const unsigned long long row_h = static_cast<unsigned long long>(t) * num_q + h_base + h;
        float *dst = partials + (row_h * splits + split) * stride;
        if (tid == 0) {
            dst[0] = gm;
            dst[1] = gl;
        }
        dst[2u + tid] = gacc;
        barrier();
    }
}

// Scatter `count` block-table entries on device: `block_table[orig_ids[i]] = i`.
// Grid: [ceil(count / 256), 1, 1], Block: [256, 1, 1].
KERNEL void scatter_block_table(u32 *block_table, const u32 *orig_ids, u32 count) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i < count) {
        block_table[orig_ids[i]] = i;
    }
}
