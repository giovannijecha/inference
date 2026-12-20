// High-occupancy 16-warp GQA-4 Tensor-Core FlashAttention-2 paged prefill
// (64Q = 4 GQA heads x 16 tokens, 64K = 4 paged blocks, D = 256, zero-spill).
// - 16 warps (512 threads/CTA): 4 GQA heads x 4 warps/head -> each warp owns
//   16 K-cols (2 N=8 tiles, 2x Q SMEM reuse) in INT8 Q*K^T and 64 D-cols
//   (o0..o7 = 32 floats -> 0 local spill, 16 warps/SM).
// - 44.75 KiB static SMEM: sh_s_p[64][64] (u16) is transformed in-place by
//   disjoint per-warp softmax (64 cols = 2/lane, 1 warp_max + 1 warp_sum/row).
// - P*V runs 4 full-rate F16-acc MMAs across the 64 K-tokens before folding
//   into F32 o0..o7 (halving F16->F32 unpacks and alpha rescalings).
// Grid: [num_q / 4, ceil(count / 16), 1], Block: [512, 1, 1] (16 warps).
#pragma once
#include "attention/paged_prefill_tc.cuh"
#include "attention/paged_decode_gqa.cuh"

DEVICE void mma_f16_m16n8k16_f16acc(u32 d[2], const u32 a[4], const u32 b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

DEVICE u32 gqa_swiz_i8(u32 row, u32 c_u32) {
    return row * 64u + (c_u32 ^ ((row & 7u) << 2));
}

DEVICE u32 gqa_swiz_v32(u32 col, u32 tk) {
    return (col >> 1) * 32u + ((((col & 1u) << 4) | tk) ^ (((col >> 1) & 7u) << 2));
}

DEVICE int q8_round_i8(float v) {
    int q = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

template <bool IS_Q4>
DEVICE void load_k_64_i8_512t(u32 *sh_k_i8, float *sh_k_sc, const u8 *k_q, const u16 *k_s,
                              const u32 phys[4], u32 tile_len,
                              u32 kv_h, u32 num_kv, u32 tid) {
    // 64 tokens x 8 group scales = 512 scales -> 1 per thread!
    {
        const u32 st = tid >> 3;   // 0..63
        const u32 grp = tid & 7u;  // 0..7
        float sc = 0.0f;
        if (st < tile_len) {
            const u32 p = phys[st >> 4];
            const unsigned long long row =
                (static_cast<unsigned long long>(p) * KV_BLOCK_TOKENS + (st & 15u))
                    * num_kv + kv_h;
            sc = half_value(k_s[row * 8ull + grp]);
        }
        sh_k_sc[st * 8u + grp] = sc;
    }
    // 64 tokens x 32 eight-dim chunks = 2048 chunks across 512 threads (4 each).
    #pragma nounroll
    for (u32 iter = 0; iter < 4u; ++iter) {
        const u32 idx = tid + iter * 512u;
        const u32 st = idx >> 5;   // 0..63
        const u32 c8 = idx & 31u;  // 0..31
        const u32 grp = c8 >> 2;   // 0..7
        const u32 sub = c8 & 3u;   // 0..3
        if constexpr (!IS_Q4) {
            u32 w0 = 0u, w1 = 0u;
            if (st < tile_len) {
                const u32 p = phys[st >> 4];
                const unsigned long long row =
                    (static_cast<unsigned long long>(p) * KV_BLOCK_TOKENS + (st & 15u))
                        * num_kv + kv_h;
                const U32x2 pk = *reinterpret_cast<const U32x2 *>(k_q + row * 256ull + c8 * 8u);
                w0 = pk.x;
                w1 = pk.y;
            }
            sh_k_i8[gqa_swiz_i8(st, c8 * 2u)] = w0;
            sh_k_i8[gqa_swiz_i8(st, c8 * 2u + 1u)] = w1;
        } else {
            u32 lo = 0u, hi = 0u;
            if (st < tile_len) {
                const u32 p = phys[st >> 4];
                const unsigned long long row =
                    (static_cast<unsigned long long>(p) * KV_BLOCK_TOKENS + (st & 15u))
                        * num_kv + kv_h;
                const u32 pk =
                    *reinterpret_cast<const u32 *>(k_q + row * 128ull + grp * 16u + sub * 4u);
                lo = pack_i8x4(static_cast<int>(pk & 0x0fu) - 8,
                               static_cast<int>((pk >> 8) & 0x0fu) - 8,
                               static_cast<int>((pk >> 16) & 0x0fu) - 8,
                               static_cast<int>((pk >> 24) & 0x0fu) - 8);
                hi = pack_i8x4(static_cast<int>((pk >> 4) & 0x0fu) - 8,
                               static_cast<int>((pk >> 12) & 0x0fu) - 8,
                               static_cast<int>((pk >> 20) & 0x0fu) - 8,
                               static_cast<int>((pk >> 28) & 0x0fu) - 8);
            }
            sh_k_i8[gqa_swiz_i8(st, grp * 8u + sub)] = lo;
            sh_k_i8[gqa_swiz_i8(st, grp * 8u + 4u + sub)] = hi;
        }
    }
}

template <bool IS_Q4>
DEVICE void load_v_32_transposed_512t(u32 *sh_kv, const u8 *v_q, const u16 *v_s,
                                      u32 phys0, u32 phys1, u32 tile_len,
                                      u32 kv_h, u32 num_kv, u32 tid) {
    const u32 tk = tid >> 5;   // 0..15
    const u32 c8 = tid & 31u;  // 0..31
    const u32 grp = c8 >> 2;   // 0..7
    const u32 sub = c8 & 3u;   // 0..3
    const u32 t0 = tk * 2u;
    const u32 t1 = t0 + 1u;
    const u32 phys = (t0 < 16u) ? phys0 : phys1;
    const unsigned long long r0 =
        (static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS + (t0 & 15u)) * num_kv + kv_h;
    const unsigned long long r1 =
        (static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS + (t1 & 15u)) * num_kv + kv_h;
    if constexpr (!IS_Q4) {
        const float sc0 = (t0 < tile_len) ? half_value(v_s[r0 * 8ull + grp]) : 0.0f;
        const float sc1 = (t1 < tile_len) ? half_value(v_s[r1 * 8ull + grp]) : 0.0f;
        const U32x2 p0 = (t0 < tile_len)
            ? *reinterpret_cast<const U32x2 *>(v_q + r0 * 256ull + c8 * 8u)
            : U32x2{0u, 0u};
        const U32x2 p1 = (t1 < tile_len)
            ? *reinterpret_cast<const U32x2 *>(v_q + r1 * 256ull + c8 * 8u)
            : U32x2{0u, 0u};
        const u32 col = c8 * 8u;
        sh_kv[gqa_swiz_v32(col + 0u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.x)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.x)) * sc1);
        sh_kv[gqa_swiz_v32(col + 1u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.x >> 8)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.x >> 8)) * sc1);
        sh_kv[gqa_swiz_v32(col + 2u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.x >> 16)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.x >> 16)) * sc1);
        sh_kv[gqa_swiz_v32(col + 3u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.x >> 24)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.x >> 24)) * sc1);
        sh_kv[gqa_swiz_v32(col + 4u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.y)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.y)) * sc1);
        sh_kv[gqa_swiz_v32(col + 5u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.y >> 8)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.y >> 8)) * sc1);
        sh_kv[gqa_swiz_v32(col + 6u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.y >> 16)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.y >> 16)) * sc1);
        sh_kv[gqa_swiz_v32(col + 7u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<signed char>(p0.y >> 24)) * sc0,
            static_cast<float>(static_cast<signed char>(p1.y >> 24)) * sc1);
    } else {
        const float sc0 = (t0 < tile_len) ? half_value(v_s[r0 * 8ull + grp]) : 0.0f;
        const float sc1 = (t1 < tile_len) ? half_value(v_s[r1 * 8ull + grp]) : 0.0f;
        const u32 p0 = (t0 < tile_len)
            ? *reinterpret_cast<const u32 *>(v_q + r0 * 128ull + grp * 16u + sub * 4u)
            : 0x88888888u;
        const u32 p1 = (t1 < tile_len)
            ? *reinterpret_cast<const u32 *>(v_q + r1 * 128ull + grp * 16u + sub * 4u)
            : 0x88888888u;
        const u32 c_lo = grp * 32u + sub * 4u;
        const u32 c_hi = c_lo + 16u;
        sh_kv[gqa_swiz_v32(c_lo + 0u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>(p0 & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>(p1 & 0x0fu) - 8) * sc1);
        sh_kv[gqa_swiz_v32(c_lo + 1u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>((p0 >> 8) & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>((p1 >> 8) & 0x0fu) - 8) * sc1);
        sh_kv[gqa_swiz_v32(c_lo + 2u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>((p0 >> 16) & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>((p1 >> 16) & 0x0fu) - 8) * sc1);
        sh_kv[gqa_swiz_v32(c_lo + 3u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>((p0 >> 24) & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>((p1 >> 24) & 0x0fu) - 8) * sc1);
        sh_kv[gqa_swiz_v32(c_hi + 0u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>((p0 >> 4) & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>((p1 >> 4) & 0x0fu) - 8) * sc1);
        sh_kv[gqa_swiz_v32(c_hi + 1u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>((p0 >> 12) & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>((p1 >> 12) & 0x0fu) - 8) * sc1);
        sh_kv[gqa_swiz_v32(c_hi + 2u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>((p0 >> 20) & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>((p1 >> 20) & 0x0fu) - 8) * sc1);
        sh_kv[gqa_swiz_v32(c_hi + 3u, tk)] = pack_f16x2(
            static_cast<float>(static_cast<int>((p0 >> 28) & 0x0fu) - 8) * sc0,
            static_cast<float>(static_cast<int>((p1 >> 28) & 0x0fu) - 8) * sc1);
    }
}

template <bool IS_Q4>
DEVICE void paged_prefill_gqa4_d256_impl(const float *q, const float *gate,
                                         const u8 *k_q, const u16 *k_s,
                                         const u8 *v_q, const u16 *v_s,
                                         float *out, const u32 *block_table,
                                         u32 start_pos, u32 count,
                                         u32 num_q, u32 num_kv,
                                         u32 window, u32 gate_mode) {
    SHARED u32 sh_q_i8[64 * 64];     // 16,384 B (4 GQA heads x 16 tokens x 256 i8)
    SHARED float sh_q_sc[64][8];     //  2,048 B (per-32-dim scales * 1/16)
    SHARED u32 sh_kv[64 * 64 + 512]; // 18,432 B (K_i8[16K] + K_sc[2K]; reused as V^T_f16[16K])
    SHARED u16 sh_sp[64][64];        //  8,192 B (F16 S transformed in-place to F16 P)
    SHARED float sh_m[64];           //    256 B
    SHARED float sh_l[64];           //    256 B
    SHARED float sh_alpha[64];       //    256 B (Total 45,824 B = 44.75 KiB < 48 KiB!)

    const u32 h0 = block_x() * 4u;
    const u32 cta_t_base = block_y() * 16u;
    if (cta_t_base >= count) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;       // 0..15
    const u32 lane = tid & 31u;
    const u32 g_idx = warp >> 2;     // 0..3 (GQA head)
    const u32 sub_w = warp & 3u;     // 0..3 (16 K-cols in Q*K^T; 64 D-cols in P*V)
    const u32 group = lane >> 2;     // 0..7
    const u32 part = lane & 3u;      // 0..3
    const u32 h = h0 + g_idx;
    const u32 kv_h = h0 / (num_q / num_kv);

    const u32 cta_last_t = (cta_t_base + 15u < count) ? (cta_t_base + 15u) : (count - 1u);
    const u32 max_pos = start_pos + cta_last_t;
    const u32 min_pos = start_pos + cta_t_base;
    const u32 s_first =
        (window > 0u && min_pos + 1u > window) ? ((min_pos + 1u - window) & ~63u) : 0u;
    const float scale = 0.0625f;

    // 1. Quantize 64 Q rows x 8 groups (= 512 groups) via 128 four-thread sub-groups (4 iters).
    const u32 sg = tid >> 2;
    const u32 within = tid & 3u;
    for (u32 iter = 0; iter < 4u; ++iter) {
        const u32 item = iter * 128u + sg;
        const u32 r = item >> 3;
        const u32 grp = item & 7u;
        const u32 t = cta_t_base + (r & 15u);
        F32x4 lo = {0.0f, 0.0f, 0.0f, 0.0f};
        F32x4 hi = {0.0f, 0.0f, 0.0f, 0.0f};
        float amax = 0.0f;
        if (t < count) {
            const float *qp =
                q + static_cast<unsigned long long>(t * num_q + h0 + (r >> 4)) * 256ull
                  + grp * 32u;
            lo = *reinterpret_cast<const F32x4 *>(qp + within * 4u);
            hi = *reinterpret_cast<const F32x4 *>(qp + 16u + within * 4u);
            #pragma unroll
            for (u32 k = 0; k < 4u; ++k) {
                const float a0 = lo[k] < 0.0f ? -lo[k] : lo[k];
                const float a1 = hi[k] < 0.0f ? -hi[k] : hi[k];
                if (a0 > amax) amax = a0;
                if (a1 > amax) amax = a1;
            }
        }
        const float o1 = shuffle_xor(amax, 1u);
        if (o1 > amax) amax = o1;
        const float o2 = shuffle_xor(amax, 2u);
        if (o2 > amax) amax = o2;
        const float qsc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        sh_q_i8[gqa_swiz_i8(r, grp * 8u + within)] = pack_i8x4(
            q8_round_i8(lo[0] * inv), q8_round_i8(lo[1] * inv),
            q8_round_i8(lo[2] * inv), q8_round_i8(lo[3] * inv));
        sh_q_i8[gqa_swiz_i8(r, grp * 8u + 4u + within)] = pack_i8x4(
            q8_round_i8(hi[0] * inv), q8_round_i8(hi[1] * inv),
            q8_round_i8(hi[2] * inv), q8_round_i8(hi[3] * inv));
        if (within == 0u) sh_q_sc[r][grp] = qsc * scale;
    }
    if (tid < 64u) {
        sh_m[tid] = negative_infinity();
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 0.0f;
    }
    barrier();

    const u32 q_row_lo = g_idx * 16u + group;
    const u32 q_row_hi = q_row_lo + 8u;
    const u32 n_base = sub_w * 16u;
    const u32 d_base = sub_w * 64u;
    float *sh_k_sc = reinterpret_cast<float *>(sh_kv + 64u * 64u);

    float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
    float o4[4] = {}, o5[4] = {}, o6[4] = {}, o7[4] = {};

    for (u32 s0 = s_first; s0 <= max_pos; s0 += 64u) {
        const u32 tile_len = (max_pos + 1u - s0) < 64u ? (max_pos + 1u - s0) : 64u;
        const u32 blk0 = s0 >> 4;
        const u32 phys[4] = {
            block_table[blk0],
            (tile_len > 16u) ? block_table[blk0 + 1u] : block_table[blk0],
            (tile_len > 32u) ? block_table[blk0 + 2u] : block_table[blk0],
            (tile_len > 48u) ? block_table[blk0 + 3u] : block_table[blk0]
        };

        load_k_64_i8_512t<IS_Q4>(sh_kv, sh_k_sc, k_q, k_s, phys, tile_len, kv_h, num_kv, tid);
        barrier();

        // 2. INT8 Tensor-Core Q*K^T (2 N=8 tiles/warp = 16 K-cols, 2x Q SMEM reuse).
        float s0_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma nounroll
        for (u32 grp = 0; grp < 8u; ++grp) {
            const u32 c0 = grp * 8u + part;
            const u32 c1 = c0 + 4u;
            const u32 qa[4] = {
                sh_q_i8[gqa_swiz_i8(q_row_lo, c0)], sh_q_i8[gqa_swiz_i8(q_row_hi, c0)],
                sh_q_i8[gqa_swiz_i8(q_row_lo, c1)], sh_q_i8[gqa_swiz_i8(q_row_hi, c1)]
            };
            const u32 kb0[2] = {
                sh_kv[gqa_swiz_i8(n_base + group, c0)],
                sh_kv[gqa_swiz_i8(n_base + group, c1)]
            };
            const u32 kb1[2] = {
                sh_kv[gqa_swiz_i8(n_base + 8u + group, c0)],
                sh_kv[gqa_swiz_i8(n_base + 8u + group, c1)]
            };
            int d0[4], d1[4];
            mma_s8_m16n8k32(d0, qa, kb0);
            mma_s8_m16n8k32(d1, qa, kb1);
            const float qs_lo = sh_q_sc[q_row_lo][grp];
            const float qs_hi = sh_q_sc[q_row_hi][grp];
            const float k00 = sh_k_sc[(n_base + part * 2u) * 8u + grp];
            const float k01 = sh_k_sc[(n_base + part * 2u + 1u) * 8u + grp];
            const float k10 = sh_k_sc[(n_base + 8u + part * 2u) * 8u + grp];
            const float k11 = sh_k_sc[(n_base + 8u + part * 2u + 1u) * 8u + grp];
            s0_a[0] += static_cast<float>(d0[0]) * (qs_lo * k00);
            s0_a[1] += static_cast<float>(d0[1]) * (qs_lo * k01);
            s0_a[2] += static_cast<float>(d0[2]) * (qs_hi * k00);
            s0_a[3] += static_cast<float>(d0[3]) * (qs_hi * k01);
            s1_a[0] += static_cast<float>(d1[0]) * (qs_lo * k10);
            s1_a[1] += static_cast<float>(d1[1]) * (qs_lo * k11);
            s1_a[2] += static_cast<float>(d1[2]) * (qs_hi * k10);
            s1_a[3] += static_cast<float>(d1[3]) * (qs_hi * k11);
        }
        *reinterpret_cast<u32 *>(&sh_sp[q_row_lo][n_base + part * 2u]) = pack_f16x2(s0_a[0], s0_a[1]);
        *reinterpret_cast<u32 *>(&sh_sp[q_row_hi][n_base + part * 2u]) = pack_f16x2(s0_a[2], s0_a[3]);
        *reinterpret_cast<u32 *>(&sh_sp[q_row_lo][n_base + 8u + part * 2u]) = pack_f16x2(s1_a[0], s1_a[1]);
        *reinterpret_cast<u32 *>(&sh_sp[q_row_hi][n_base + 8u + part * 2u]) = pack_f16x2(s1_a[2], s1_a[3]);
        barrier();

        // 3. Online softmax over 64 rows x 64 K-cols in-place (16 warps x 4 rows, 2 cols/lane)
        //    + load first half V[0..31] into sh_kv before barrier.
        #pragma nounroll
        for (u32 ri = 0; ri < 4u; ++ri) {
            const u32 row = warp * 4u + ri;
            const u32 t = cta_t_base + (row & 15u);
            const u32 q_pos = start_pos + t;
            const u32 s_lo = s0 + lane;
            const u32 s_hi = s0 + lane + 32u;
            const bool a_lo = (t < count) && (lane < tile_len) && (s_lo <= q_pos)
                && (window == 0u || s_lo + window > q_pos);
            const bool a_hi = (t < count) && (lane + 32u < tile_len) && (s_hi <= q_pos)
                && (window == 0u || s_hi + window > q_pos);
            const float v_lo = a_lo ? half_value(sh_sp[row][lane]) : negative_infinity();
            const float v_hi = a_hi ? half_value(sh_sp[row][lane + 32u]) : negative_infinity();
            const float row_max = warp_max_f32(v_lo > v_hi ? v_lo : v_hi);
            const float m_old = sh_m[row];
            const float m_new = row_max > m_old ? row_max : m_old;
            const bool valid_m = m_new > -1.0e30f;
            const float alpha = (valid_m && m_old > -1.0e30f) ? exponential(m_old - m_new) : 0.0f;
            const float p_lo = (a_lo && valid_m) ? exponential(v_lo - m_new) : 0.0f;
            const float p_hi = (a_hi && valid_m) ? exponential(v_hi - m_new) : 0.0f;
            const float p_sum = warp_sum(p_lo + p_hi);
            sh_sp[row][lane] = f32_to_f16(p_lo);
            sh_sp[row][lane + 32u] = f32_to_f16(p_hi);
            if (lane == 0u) {
                sh_alpha[row] = alpha;
                sh_m[row] = m_new;
                sh_l[row] = sh_l[row] * alpha + p_sum;
            }
        }
        load_v_32_transposed_512t<IS_Q4>(
            sh_kv, v_q, v_s, phys[0], phys[1], tile_len < 32u ? tile_len : 32u, kv_h, num_kv, tid);
        barrier();

        // 4. Rescale O once per 64 K-tokens, then run V[0..31] and V[32..63] in F16 MMA.
        const float a0 = sh_alpha[q_row_lo];
        const float a1 = sh_alpha[q_row_hi];
        if (a0 != 1.0f || a1 != 1.0f) {
            auto scale_o = [&](float acc[4]) {
                acc[0] *= a0; acc[1] *= a0; acc[2] *= a1; acc[3] *= a1;
            };
            scale_o(o0); scale_o(o1); scale_o(o2); scale_o(o3);
            scale_o(o4); scale_o(o5); scale_o(o6); scale_o(o7);
        }
        auto pv_half = [&](u32 k_off) {
            const u32 pf0[4] = {
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_lo][k_off + part * 2u]),
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_hi][k_off + part * 2u]),
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_lo][k_off + part * 2u + 8u]),
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_hi][k_off + part * 2u + 8u])
            };
            const u32 pf1[4] = {
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_lo][k_off + 16u + part * 2u]),
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_hi][k_off + 16u + part * 2u]),
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_lo][k_off + 16u + part * 2u + 8u]),
                *reinterpret_cast<const u32 *>(&sh_sp[q_row_hi][k_off + 16u + part * 2u + 8u])
            };
            auto mma_col = [&](float acc[4], u32 ni) {
                const u32 col = d_base + ni * 8u + group;
                u32 d_f16[2] = {0u, 0u};
                const u32 vf0[2] = {sh_kv[gqa_swiz_v32(col, part)], sh_kv[gqa_swiz_v32(col, part + 4u)]};
                mma_f16_m16n8k16_f16acc(d_f16, pf0, vf0);
                const u32 vf1[2] = {
                    sh_kv[gqa_swiz_v32(col, part + 8u)],
                    sh_kv[gqa_swiz_v32(col, part + 12u)]
                };
                mma_f16_m16n8k16_f16acc(d_f16, pf1, vf1);
                acc[0] += half_value(static_cast<u16>(d_f16[0] & 0xffffu));
                acc[1] += half_value(static_cast<u16>(d_f16[0] >> 16));
                acc[2] += half_value(static_cast<u16>(d_f16[1] & 0xffffu));
                acc[3] += half_value(static_cast<u16>(d_f16[1] >> 16));
            };
            mma_col(o0, 0u); mma_col(o1, 1u); mma_col(o2, 2u); mma_col(o3, 3u);
            mma_col(o4, 4u); mma_col(o5, 5u); mma_col(o6, 6u); mma_col(o7, 7u);
        };
        pv_half(0u);
        if (tile_len > 32u) {
            barrier();
            load_v_32_transposed_512t<IS_Q4>(
                sh_kv, v_q, v_s, phys[2], phys[3], tile_len - 32u, kv_h, num_kv, tid);
            barrier();
            pv_half(32u);
        }
        barrier();
    }

    // 5. Normalize and store O[16 x 64] with optional output gate.
    const u32 t0 = cta_t_base + group;
    const u32 t1 = t0 + 8u;
    float inv_l0 = sh_l[q_row_lo] > 0.0f ? (1.0f / sh_l[q_row_lo]) : 0.0f;
    float inv_l1 = sh_l[q_row_hi] > 0.0f ? (1.0f / sh_l[q_row_hi]) : 0.0f;
    if (gate_mode == 1u) {
        if (t0 < count) inv_l0 *= sigmoid(gate[static_cast<unsigned long long>(t0) * num_q + h]);
        if (t1 < count) inv_l1 *= sigmoid(gate[static_cast<unsigned long long>(t1) * num_q + h]);
    }
    const unsigned long long base0 = static_cast<unsigned long long>(t0 * num_q + h) * 256ull;
    const unsigned long long base1 = static_cast<unsigned long long>(t1 * num_q + h) * 256ull;
    auto store_o = [&](const float acc[4], u32 ni) {
        const u32 d0 = d_base + ni * 8u + part * 2u;
        if (t0 < count) {
            float y0 = acc[0] * inv_l0;
            float y1 = acc[1] * inv_l0;
            if (gate_mode == 2u) {
                y0 *= sigmoid(gate[base0 + d0]);
                y1 *= sigmoid(gate[base0 + d0 + 1u]);
            }
            out[base0 + d0] = y0;
            out[base0 + d0 + 1u] = y1;
        }
        if (t1 < count) {
            float y0 = acc[2] * inv_l1;
            float y1 = acc[3] * inv_l1;
            if (gate_mode == 2u) {
                y0 *= sigmoid(gate[base1 + d0]);
                y1 *= sigmoid(gate[base1 + d0 + 1u]);
            }
            out[base1 + d0] = y0;
            out[base1 + d0 + 1u] = y1;
        }
    };
    store_o(o0, 0u); store_o(o1, 1u); store_o(o2, 2u); store_o(o3, 3u);
    store_o(o4, 4u); store_o(o5, 5u); store_o(o6, 6u); store_o(o7, 7u);
}

__attribute__((launch_bounds(512, 1)))
KERNEL void paged_attn_prefill_q8_gqa4_d256(const float *q, const float *gate,
                                            const u8 *k_q, const u16 *k_s,
                                            const u8 *v_q, const u16 *v_s,
                                            float *out, const u32 *block_table,
                                            u32 start_pos, u32 count,
                                            u32 num_q, u32 num_kv,
                                            u32 window, u32 gate_mode) {
    paged_prefill_gqa4_d256_impl<false>(q, gate, k_q, k_s, v_q, v_s, out, block_table,
                                        start_pos, count, num_q, num_kv, window, gate_mode);
}

__attribute__((launch_bounds(512, 1)))
KERNEL void paged_attn_prefill_q4_gqa4_d256(const float *q, const float *gate,
                                            const u8 *k_q, const u16 *k_s,
                                            const u8 *v_q, const u16 *v_s,
                                            float *out, const u32 *block_table,
                                            u32 start_pos, u32 count,
                                            u32 num_q, u32 num_kv,
                                            u32 window, u32 gate_mode) {
    paged_prefill_gqa4_d256_impl<true>(q, gate, k_q, k_s, v_q, v_s, out, block_table,
                                       start_pos, count, num_q, num_kv, window, gate_mode);
}
