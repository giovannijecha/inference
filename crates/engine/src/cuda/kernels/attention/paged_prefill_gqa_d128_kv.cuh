// Shared swizzle, warp-quad reduction, and paged KV tile loader helpers for
// D = 128 GQA-shared FlashAttention-2 prefill (B = 16 paged F16/Q8_0/Q4_0).
#pragma once
#include "attention/paged_prefill_gqa.cuh"

DEVICE u32 d128_swiz_i8(u32 row, u32 c_u32) {
    return row * 32u + (c_u32 ^ ((row & 7u) << 2));
}

DEVICE u32 d128_swiz_f16(u32 row, u32 c_u32) {
    return row * 64u + (c_u32 ^ ((row & 7u) << 2));
}

// 32-way bank-conflict-free swizzle for transposed V[128][16] (u32 pairs along K=32).
// Mixing (d >> 3) preserves 0-conflict P*V reads (d_col = base + group, base % 8 == 0)
// while spreading load_v writes across 4x more banks.
DEVICE u32 d128_swiz_v32(u32 d, u32 tk) {
    const u32 sw = ((d & 3u) + ((d & 4u) >> 2) + ((d >> 3) & 3u)) & 3u;
    return d * 16u + (tk ^ (sw << 2));
}

DEVICE float exp2_fast(float x) {
    float out;
    asm("ex2.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

DEVICE float reduce_quad_max(float v) {
    float o;
    asm("shfl.sync.bfly.b32 %0, %1, 1, 31, -1;" : "=f"(o) : "f"(v));
    if (o > v) v = o;
    asm("shfl.sync.bfly.b32 %0, %1, 2, 31, -1;" : "=f"(o) : "f"(v));
    if (o > v) v = o;
    return v;
}

DEVICE float reduce_quad_sum(float v) {
    float o;
    asm("shfl.sync.bfly.b32 %0, %1, 1, 31, -1;" : "=f"(o) : "f"(v));
    v += o;
    asm("shfl.sync.bfly.b32 %0, %1, 2, 31, -1;" : "=f"(o) : "f"(v));
    return v + o;
}

template <u32 MODE, u32 N_THREADS>
DEVICE void load_k_32_d128(u32 *sh_k, float *sh_k_sc, const void *k_data, const u16 *k_s,
                           u32 p0, u32 p1, u32 tile_len, u32 kv_h, u32 num_kv, u32 tid) {
    if constexpr (MODE == 0u) {
        for (u32 idx = tid; idx < 1024u; idx += N_THREADS) {
            const u32 st = idx >> 5;
            const u32 c4 = idx & 31u;
            u32 w0 = 0u, w1 = 0u;
            if (st < tile_len) {
                const u32 p = (st < 16u) ? p0 : p1;
                const unsigned long long row =
                    (static_cast<unsigned long long>(p) * KV_BLOCK_TOKENS + (st & 15u))
                        * num_kv + kv_h;
                const U32x2 pk = *reinterpret_cast<const U32x2 *>(
                    static_cast<const u16 *>(k_data) + row * 128ull + c4 * 4u);
                w0 = pk.x;
                w1 = pk.y;
            }
            sh_k[d128_swiz_f16(st, c4 * 2u)] = w0;
            sh_k[d128_swiz_f16(st, c4 * 2u + 1u)] = w1;
        }
    } else {
        // Store sh_k_sc transposed as [grp][st] using warps 8..11 (balances load_k/load_v).
        const u32 sc_id = (N_THREADS >= 384u) ? (tid - 256u) : tid;
        if (sc_id < 128u) {
            const u32 st = sc_id >> 2;
            const u32 grp = sc_id & 3u;
            float sc = 0.0f;
            if (st < tile_len) {
                const u32 p = (st < 16u) ? p0 : p1;
                const unsigned long long row =
                    (static_cast<unsigned long long>(p) * KV_BLOCK_TOKENS + (st & 15u))
                        * num_kv + kv_h;
                sc = half_value(k_s[row * 4ull + grp]);
            }
            sh_k_sc[grp * 32u + st] = sc;
        }
        // Offset second pass to warps 4..7 so warps 0..3 / 4..7 / 8..11 share work evenly.
        const u32 k_start = (N_THREADS >= 384u) ? ((tid + 256u) % 384u) : tid;
        for (u32 idx = k_start; idx < 512u; idx += N_THREADS) {
            const u32 st = idx >> 4;
            const u32 c8 = idx & 15u;
            const u32 grp = c8 >> 2;
            const u32 sub = c8 & 3u;
            if constexpr (MODE == 1u) {
                u32 w0 = 0u, w1 = 0u;
                if (st < tile_len) {
                    const u32 p = (st < 16u) ? p0 : p1;
                    const unsigned long long row =
                        (static_cast<unsigned long long>(p) * KV_BLOCK_TOKENS + (st & 15u))
                            * num_kv + kv_h;
                    const U32x2 pk = *reinterpret_cast<const U32x2 *>(
                        static_cast<const u8 *>(k_data) + row * 128ull + c8 * 8u);
                    w0 = pk.x;
                    w1 = pk.y;
                }
                sh_k[d128_swiz_i8(st, c8 * 2u)] = w0;
                sh_k[d128_swiz_i8(st, c8 * 2u + 1u)] = w1;
            } else {
                u32 lo = 0u, hi = 0u;
                if (st < tile_len) {
                    const u32 p = (st < 16u) ? p0 : p1;
                    const unsigned long long row =
                        (static_cast<unsigned long long>(p) * KV_BLOCK_TOKENS + (st & 15u))
                            * num_kv + kv_h;
                    const u32 pk = *reinterpret_cast<const u32 *>(
                        static_cast<const u8 *>(k_data) + row * 64ull + grp * 16u + sub * 4u);
                    lo = pack_i8x4(static_cast<int>(pk & 0x0fu) - 8,
                                   static_cast<int>((pk >> 8) & 0x0fu) - 8,
                                   static_cast<int>((pk >> 16) & 0x0fu) - 8,
                                   static_cast<int>((pk >> 24) & 0x0fu) - 8);
                    hi = pack_i8x4(static_cast<int>((pk >> 4) & 0x0fu) - 8,
                                   static_cast<int>((pk >> 12) & 0x0fu) - 8,
                                   static_cast<int>((pk >> 20) & 0x0fu) - 8,
                                   static_cast<int>((pk >> 28) & 0x0fu) - 8);
                }
                sh_k[d128_swiz_i8(st, grp * 8u + sub)] = lo;
                sh_k[d128_swiz_i8(st, grp * 8u + 4u + sub)] = hi;
            }
        }
    }
}

template <u32 MODE, u32 N_THREADS>
DEVICE void load_v_32_transposed_d128(u32 *sh_v, const void *v_data, const u16 *v_s,
                                      u32 p0, u32 p1, u32 tile_len,
                                      u32 kv_h, u32 num_kv, u32 tid) {
    if constexpr (MODE == 0u) {
        const u16 *vp = static_cast<const u16 *>(v_data);
        for (u32 idx = tid; idx < 512u; idx += N_THREADS) {
            const u32 tk = idx >> 5;
            const u32 c4 = idx & 31u;
            const u32 t0 = tk * 2u;
            const u32 t1 = t0 + 1u;
            const u32 pp = (t0 < 16u) ? p0 : p1;
            const unsigned long long r0 =
                (static_cast<unsigned long long>(pp) * KV_BLOCK_TOKENS + (t0 & 15u)) * num_kv + kv_h;
            const unsigned long long r1 =
                (static_cast<unsigned long long>(pp) * KV_BLOCK_TOKENS + (t1 & 15u)) * num_kv + kv_h;
            const U32x2 a = (t0 < tile_len) ? *reinterpret_cast<const U32x2 *>(vp + r0 * 128ull + c4 * 4u) : U32x2{0u, 0u};
            const U32x2 b = (t1 < tile_len) ? *reinterpret_cast<const U32x2 *>(vp + r1 * 128ull + c4 * 4u) : U32x2{0u, 0u};
            const u32 d0 = c4 * 4u;
            sh_v[d128_swiz_v32(d0 + 0u, tk)] = (a.x & 0xffffu) | ((b.x & 0xffffu) << 16);
            sh_v[d128_swiz_v32(d0 + 1u, tk)] = (a.x >> 16) | (b.x & 0xffff0000u);
            sh_v[d128_swiz_v32(d0 + 2u, tk)] = (a.y & 0xffffu) | ((b.y & 0xffffu) << 16);
            sh_v[d128_swiz_v32(d0 + 3u, tk)] = (a.y >> 16) | (b.y & 0xffff0000u);
        }
    } else if constexpr (MODE == 1u) {
        const u8 *vp = static_cast<const u8 *>(v_data);
        for (u32 idx = tid; idx < 512u; idx += N_THREADS) {
            const u32 tk = idx >> 5;
            const u32 c4 = idx & 31u;
            const u32 grp = c4 >> 3;
            const u32 t0 = tk * 2u;
            const u32 t1 = t0 + 1u;
            const u32 pp = (t0 < 16u) ? p0 : p1;
            const unsigned long long r0 =
                (static_cast<unsigned long long>(pp) * KV_BLOCK_TOKENS + (t0 & 15u)) * num_kv + kv_h;
            const unsigned long long r1 =
                (static_cast<unsigned long long>(pp) * KV_BLOCK_TOKENS + (t1 & 15u)) * num_kv + kv_h;
            const bool ok0 = t0 < tile_len;
            const bool ok1 = t1 < tile_len;
            const float s0 = ok0 ? half_value(v_s[r0 * 4ull + grp]) : 0.0f;
            const float s1 = ok1 ? half_value(v_s[r1 * 4ull + grp]) : 0.0f;
            const u32 a = ok0 ? *reinterpret_cast<const u32 *>(vp + r0 * 128ull + c4 * 4u) : 0u;
            const u32 b = ok1 ? *reinterpret_cast<const u32 *>(vp + r1 * 128ull + c4 * 4u) : 0u;
            const u32 d0 = c4 * 4u;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                const float fa = static_cast<float>(static_cast<signed char>(a >> (j * 8u))) * s0;
                const float fb = static_cast<float>(static_cast<signed char>(b >> (j * 8u))) * s1;
                sh_v[d128_swiz_v32(d0 + j, tk)] = pack_f16x2(fa, fb);
            }
        }
    } else {
        const u8 *vp = static_cast<const u8 *>(v_data);
        for (u32 idx = tid; idx < 256u; idx += N_THREADS) {
            const u32 tk = idx >> 4;
            const u32 c8 = idx & 15u;
            const u32 grp = c8 >> 2;
            const u32 sub = c8 & 3u;
            const u32 t0 = tk * 2u;
            const u32 t1 = t0 + 1u;
            const u32 pp = (t0 < 16u) ? p0 : p1;
            const unsigned long long r0 =
                (static_cast<unsigned long long>(pp) * KV_BLOCK_TOKENS + (t0 & 15u)) * num_kv + kv_h;
            const unsigned long long r1 =
                (static_cast<unsigned long long>(pp) * KV_BLOCK_TOKENS + (t1 & 15u)) * num_kv + kv_h;
            const bool ok0 = t0 < tile_len;
            const bool ok1 = t1 < tile_len;
            const float s0 = ok0 ? half_value(v_s[r0 * 4ull + grp]) : 0.0f;
            const float s1 = ok1 ? half_value(v_s[r1 * 4ull + grp]) : 0.0f;
            const u32 a = ok0 ? *reinterpret_cast<const u32 *>(vp + r0 * 64ull + grp * 16u + sub * 4u) : 0u;
            const u32 b = ok1 ? *reinterpret_cast<const u32 *>(vp + r1 * 64ull + grp * 16u + sub * 4u) : 0u;
            const u32 d_lo = grp * 32u + sub * 4u;
            const u32 d_hi = d_lo + 16u;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                const float la = ok0 ? static_cast<float>(static_cast<int>((a >> (j * 8u)) & 0x0fu) - 8) * s0 : 0.0f;
                const float lb = ok1 ? static_cast<float>(static_cast<int>((b >> (j * 8u)) & 0x0fu) - 8) * s1 : 0.0f;
                sh_v[d128_swiz_v32(d_lo + j, tk)] = pack_f16x2(la, lb);
                const float ha = ok0 ? static_cast<float>(static_cast<int>((a >> (j * 8u + 4u)) & 0x0fu) - 8) * s0 : 0.0f;
                const float hb = ok1 ? static_cast<float>(static_cast<int>((b >> (j * 8u + 4u)) & 0x0fu) - 8) * s1 : 0.0f;
                sh_v[d128_swiz_v32(d_hi + j, tk)] = pack_f16x2(ha, hb);
            }
        }
    }
}

DEVICE u32 mul_f16x2(u32 a, u32 b) {
    u32 out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

// Paired P*V tile accumulator: accumulates directly into F16x2 oA/oB registers
// (0 cvt.f32.f16, 0 F32 FMA, half the register footprint) while interleaving
// two independent N=8 D-tiles to hide MMA pipeline latency.
DEVICE void pv_accum_pair_d128(u32 oA[2], u32 oB[2],
                               const u32 pa0[4], const u32 pa1[4],
                               const u32 *sh_v, u32 dA, u32 dB, u32 part) {
    u32 bA0[2] = {sh_v[d128_swiz_v32(dA, part)], sh_v[d128_swiz_v32(dA, part + 4u)]};
    u32 bB0[2] = {sh_v[d128_swiz_v32(dB, part)], sh_v[d128_swiz_v32(dB, part + 4u)]};
    mma_f16_m16n8k16_f16acc(oA, pa0, bA0);
    mma_f16_m16n8k16_f16acc(oB, pa0, bB0);
    u32 bA1[2] = {sh_v[d128_swiz_v32(dA, 8u + part)], sh_v[d128_swiz_v32(dA, 12u + part)]};
    u32 bB1[2] = {sh_v[d128_swiz_v32(dB, 8u + part)], sh_v[d128_swiz_v32(dB, 12u + part)]};
    mma_f16_m16n8k16_f16acc(oA, pa1, bA1);
    mma_f16_m16n8k16_f16acc(oB, pa1, bB1);
}
