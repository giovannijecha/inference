// Tensor-Core GQA-3 D=128 causal paged prefill with ring wrap, relative bias,
// and per-head attention sinks across F16 (MODE=0), Q8_0 (MODE=1), Q4_0 (MODE=2).
#pragma once
#include "attention/paged_prefill_gqa_d128_kv.cuh"

// Tensor-Core GQA-3 D=128 causal paged prefill with ring wrap, relative bias,
// and per-head attention sinks.
// Grid: [ceil(count / 32), num_q / 3, 1], Block: [192, 1, 1] (6 warps).
template <u32 MODE>
DEVICE void rel_paged_prefill_gqa3_d128_impl(const float *q, const float *rel_q,
                                             const float *rel_bias, const float *sinks,
                                             const void *k_data, const u16 *k_s,
                                             const void *v_data, const u16 *v_s,
                                             float *out, const u32 *block_table,
                                             u32 start_pos, u32 count,
                                             u32 num_q, u32 num_kv,
                                             u32 d_rel, u32 rel_extent,
                                             u32 window, u32 ring_len) {
    static constexpr u32 Q_ROWS = 96u;
    static constexpr u32 N_WARPS = 6u;
    static constexpr u32 N_THREADS = 192u;
    static constexpr u32 Q_U32S = (MODE == 0u) ? (Q_ROWS * 64u) : (Q_ROWS * 32u);
    static constexpr u32 K_U32S = (MODE == 0u) ? 2048u : 1024u;

    SHARED u32 sh_q[Q_U32S];
    SHARED float sh_q_sc[(MODE == 0u) ? 1u : Q_ROWS];
    SHARED float sh_k_sc[(MODE == 0u) ? 1u : 128u];
    SHARED u32 sh_k[K_U32S];
    SHARED u32 sh_v[2048u];
    SHARED u32 sh_rq[Q_ROWS * 16u]; // packed F16x2, pre-scaled by log2(e)

    const u32 cta_t_base = block_x() * 32u;
    const u32 h0 = block_y() * 3u;
    if (cta_t_base >= count) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 gh = warp >> 1;
    const u32 q_half = warp & 1u;
    const u32 group = lane >> 2;
    const u32 part = lane & 3u;

    const u32 kv_h = h0 / (num_q / num_kv);
    const u32 cta_last_t = (cta_t_base + 31u < count) ? (cta_t_base + 31u) : (count - 1u);
    const u32 max_pos = start_pos + cta_last_t;
    const u32 min_pos = start_pos + cta_t_base;
    const u32 s_first =
        (window > 0u && min_pos + 1u > window) ? ((min_pos + 1u - window) & ~31u) : 0u;
    const float LOG2E = 1.4426950408889634f;
    const float scale_log2 = 0.12751742856168952f;

    if constexpr (MODE == 0u) {
        for (u32 idx = tid; idx < Q_ROWS * 32u; idx += N_THREADS) {
            const u32 qr = idx >> 5;
            const u32 c4 = idx & 31u;
            const u32 g = qr >> 5;
            const u32 t = cta_t_base + (qr & 31u);
            u32 w0 = 0u, w1 = 0u;
            if (t < count) {
                const float *qp =
                    q + static_cast<unsigned long long>(t * num_q + h0 + g) * 128ull + c4 * 4u;
                const F32x4 v = *reinterpret_cast<const F32x4 *>(qp);
                w0 = pack_f16x2(v[0] * scale_log2, v[1] * scale_log2);
                w1 = pack_f16x2(v[2] * scale_log2, v[3] * scale_log2);
            }
            sh_q[d128_swiz_f16(qr, c4 * 2u)] = w0;
            sh_q[d128_swiz_f16(qr, c4 * 2u + 1u)] = w1;
        }
    } else {
        for (u32 qr = warp; qr < Q_ROWS; qr += N_WARPS) {
            const u32 g = qr >> 5;
            const u32 t = cta_t_base + (qr & 31u);
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (t < count) {
                const float *qp =
                    q + static_cast<unsigned long long>(t * num_q + h0 + g) * 128ull;
                v0 = qp[lane]; v1 = qp[32u + lane]; v2 = qp[64u + lane]; v3 = qp[96u + lane];
            }
            float amax = v0 < 0.0f ? -v0 : v0;
            float a1 = v1 < 0.0f ? -v1 : v1; if (a1 > amax) amax = a1;
            float a2 = v2 < 0.0f ? -v2 : v2; if (a2 > amax) amax = a2;
            float a3 = v3 < 0.0f ? -v3 : v3; if (a3 > amax) amax = a3;
            #pragma unroll
            for (u32 sh = 16u; sh > 0u; sh >>= 1) {
                float o;
                asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=f"(o) : "f"(amax), "r"(sh));
                if (o > amax) amax = o;
            }
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            auto store_grp = [&](u32 grp, float val) {
                const u32 b0 = static_cast<u32>(q8_round_i8(val * inv) & 0xff);
                u32 b1, b2, b3;
                asm("shfl.sync.idx.b32 %0, %1, %2, 31, -1;" : "=r"(b1) : "r"(b0), "r"((lane & ~3u) + 1u));
                asm("shfl.sync.idx.b32 %0, %1, %2, 31, -1;" : "=r"(b2) : "r"(b0), "r"((lane & ~3u) + 2u));
                asm("shfl.sync.idx.b32 %0, %1, %2, 31, -1;" : "=r"(b3) : "r"(b0), "r"((lane & ~3u) + 3u));
                if ((lane & 3u) == 0u) {
                    sh_q[d128_swiz_i8(qr, grp * 8u + (lane >> 2))] =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            };
            store_grp(0u, v0); store_grp(1u, v1); store_grp(2u, v2); store_grp(3u, v3);
            if (lane == 0u) sh_q_sc[qr] = (amax / 127.0f) * scale_log2;
        }
    }

    // Pack rel_q * LOG2E into F16x2 shared memory once per CTA.
    for (u32 idx = tid; idx < Q_ROWS * 16u; idx += N_THREADS) {
        const u32 qr = idx >> 4;
        const u32 k2 = idx & 15u;
        const u32 g = qr >> 5;
        const u32 t = cta_t_base + (qr & 31u);
        u32 pk = 0u;
        if (t < count && k2 * 2u < d_rel) {
            const float *rp = rel_q + static_cast<unsigned long long>(t * num_q + h0 + g) * d_rel;
            const float r0 = rp[k2 * 2u] * LOG2E;
            const float r1 = (k2 * 2u + 1u < d_rel) ? (rp[k2 * 2u + 1u] * LOG2E) : 0.0f;
            pk = pack_f16x2(r0, r1);
        }
        sh_rq[idx] = pk;
    }

    const u32 t0 = cta_t_base + q_half * 16u + group;
    const u32 t1 = t0 + 8u;
    const u32 qr0 = gh * 32u + q_half * 16u + group;
    const u32 qr1 = qr0 + 8u;
    const u32 pos0 = start_pos + t0;
    const u32 pos1 = start_pos + t1;
    const bool ok_q0 = t0 < count;
    const bool ok_q1 = t1 < count;
    const u32 qf0 = (window > 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
    const u32 qf1 = (window > 0u && pos1 + 1u > window) ? (pos1 + 1u - window) : 0u;
    const bool cta_full = (cta_t_base + 32u) <= count;
    const u32 rel_pairs = (d_rel + 1u) >> 1;

    barrier();

    const float q0_sc = (MODE == 0u) ? 1.0f : sh_q_sc[qr0];
    const float q1_sc = (MODE == 0u) ? 1.0f : sh_q_sc[qr1];

    u32 o0[2]  = {0u, 0u}, o1[2]  = {0u, 0u}, o2[2]  = {0u, 0u}, o3[2]  = {0u, 0u};
    u32 o4[2]  = {0u, 0u}, o5[2]  = {0u, 0u}, o6[2]  = {0u, 0u}, o7[2]  = {0u, 0u};
    u32 o8[2]  = {0u, 0u}, o9[2]  = {0u, 0u}, o10[2] = {0u, 0u}, o11[2] = {0u, 0u};
    u32 o12[2] = {0u, 0u}, o13[2] = {0u, 0u}, o14[2] = {0u, 0u}, o15[2] = {0u, 0u};
    auto scale_o = [&](u32 idx, float s) {
        const u32 sh = pack_f16x2(s, s);
        o0[idx]  = mul_f16x2(o0[idx],  sh); o1[idx]  = mul_f16x2(o1[idx],  sh);
        o2[idx]  = mul_f16x2(o2[idx],  sh); o3[idx]  = mul_f16x2(o3[idx],  sh);
        o4[idx]  = mul_f16x2(o4[idx],  sh); o5[idx]  = mul_f16x2(o5[idx],  sh);
        o6[idx]  = mul_f16x2(o6[idx],  sh); o7[idx]  = mul_f16x2(o7[idx],  sh);
        o8[idx]  = mul_f16x2(o8[idx],  sh); o9[idx]  = mul_f16x2(o9[idx],  sh);
        o10[idx] = mul_f16x2(o10[idx], sh); o11[idx] = mul_f16x2(o11[idx], sh);
        o12[idx] = mul_f16x2(o12[idx], sh); o13[idx] = mul_f16x2(o13[idx], sh);
        o14[idx] = mul_f16x2(o14[idx], sh); o15[idx] = mul_f16x2(o15[idx], sh);
    };

    const u32 h = h0 + gh;
    float m0 = ok_q0 ? (sinks[static_cast<unsigned long long>(t0) * num_q + h] * LOG2E) : negative_infinity();
    float m1 = ok_q1 ? (sinks[static_cast<unsigned long long>(t1) * num_q + h] * LOG2E) : negative_infinity();
    float l0 = ok_q0 ? 1.0f : 0.0f;
    float l1 = ok_q1 ? 1.0f : 0.0f;

    auto rel_dot = [&](u32 qr, u32 dist) -> float {
        const float *rb = rel_bias + static_cast<unsigned long long>(dist) * d_rel;
        const u32 *rq = sh_rq + qr * 16u;
        float acc = 0.0f;
        for (u32 k2 = 0u; k2 < rel_pairs; ++k2) {
            const u32 pk = rq[k2];
            acc += half_value(static_cast<u16>(pk)) * rb[k2 * 2u];
            if (k2 * 2u + 1u < d_rel) {
                acc += half_value(static_cast<u16>(pk >> 16)) * rb[k2 * 2u + 1u];
            }
        }
        return acc;
    };

    for (u32 s0 = s_first; s0 <= max_pos; s0 += 32u) {
        const u32 tile_len = (max_pos + 1u - s0) < 32u ? (max_pos + 1u - s0) : 32u;
        const u32 lb0 = (ring_len > 0u ? (s0 % ring_len) : s0) >> 4;
        const u32 lb1 = (ring_len > 0u ? ((s0 + 16u) % ring_len) : (s0 + 16u)) >> 4;
        const u32 p0 = block_table[lb0];
        const u32 p1 = (tile_len > 16u) ? block_table[lb1] : p0;

        load_k_32_d128<MODE, N_THREADS>(sh_k, sh_k_sc, k_data, k_s, p0, p1, tile_len, kv_h, num_kv, tid);
        load_v_32_transposed_d128<MODE, N_THREADS>(sh_v, v_data, v_s, p0, p1, tile_len, kv_h, num_kv, tid);
        barrier();

        const bool interior = cta_full && (s0 + 31u <= min_pos)
            && (window == 0u || s0 + window > max_pos);

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s0_4 = 0.0f, s0_5 = 0.0f, s0_6 = 0.0f, s0_7 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        float s1_4 = 0.0f, s1_5 = 0.0f, s1_6 = 0.0f, s1_7 = 0.0f;

        if constexpr (MODE == 0u) {
            u32 h0a[2] = {0u, 0u}, h1a[2] = {0u, 0u}, h2a[2] = {0u, 0u}, h3a[2] = {0u, 0u};
            #pragma unroll 2
            for (u32 ks = 0u; ks < 8u; ++ks) {
                const u32 c0 = ks * 8u + part;
                const u32 c1 = c0 + 4u;
                const u32 a[4] = {
                    sh_q[d128_swiz_f16(qr0, c0)], sh_q[d128_swiz_f16(qr1, c0)],
                    sh_q[d128_swiz_f16(qr0, c1)], sh_q[d128_swiz_f16(qr1, c1)],
                };
                u32 b0[2] = {sh_k[d128_swiz_f16( 0u + group, c0)], sh_k[d128_swiz_f16( 0u + group, c1)]};
                u32 b1[2] = {sh_k[d128_swiz_f16( 8u + group, c0)], sh_k[d128_swiz_f16( 8u + group, c1)]};
                u32 b2[2] = {sh_k[d128_swiz_f16(16u + group, c0)], sh_k[d128_swiz_f16(16u + group, c1)]};
                u32 b3[2] = {sh_k[d128_swiz_f16(24u + group, c0)], sh_k[d128_swiz_f16(24u + group, c1)]};
                mma_f16_m16n8k16_f16acc(h0a, a, b0);
                mma_f16_m16n8k16_f16acc(h1a, a, b1);
                mma_f16_m16n8k16_f16acc(h2a, a, b2);
                mma_f16_m16n8k16_f16acc(h3a, a, b3);
            }
            s0_0 = half_value(static_cast<u16>(h0a[0])); s0_1 = half_value(static_cast<u16>(h0a[0] >> 16));
            s1_0 = half_value(static_cast<u16>(h0a[1])); s1_1 = half_value(static_cast<u16>(h0a[1] >> 16));
            s0_2 = half_value(static_cast<u16>(h1a[0])); s0_3 = half_value(static_cast<u16>(h1a[0] >> 16));
            s1_2 = half_value(static_cast<u16>(h1a[1])); s1_3 = half_value(static_cast<u16>(h1a[1] >> 16));
            s0_4 = half_value(static_cast<u16>(h2a[0])); s0_5 = half_value(static_cast<u16>(h2a[0] >> 16));
            s1_4 = half_value(static_cast<u16>(h2a[1])); s1_5 = half_value(static_cast<u16>(h2a[1] >> 16));
            s0_6 = half_value(static_cast<u16>(h3a[0])); s0_7 = half_value(static_cast<u16>(h3a[0] >> 16));
            s1_6 = half_value(static_cast<u16>(h3a[1])); s1_7 = half_value(static_cast<u16>(h3a[1] >> 16));
        } else {
            #pragma unroll
            for (u32 grp = 0u; grp < 4u; ++grp) {
                const u32 c0 = grp * 8u + part;
                const u32 c1 = c0 + 4u;
                const u32 a[4] = {
                    sh_q[d128_swiz_i8(qr0, c0)], sh_q[d128_swiz_i8(qr1, c0)],
                    sh_q[d128_swiz_i8(qr0, c1)], sh_q[d128_swiz_i8(qr1, c1)],
                };
                const float *ksc = sh_k_sc + grp * 32u + 2u * part;
                auto step_pair = [&](u32 ntA, u32 ntB,
                                     float &a0e, float &a0o, float &a1e, float &a1o,
                                     float &b0e, float &b0o, float &b1e, float &b1o) {
                    u32 kA[2] = {sh_k[d128_swiz_i8(ntA * 8u + group, c0)], sh_k[d128_swiz_i8(ntA * 8u + group, c1)]};
                    u32 kB[2] = {sh_k[d128_swiz_i8(ntB * 8u + group, c0)], sh_k[d128_swiz_i8(ntB * 8u + group, c1)]};
                    int idA[4] = {0, 0, 0, 0};
                    int idB[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(idA, a, kA);
                    mma_s8_m16n8k32(idB, a, kB);
                    const float ka0 = ksc[ntA * 8u], ka1 = ksc[ntA * 8u + 1u];
                    const float kb0 = ksc[ntB * 8u], kb1 = ksc[ntB * 8u + 1u];
                    a0e += static_cast<float>(idA[0]) * ka0; a0o += static_cast<float>(idA[1]) * ka1;
                    a1e += static_cast<float>(idA[2]) * ka0; a1o += static_cast<float>(idA[3]) * ka1;
                    b0e += static_cast<float>(idB[0]) * kb0; b0o += static_cast<float>(idB[1]) * kb1;
                    b1e += static_cast<float>(idB[2]) * kb0; b1o += static_cast<float>(idB[3]) * kb1;
                };
                step_pair(0u, 1u, s0_0, s0_1, s1_0, s1_1, s0_2, s0_3, s1_2, s1_3);
                step_pair(2u, 3u, s0_4, s0_5, s1_4, s1_5, s0_6, s0_7, s1_6, s1_7);
            }
            s0_0 *= q0_sc; s0_1 *= q0_sc; s0_2 *= q0_sc; s0_3 *= q0_sc;
            s0_4 *= q0_sc; s0_5 *= q0_sc; s0_6 *= q0_sc; s0_7 *= q0_sc;
            s1_0 *= q1_sc; s1_1 *= q1_sc; s1_2 *= q1_sc; s1_3 *= q1_sc;
            s1_4 *= q1_sc; s1_5 *= q1_sc; s1_6 *= q1_sc; s1_7 *= q1_sc;
        }

        if (rel_extent > 0u && min_pos < s0 + 31u + rel_extent) {
            auto add_rel = [&](u32 nt, float &r0e, float &r0o, float &r1e, float &r1o) {
                const u32 ce = nt * 8u + 2u * part;
                const u32 ge = s0 + ce;
                const u32 go = ge + 1u;
                if (ok_q0 && ge <= pos0 && (pos0 - ge) < rel_extent) r0e += rel_dot(qr0, pos0 - ge);
                if (ok_q0 && go <= pos0 && (pos0 - go) < rel_extent) r0o += rel_dot(qr0, pos0 - go);
                if (ok_q1 && ge <= pos1 && (pos1 - ge) < rel_extent) r1e += rel_dot(qr1, pos1 - ge);
                if (ok_q1 && go <= pos1 && (pos1 - go) < rel_extent) r1o += rel_dot(qr1, pos1 - go);
            };
            add_rel(0u, s0_0, s0_1, s1_0, s1_1);
            add_rel(1u, s0_2, s0_3, s1_2, s1_3);
            add_rel(2u, s0_4, s0_5, s1_4, s1_5);
            add_rel(3u, s0_6, s0_7, s1_6, s1_7);
        }

        if (!interior) {
            auto mask_nt = [&](u32 nt, float &r0e, float &r0o, float &r1e, float &r1o) {
                const u32 ce = nt * 8u + 2u * part;
                const u32 co = ce + 1u;
                const u32 ge = s0 + ce;
                const u32 go = s0 + co;
                if (!ok_q0 || ce >= tile_len || ge > pos0 || ge < qf0) r0e = negative_infinity();
                if (!ok_q0 || co >= tile_len || go > pos0 || go < qf0) r0o = negative_infinity();
                if (!ok_q1 || ce >= tile_len || ge > pos1 || ge < qf1) r1e = negative_infinity();
                if (!ok_q1 || co >= tile_len || go > pos1 || go < qf1) r1o = negative_infinity();
            };
            mask_nt(0u, s0_0, s0_1, s1_0, s1_1);
            mask_nt(1u, s0_2, s0_3, s1_2, s1_3);
            mask_nt(2u, s0_4, s0_5, s1_4, s1_5);
            mask_nt(3u, s0_6, s0_7, s1_6, s1_7);
        }

        float rm0 = s0_0 > s0_1 ? s0_0 : s0_1;
        if (s0_2 > rm0) rm0 = s0_2; if (s0_3 > rm0) rm0 = s0_3;
        if (s0_4 > rm0) rm0 = s0_4; if (s0_5 > rm0) rm0 = s0_5;
        if (s0_6 > rm0) rm0 = s0_6; if (s0_7 > rm0) rm0 = s0_7;
        rm0 = reduce_quad_max(rm0);

        float rm1 = s1_0 > s1_1 ? s1_0 : s1_1;
        if (s1_2 > rm1) rm1 = s1_2; if (s1_3 > rm1) rm1 = s1_3;
        if (s1_4 > rm1) rm1 = s1_4; if (s1_5 > rm1) rm1 = s1_5;
        if (s1_6 > rm1) rm1 = s1_6; if (s1_7 > rm1) rm1 = s1_7;
        rm1 = reduce_quad_max(rm1);

        const bool upd0 = rm0 > m0;
        const bool upd1 = rm1 > m1;
        const float mn0 = upd0 ? rm0 : m0;
        const float mn1 = upd1 ? rm1 : m1;

        auto ex = [&](float s, float m) {
            return interior ? exp2_fast(s - m) : (s > -1e30f ? exp2_fast(s - m) : 0.0f);
        };
        const float p0_0 = ex(s0_0, mn0), p0_1 = ex(s0_1, mn0);
        const float p0_2 = ex(s0_2, mn0), p0_3 = ex(s0_3, mn0);
        const float p0_4 = ex(s0_4, mn0), p0_5 = ex(s0_5, mn0);
        const float p0_6 = ex(s0_6, mn0), p0_7 = ex(s0_7, mn0);
        const float p1_0 = ex(s1_0, mn1), p1_1 = ex(s1_1, mn1);
        const float p1_2 = ex(s1_2, mn1), p1_3 = ex(s1_3, mn1);
        const float p1_4 = ex(s1_4, mn1), p1_5 = ex(s1_5, mn1);
        const float p1_6 = ex(s1_6, mn1), p1_7 = ex(s1_7, mn1);

        if (upd0) {
            const float al0 = (l0 == 0.0f) ? 0.0f : exp2_fast(m0 - rm0);
            m0 = rm0;
            l0 *= al0;
            if (al0 != 0.0f) scale_o(0u, al0);
        }
        l0 += reduce_quad_sum((p0_0 + p0_1) + (p0_2 + p0_3) + (p0_4 + p0_5) + (p0_6 + p0_7));
        if (upd1) {
            const float al1 = (l1 == 0.0f) ? 0.0f : exp2_fast(m1 - rm1);
            m1 = rm1;
            l1 *= al1;
            if (al1 != 0.0f) scale_o(1u, al1);
        }
        l1 += reduce_quad_sum((p1_0 + p1_1) + (p1_2 + p1_3) + (p1_4 + p1_5) + (p1_6 + p1_7));

        const u32 pa0[4] = {
            pack_f16x2(p0_0, p0_1), pack_f16x2(p1_0, p1_1),
            pack_f16x2(p0_2, p0_3), pack_f16x2(p1_2, p1_3),
        };
        const u32 pa1[4] = {
            pack_f16x2(p0_4, p0_5), pack_f16x2(p1_4, p1_5),
            pack_f16x2(p0_6, p0_7), pack_f16x2(p1_6, p1_7),
        };

        pv_accum_pair_d128(o0,  o1,  pa0, pa1, sh_v,   0u + group,   8u + group, part);
        pv_accum_pair_d128(o2,  o3,  pa0, pa1, sh_v,  16u + group,  24u + group, part);
        pv_accum_pair_d128(o4,  o5,  pa0, pa1, sh_v,  32u + group,  40u + group, part);
        pv_accum_pair_d128(o6,  o7,  pa0, pa1, sh_v,  48u + group,  56u + group, part);
        pv_accum_pair_d128(o8,  o9,  pa0, pa1, sh_v,  64u + group,  72u + group, part);
        pv_accum_pair_d128(o10, o11, pa0, pa1, sh_v,  80u + group,  88u + group, part);
        pv_accum_pair_d128(o12, o13, pa0, pa1, sh_v,  96u + group, 104u + group, part);
        pv_accum_pair_d128(o14, o15, pa0, pa1, sh_v, 112u + group, 120u + group, part);
        if (l0 > 256.0f) { l0 *= 0.00390625f; m0 += 8.0f; scale_o(0u, 0.00390625f); }
        if (l1 > 256.0f) { l1 *= 0.00390625f; m1 += 8.0f; scale_o(1u, 0.00390625f); }
        barrier();
    }

    const float inv0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    auto write_all = [&](bool ok, u32 t, float inv, u32 idx) {
        if (!ok) return;
        const unsigned long long off = static_cast<unsigned long long>(t * num_q + h) * 128ull;
        const u32 dp = 2u * part;
        auto wp = [&](u32 d0, u32 packed) {
            out[off + d0]      = half_value(static_cast<u16>(packed)) * inv;
            out[off + d0 + 1u] = half_value(static_cast<u16>(packed >> 16)) * inv;
        };
        wp(  0u + dp, o0[idx]);  wp(  8u + dp, o1[idx]);
        wp( 16u + dp, o2[idx]);  wp( 24u + dp, o3[idx]);
        wp( 32u + dp, o4[idx]);  wp( 40u + dp, o5[idx]);
        wp( 48u + dp, o6[idx]);  wp( 56u + dp, o7[idx]);
        wp( 64u + dp, o8[idx]);  wp( 72u + dp, o9[idx]);
        wp( 80u + dp, o10[idx]); wp( 88u + dp, o11[idx]);
        wp( 96u + dp, o12[idx]); wp(104u + dp, o13[idx]);
        wp(112u + dp, o14[idx]); wp(120u + dp, o15[idx]);
    };
    write_all(ok_q0, t0, inv0, 0u);
    write_all(ok_q1, t1, inv1, 1u);
}

KERNEL __attribute__((launch_bounds(192, 2)))
void rel_paged_prefill_f16_gqa3_d128(
    const float *q, const float *rel_q, const float *rel_bias, const float *sinks,
    const u16 *k_arena, const u16 *v_arena, float *out, const u32 *block_table,
    u32 start_pos, u32 count, u32 num_q, u32 num_kv, u32 d_rel, u32 rel_extent,
    u32 window, u32 ring_len) {
    rel_paged_prefill_gqa3_d128_impl<0u>(q, rel_q, rel_bias, sinks, k_arena, nullptr, v_arena, nullptr,
        out, block_table, start_pos, count, num_q, num_kv, d_rel, rel_extent, window, ring_len);
}

KERNEL __attribute__((launch_bounds(192, 2)))
void rel_paged_prefill_q8_gqa3_d128(
    const float *q, const float *rel_q, const float *rel_bias, const float *sinks,
    const u8 *k_q, const u16 *k_s, const u8 *v_q, const u16 *v_s,
    float *out, const u32 *block_table,
    u32 start_pos, u32 count, u32 num_q, u32 num_kv, u32 d_rel, u32 rel_extent,
    u32 window, u32 ring_len) {
    rel_paged_prefill_gqa3_d128_impl<1u>(q, rel_q, rel_bias, sinks, k_q, k_s, v_q, v_s,
        out, block_table, start_pos, count, num_q, num_kv, d_rel, rel_extent, window, ring_len);
}

KERNEL __attribute__((launch_bounds(192, 2)))
void rel_paged_prefill_q4_gqa3_d128(
    const float *q, const float *rel_q, const float *rel_bias, const float *sinks,
    const u8 *k_q, const u16 *k_s, const u8 *v_q, const u16 *v_s,
    float *out, const u32 *block_table,
    u32 start_pos, u32 count, u32 num_q, u32 num_kv, u32 d_rel, u32 rel_extent,
    u32 window, u32 ring_len) {
    rel_paged_prefill_gqa3_d128_impl<2u>(q, rel_q, rel_bias, sinks, k_q, k_s, v_q, v_s,
        out, block_table, start_pos, count, num_q, num_kv, d_rel, rel_extent, window, ring_len);
}
