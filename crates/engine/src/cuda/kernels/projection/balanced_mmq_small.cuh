// Small-M (2 <= count <= 16) K-split INT8 Tensor-Core MMQ kernels for Q4_K,
// fused Q4_K SwiGLU, Q8_0, and Q6_K panels on sm_120.
// Grid: [rows / 16, 1, 1], Block: 128 (4 warps split along K).
// Every weight tile is read ONCE for all C <= 16 tokens; zero K-loop barriers
// (packed Q8_1 activations fit in L1/L2) and zero register spills.
#pragma once
#include "projection/balanced_mmq.cuh"
#include "projection/balanced_bf16.cuh"

template <u32 NTG, u32 MAX_WARPS>
DEVICE void mmq_small_q4_k_impl(const u8 *q4_tiles, const u8 *act_digits,
                                const float *act_scales, const float *act_sums,
                                float *out, u32 columns, u32 rows, u32 count, u32 rg) {
    SHARED float sh_red[MAX_WARPS][16][NTG * 8];
    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;
    const u32 total_pairs = superblocks * 4;

    float acc[NTG][4];
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    for (u32 p = warp; p < total_pairs; p += warps) {
        const u32 sb = p >> 2;
        const u32 pair = p & 3;
        const u8 *tile = q4_tiles
            + (static_cast<u64>(rg) * superblocks + sb) * Q4_TILE_BYTES;
        u32 raw[4];
        int8_load4(tile + pair * 512 + lane * 16, raw);
        const u32 dm0 = *reinterpret_cast<const u32 *>(tile + 2048 + group * 4);
        const u32 dm1 = *reinterpret_cast<const u32 *>(tile + 2048 + (group + 8) * 4);
        const float d0 = half_value(static_cast<u16>(dm0 & 0xffffu));
        const float m0 = half_value(static_cast<u16>(dm0 >> 16));
        const float d1 = half_value(static_cast<u16>(dm1 & 0xffffu));
        const float m1 = half_value(static_cast<u16>(dm1 >> 16));
        const u16 *fac = reinterpret_cast<const u16 *>(tile + 2112);

        #pragma unroll
        for (u32 half = 0; half < 2; ++half) {
            const u32 g = pair * 2 + half;
            const u32 b = sb * 8 + g;
            const u32 shift = half * 4;
            const u32 a[4] = {
                (raw[0] >> shift) & 0x0f0f0f0fu,
                (raw[1] >> shift) & 0x0f0f0f0fu,
                (raw[2] >> shift) & 0x0f0f0f0fu,
                (raw[3] >> shift) & 0x0f0f0f0fu
            };
            const u32 f0 = fac[g * 16 + group];
            const u32 f1 = fac[g * 16 + group + 8];
            const float as0 = d0 * static_cast<float>(f0 & 63u);
            const float as1 = d1 * static_cast<float>(f1 & 63u);
            const float sm0 = m0 * static_cast<float>((f0 >> 6) & 63u);
            const float sm1 = m1 * static_cast<float>((f1 >> 6) & 63u);

            #pragma unroll
            for (u32 tg = 0; tg < NTG; ++tg) {
                const u64 item = static_cast<u64>(tg) * blocks + b;
                u32 bf[2];
                int8_load2(act_digits + item * 256 + lane * 8, bf);
                const float bs0 = act_scales[item * 8 + part * 2];
                const float bs1 = act_scales[item * 8 + part * 2 + 1];
                const float bm0 = act_sums[item * 8 + part * 2];
                const float bm1 = act_sums[item * 8 + part * 2 + 1];
                int d[4];
                mma_s8_m16n8k32(d, a, bf);
                acc[tg][0] += static_cast<float>(d[0]) * (as0 * bs0) - sm0 * bm0;
                acc[tg][1] += static_cast<float>(d[1]) * (as0 * bs1) - sm0 * bm1;
                acc[tg][2] += static_cast<float>(d[2]) * (as1 * bs0) - sm1 * bm0;
                acc[tg][3] += static_cast<float>(d[3]) * (as1 * bs1) - sm1 * bm1;
            }
        }
    }

    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        sh_red[warp][group][tg * 8 + part * 2] = acc[tg][0];
        sh_red[warp][group][tg * 8 + part * 2 + 1] = acc[tg][1];
        sh_red[warp][group + 8][tg * 8 + part * 2] = acc[tg][2];
        sh_red[warp][group + 8][tg * 8 + part * 2 + 1] = acc[tg][3];
    }
    barrier();
    const u32 n_tok = NTG * 8;
    for (u32 idx = tid; idx < 16 * n_tok; idx += block_size()) {
        const u32 r = idx / n_tok;
        const u32 tok = idx % n_tok;
        if (rg * 16 + r < rows && tok < count) {
            float sum = 0.0f;
            for (u32 w = 0; w < warps; ++w) sum += sh_red[w][r][tok];
            out[static_cast<u64>(tok) * rows + rg * 16 + r] = sum;
        }
    }
}

KERNEL void mmq_small_q4_k_t8(const u8 *q4_tiles, const u8 *act_digits,
                              const float *act_scales, const float *act_sums,
                              float *out, u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q4_k_impl<1, 8>(q4_tiles, act_digits, act_scales, act_sums, out, columns, rows, count, rg);
}

KERNEL void mmq_small_q4_k_t16(const u8 *q4_tiles, const u8 *act_digits,
                               const float *act_scales, const float *act_sums,
                               float *out, u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q4_k_impl<2, 4>(q4_tiles, act_digits, act_scales, act_sums, out, columns, rows, count, rg);
}

template <u32 NTG>
DEVICE void mmq_small_q4_k_swiglu_impl(const u8 *gate_tiles, const u8 *up_tiles,
                                       const u8 *act_digits, const float *act_scales,
                                       const float *act_sums, float *out,
                                       u32 columns, u32 rows, u32 count, u32 rg) {
    SHARED float sh_g[4][16][NTG * 8];
    SHARED float sh_u[4][16][NTG * 8];
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;
    const u32 total_pairs = superblocks * 4;

    float g_acc[NTG][4];
    float u_acc[NTG][4];
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        g_acc[tg][0] = 0.0f; g_acc[tg][1] = 0.0f; g_acc[tg][2] = 0.0f; g_acc[tg][3] = 0.0f;
        u_acc[tg][0] = 0.0f; u_acc[tg][1] = 0.0f; u_acc[tg][2] = 0.0f; u_acc[tg][3] = 0.0f;
    }

    for (u32 p = warp; p < total_pairs; p += 4) {
        const u32 sb = p >> 2;
        const u32 pair = p & 3;
        const u64 off = (static_cast<u64>(rg) * superblocks + sb) * Q4_TILE_BYTES;
        const u8 *gt = gate_tiles + off;
        const u8 *ut = up_tiles + off;
        u32 graw[4], uraw[4];
        int8_load4(gt + pair * 512 + lane * 16, graw);
        int8_load4(ut + pair * 512 + lane * 16, uraw);

        const u32 gdm0 = *reinterpret_cast<const u32 *>(gt + 2048 + group * 4);
        const u32 gdm1 = *reinterpret_cast<const u32 *>(gt + 2048 + (group + 8) * 4);
        const float gd0 = half_value(static_cast<u16>(gdm0 & 0xffffu));
        const float gm0 = half_value(static_cast<u16>(gdm0 >> 16));
        const float gd1 = half_value(static_cast<u16>(gdm1 & 0xffffu));
        const float gm1 = half_value(static_cast<u16>(gdm1 >> 16));
        const u16 *gfac = reinterpret_cast<const u16 *>(gt + 2112);

        const u32 udm0 = *reinterpret_cast<const u32 *>(ut + 2048 + group * 4);
        const u32 udm1 = *reinterpret_cast<const u32 *>(ut + 2048 + (group + 8) * 4);
        const float ud0 = half_value(static_cast<u16>(udm0 & 0xffffu));
        const float um0 = half_value(static_cast<u16>(udm0 >> 16));
        const float ud1 = half_value(static_cast<u16>(udm1 & 0xffffu));
        const float um1 = half_value(static_cast<u16>(udm1 >> 16));
        const u16 *ufac = reinterpret_cast<const u16 *>(ut + 2112);

        #pragma unroll
        for (u32 half = 0; half < 2; ++half) {
            const u32 g = pair * 2 + half;
            const u32 b = sb * 8 + g;
            const u32 shift = half * 4;
            const u32 ga[4] = {
                (graw[0] >> shift) & 0x0f0f0f0fu, (graw[1] >> shift) & 0x0f0f0f0fu,
                (graw[2] >> shift) & 0x0f0f0f0fu, (graw[3] >> shift) & 0x0f0f0f0fu
            };
            const u32 ua[4] = {
                (uraw[0] >> shift) & 0x0f0f0f0fu, (uraw[1] >> shift) & 0x0f0f0f0fu,
                (uraw[2] >> shift) & 0x0f0f0f0fu, (uraw[3] >> shift) & 0x0f0f0f0fu
            };
            const u32 gf0 = gfac[g * 16 + group], gf1 = gfac[g * 16 + group + 8];
            const float gas0 = gd0 * static_cast<float>(gf0 & 63u);
            const float gas1 = gd1 * static_cast<float>(gf1 & 63u);
            const float gsm0 = gm0 * static_cast<float>((gf0 >> 6) & 63u);
            const float gsm1 = gm1 * static_cast<float>((gf1 >> 6) & 63u);

            const u32 uf0 = ufac[g * 16 + group], uf1 = ufac[g * 16 + group + 8];
            const float uas0 = ud0 * static_cast<float>(uf0 & 63u);
            const float uas1 = ud1 * static_cast<float>(uf1 & 63u);
            const float usm0 = um0 * static_cast<float>((uf0 >> 6) & 63u);
            const float usm1 = um1 * static_cast<float>((uf1 >> 6) & 63u);

            #pragma unroll
            for (u32 tg = 0; tg < NTG; ++tg) {
                const u64 item = static_cast<u64>(tg) * blocks + b;
                u32 bf[2];
                int8_load2(act_digits + item * 256 + lane * 8, bf);
                const float bs0 = act_scales[item * 8 + part * 2];
                const float bs1 = act_scales[item * 8 + part * 2 + 1];
                const float bm0 = act_sums[item * 8 + part * 2];
                const float bm1 = act_sums[item * 8 + part * 2 + 1];
                int dg[4], du[4];
                mma_s8_m16n8k32(dg, ga, bf);
                mma_s8_m16n8k32(du, ua, bf);
                g_acc[tg][0] += static_cast<float>(dg[0]) * (gas0 * bs0) - gsm0 * bm0;
                g_acc[tg][1] += static_cast<float>(dg[1]) * (gas0 * bs1) - gsm0 * bm1;
                g_acc[tg][2] += static_cast<float>(dg[2]) * (gas1 * bs0) - gsm1 * bm0;
                g_acc[tg][3] += static_cast<float>(dg[3]) * (gas1 * bs1) - gsm1 * bm1;
                u_acc[tg][0] += static_cast<float>(du[0]) * (uas0 * bs0) - usm0 * bm0;
                u_acc[tg][1] += static_cast<float>(du[1]) * (uas0 * bs1) - usm0 * bm1;
                u_acc[tg][2] += static_cast<float>(du[2]) * (uas1 * bs0) - usm1 * bm0;
                u_acc[tg][3] += static_cast<float>(du[3]) * (uas1 * bs1) - usm1 * bm1;
            }
        }
    }

    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        sh_g[warp][group][tg * 8 + part * 2] = g_acc[tg][0];
        sh_g[warp][group][tg * 8 + part * 2 + 1] = g_acc[tg][1];
        sh_g[warp][group + 8][tg * 8 + part * 2] = g_acc[tg][2];
        sh_g[warp][group + 8][tg * 8 + part * 2 + 1] = g_acc[tg][3];
        sh_u[warp][group][tg * 8 + part * 2] = u_acc[tg][0];
        sh_u[warp][group][tg * 8 + part * 2 + 1] = u_acc[tg][1];
        sh_u[warp][group + 8][tg * 8 + part * 2] = u_acc[tg][2];
        sh_u[warp][group + 8][tg * 8 + part * 2 + 1] = u_acc[tg][3];
    }
    barrier();
    const u32 n_tok = NTG * 8;
    for (u32 idx = tid; idx < 16 * n_tok; idx += 128) {
        const u32 r = idx / n_tok;
        const u32 tok = idx % n_tok;
        if (rg * 16 + r < rows && tok < count) {
            const float gv = sh_g[0][r][tok] + sh_g[1][r][tok]
                           + sh_g[2][r][tok] + sh_g[3][r][tok];
            const float uv = sh_u[0][r][tok] + sh_u[1][r][tok]
                           + sh_u[2][r][tok] + sh_u[3][r][tok];
            out[static_cast<u64>(tok) * rows + rg * 16 + r] =
                (gv * sigmoid(gv)) * uv;
        }
    }
}

KERNEL void mmq_small_q4_k_swiglu_t8(const u8 *gate_tiles, const u8 *up_tiles,
                                     const u8 *act_digits, const float *act_scales,
                                     const float *act_sums, float *out,
                                     u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q4_k_swiglu_impl<1>(gate_tiles, up_tiles, act_digits, act_scales, act_sums, out, columns, rows, count, rg);
}

KERNEL void mmq_small_q4_k_swiglu_t16(const u8 *gate_tiles, const u8 *up_tiles,
                                      const u8 *act_digits, const float *act_scales,
                                      const float *act_sums, float *out,
                                      u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q4_k_swiglu_impl<2>(gate_tiles, up_tiles, act_digits, act_scales, act_sums, out, columns, rows, count, rg);
}

template <u32 NTG>
DEVICE void mmq_small_q8_0_impl(const u8 *weights, const u16 *w_scales,
                                const u8 *act_digits, const float *act_scales,
                                float *out, u32 columns, u32 rows, u32 count,
                                u32 rg, u32 tg0) {
    SHARED float sh_red[4][16][NTG * 8];
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float acc[NTG][4];
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    for (u32 b = warp; b < blocks; b += 4) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        const float as0 = half_value(w_scales[tile * 16 + group * 2]);
        const float as1 = half_value(w_scales[tile * 16 + group * 2 + 1]);

        #pragma unroll
        for (u32 tg = 0; tg < NTG; ++tg) {
            const u64 item = static_cast<u64>(tg0 + tg) * blocks + b;
            u32 bf[2];
            int8_load2(act_digits + item * 256 + lane * 8, bf);
            const float bs0 = act_scales[item * 8 + part * 2];
            const float bs1 = act_scales[item * 8 + part * 2 + 1];
            int d[4];
            mma_s8_m16n8k32(d, a, bf);
            acc[tg][0] += static_cast<float>(d[0]) * (as0 * bs0);
            acc[tg][1] += static_cast<float>(d[1]) * (as0 * bs1);
            acc[tg][2] += static_cast<float>(d[2]) * (as1 * bs0);
            acc[tg][3] += static_cast<float>(d[3]) * (as1 * bs1);
        }
    }

    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        sh_red[warp][group][tg * 8 + part * 2] = acc[tg][0];
        sh_red[warp][group][tg * 8 + part * 2 + 1] = acc[tg][1];
        sh_red[warp][group + 8][tg * 8 + part * 2] = acc[tg][2];
        sh_red[warp][group + 8][tg * 8 + part * 2 + 1] = acc[tg][3];
    }
    barrier();
    const u32 n_tok = NTG * 8;
    for (u32 idx = tid; idx < 16 * n_tok; idx += 128) {
        const u32 r = idx / n_tok;
        const u32 local_tok = idx % n_tok;
        const u32 tok = tg0 * 8 + local_tok;
        if (rg * 16 + r < rows && tok < count) {
            const float sum = sh_red[0][r][local_tok] + sh_red[1][r][local_tok]
                            + sh_red[2][r][local_tok] + sh_red[3][r][local_tok];
            out[static_cast<u64>(tok) * rows + rg * 16 + r] = sum;
        }
    }
}

KERNEL void mmq_small_q8_0(const u8 *weights, const u16 *w_scales,
                           const u8 *act_digits, const float *act_scales,
                           float *out, u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    const u32 tg0 = block_y() * 2;
    if (rg * 16 >= rows || tg0 * 8 >= count) return;
    if (count - tg0 * 8 <= 8) {
        mmq_small_q8_0_impl<1>(weights, w_scales, act_digits, act_scales, out, columns, rows, count, rg, tg0);
    } else {
        mmq_small_q8_0_impl<2>(weights, w_scales, act_digits, act_scales, out, columns, rows, count, rg, tg0);
    }
}

template <u32 NTG, u32 MAX_WARPS>
DEVICE void mmq_small_q6_panel_impl(const u8 *q6_panels, const u8 *act_digits,
                                    const float *act_scales, float *out,
                                    u32 columns, u32 rows, u32 count, u32 rg) {
    SHARED float sh_red[MAX_WARPS][16][NTG * 8];
    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float acc[NTG][4];
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    for (u32 b = warp; b < blocks; b += warps) {
        const u8 *panel = q6_panels
            + (static_cast<u64>(rg) * blocks + b) * Q6_PANEL_BYTES;
        u32 a[4];
        int8_load4(panel + lane * 16, a);
        const u16 *sc_lo = reinterpret_cast<const u16 *>(panel + 512);
        const u16 *sc_hi = reinterpret_cast<const u16 *>(panel + 544);
        const float s_lo0 = half_value(sc_lo[group]);
        const float s_lo1 = half_value(sc_lo[group + 8]);
        const float s_hi0 = half_value(sc_hi[group]);
        const float s_hi1 = half_value(sc_hi[group + 8]);

        #pragma unroll
        for (u32 tg = 0; tg < NTG; ++tg) {
            const u64 item = static_cast<u64>(tg) * blocks + b;
            u32 bf[2];
            int8_load2(act_digits + item * 256 + lane * 8, bf);
            const float bs0 = act_scales[item * 8 + part * 2];
            const float bs1 = act_scales[item * 8 + part * 2 + 1];
            int d_lo[4], d_hi[4];
            mma_s8_m16n8k16(d_lo, a[0], a[1], bf[0]);
            mma_s8_m16n8k16(d_hi, a[2], a[3], bf[1]);
            acc[tg][0] += (static_cast<float>(d_lo[0]) * s_lo0 + static_cast<float>(d_hi[0]) * s_hi0) * bs0;
            acc[tg][1] += (static_cast<float>(d_lo[1]) * s_lo0 + static_cast<float>(d_hi[1]) * s_hi0) * bs1;
            acc[tg][2] += (static_cast<float>(d_lo[2]) * s_lo1 + static_cast<float>(d_hi[2]) * s_hi1) * bs0;
            acc[tg][3] += (static_cast<float>(d_lo[3]) * s_lo1 + static_cast<float>(d_hi[3]) * s_hi1) * bs1;
        }
    }

    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        sh_red[warp][group][tg * 8 + part * 2] = acc[tg][0];
        sh_red[warp][group][tg * 8 + part * 2 + 1] = acc[tg][1];
        sh_red[warp][group + 8][tg * 8 + part * 2] = acc[tg][2];
        sh_red[warp][group + 8][tg * 8 + part * 2 + 1] = acc[tg][3];
    }
    barrier();
    const u32 n_tok = NTG * 8;
    for (u32 idx = tid; idx < 16 * n_tok; idx += block_size()) {
        const u32 r = idx / n_tok;
        const u32 tok = idx % n_tok;
        if (rg * 16 + r < rows && tok < count) {
            float sum = 0.0f;
            for (u32 w = 0; w < warps; ++w) sum += sh_red[w][r][tok];
            out[static_cast<u64>(tok) * rows + rg * 16 + r] = sum;
        }
    }
}

KERNEL void mmq_small_q6_panel_t8(const u8 *q6_panels, const u8 *act_digits,
                                  const float *act_scales, float *out,
                                  u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q6_panel_impl<1, 8>(q6_panels, act_digits, act_scales, out, columns, rows, count, rg);
}

KERNEL void mmq_small_q6_panel_t16(const u8 *q6_panels, const u8 *act_digits,
                                   const float *act_scales, float *out,
                                   u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q6_panel_impl<2, 4>(q6_panels, act_digits, act_scales, out, columns, rows, count, rg);
}
