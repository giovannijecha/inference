// Zero-barrier, L1-broadcast fused SwiGLU INT8 Tensor-Core GEMM (16 rows x 128
// tokens/CTA, 16 rows x 16 tokens/warp) reusing B for both gate and up!
#pragma once
#include "projection/balanced_mmq.cuh"

// Grid: [ceil(rows/16), ceil(count/128), 1], Block: 256.
KERNEL void mmq_q8_0_swiglu(const u8 *g_weights, const u16 *g_scales,
                            const u8 *u_weights, const u16 *u_scales,
                            const u8 *act_digits, const float *act_scales,
                            float *out, u32 columns, u32 rows, u32 count) {
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    const u32 rg = block_x();
    const u32 tg0 = block_y() * 16 + warp * 2;
    if (rg * 16 >= rows || tg0 * 8 >= count) return;

    const u32 total_tg = (count + 7) / 8;
    const u32 tg1 = (tg0 + 1) < total_tg ? (tg0 + 1) : tg0;

    float g_acc[2][4] = {};
    float u_acc[2][4] = {};

    for (u32 b = 0; b < blocks; ++b) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 ga[4], ua[4];
        int8_load4(g_weights + tile * 512 + lane * 16, ga);
        int8_load4(u_weights + tile * 512 + lane * 16, ua);
        const u16 *gs = g_scales + tile * 16 + group * 2;
        const u16 *us = u_scales + tile * 16 + group * 2;
        const float gs0 = half_value(gs[0]), gs1 = half_value(gs[1]);
        const float us0 = half_value(us[0]), us1 = half_value(us[1]);

        #pragma unroll
        for (u32 ni = 0; ni < 2; ++ni) {
            const u32 tg = ni == 0 ? tg0 : tg1;
            const u64 item = static_cast<u64>(tg) * blocks + b;
            u32 bf[2];
            int8_load2(act_digits + item * 256 + lane * 8, bf);
            const float bs0 = act_scales[item * 8 + part * 2];
            const float bs1 = act_scales[item * 8 + part * 2 + 1];
            int dg[4], du[4];
            mma_s8_m16n8k32(dg, ga, bf);
            mma_s8_m16n8k32(du, ua, bf);
            g_acc[ni][0] += static_cast<float>(dg[0]) * (gs0 * bs0);
            g_acc[ni][1] += static_cast<float>(dg[1]) * (gs0 * bs1);
            g_acc[ni][2] += static_cast<float>(dg[2]) * (gs1 * bs0);
            g_acc[ni][3] += static_cast<float>(dg[3]) * (gs1 * bs1);
            u_acc[ni][0] += static_cast<float>(du[0]) * (us0 * bs0);
            u_acc[ni][1] += static_cast<float>(du[1]) * (us0 * bs1);
            u_acc[ni][2] += static_cast<float>(du[2]) * (us1 * bs0);
            u_acc[ni][3] += static_cast<float>(du[3]) * (us1 * bs1);
        }
    }

    const u32 r0 = rg * 16 + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 2; ++ni) {
        const u32 t0 = (tg0 + ni) * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) {
            const float g = g_acc[ni][0];
            out[static_cast<u64>(t0) * rows + r0] = (g * sigmoid(g)) * u_acc[ni][0];
        }
        if (r0 < rows && t1 < count) {
            const float g = g_acc[ni][1];
            out[static_cast<u64>(t1) * rows + r0] = (g * sigmoid(g)) * u_acc[ni][1];
        }
        if (r1 < rows && t0 < count) {
            const float g = g_acc[ni][2];
            out[static_cast<u64>(t0) * rows + r1] = (g * sigmoid(g)) * u_acc[ni][2];
        }
        if (r1 < rows && t1 < count) {
            const float g = g_acc[ni][3];
            out[static_cast<u64>(t1) * rows + r1] = (g * sigmoid(g)) * u_acc[ni][3];
        }
    }
}

// Grid: [ceil(rows/16), ceil(count/128), 1], Block: 256.
KERNEL void mmq_q4_k_swiglu(const u8 *g_tiles, const u8 *u_tiles,
                            const u8 *act_digits, const float *act_scales,
                            const float *act_sums, float *out,
                            u32 columns, u32 rows, u32 count) {
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;

    const u32 rg = block_x();
    const u32 tg0 = block_y() * 16 + warp * 2;
    if (rg * 16 >= rows || tg0 * 8 >= count) return;

    const u32 total_tg = (count + 7) / 8;
    const u32 tg1 = (tg0 + 1) < total_tg ? (tg0 + 1) : tg0;

    float g_acc[2][4] = {};
    float u_acc[2][4] = {};

    for (u32 sb = 0; sb < superblocks; ++sb) {
        const u8 *gt = g_tiles + (static_cast<u64>(rg) * superblocks + sb) * Q4_TILE_BYTES;
        const u8 *ut = u_tiles + (static_cast<u64>(rg) * superblocks + sb) * Q4_TILE_BYTES;
        const u16 *gu0 = reinterpret_cast<const u16 *>(gt + 2048) + group * 2;
        const u16 *gu1 = reinterpret_cast<const u16 *>(gt + 2048) + (group + 8) * 2;
        const u16 *uu0 = reinterpret_cast<const u16 *>(ut + 2048) + group * 2;
        const u16 *uu1 = reinterpret_cast<const u16 *>(ut + 2048) + (group + 8) * 2;
        const float gd0 = half_value(gu0[0]), gm0_u = half_value(gu0[1]);
        const float gd1 = half_value(gu1[0]), gm1_u = half_value(gu1[1]);
        const float ud0 = half_value(uu0[0]), um0_u = half_value(uu0[1]);
        const float ud1 = half_value(uu1[0]), um1_u = half_value(uu1[1]);

        #pragma unroll
        for (u32 pair = 0; pair < 4; ++pair) {
            u32 graw[4], uraw[4];
            int8_load4(gt + pair * 512 + lane * 16, graw);
            int8_load4(ut + pair * 512 + lane * 16, uraw);

            #pragma unroll
            for (u32 half = 0; half < 2; ++half) {
                const u32 g = pair * 2 + half;
                const u32 b = sb * 8 + g;
                const u32 shift = half * 4;
                u32 ga[4] = {(graw[0] >> shift) & 0x0f0f0f0fu, (graw[1] >> shift) & 0x0f0f0f0fu,
                             (graw[2] >> shift) & 0x0f0f0f0fu, (graw[3] >> shift) & 0x0f0f0f0fu};
                u32 ua[4] = {(uraw[0] >> shift) & 0x0f0f0f0fu, (uraw[1] >> shift) & 0x0f0f0f0fu,
                             (uraw[2] >> shift) & 0x0f0f0f0fu, (uraw[3] >> shift) & 0x0f0f0f0fu};
                const u16 *gfac = reinterpret_cast<const u16 *>(gt + 2112) + g * 16;
                const u16 *ufac = reinterpret_cast<const u16 *>(ut + 2112) + g * 16;
                const u32 gp0 = gfac[group], gp1 = gfac[group + 8];
                const u32 up0 = ufac[group], up1 = ufac[group + 8];
                const float gs0 = gd0 * static_cast<float>(gp0 & 63u);
                const float gm0 = gm0_u * static_cast<float>((gp0 >> 6) & 63u);
                const float gs1 = gd1 * static_cast<float>(gp1 & 63u);
                const float gm1 = gm1_u * static_cast<float>((gp1 >> 6) & 63u);
                const float us0 = ud0 * static_cast<float>(up0 & 63u);
                const float um0 = um0_u * static_cast<float>((up0 >> 6) & 63u);
                const float us1 = ud1 * static_cast<float>(up1 & 63u);
                const float um1 = um1_u * static_cast<float>((up1 >> 6) & 63u);

                #pragma unroll
                for (u32 ni = 0; ni < 2; ++ni) {
                    const u32 tg = ni == 0 ? tg0 : tg1;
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
                    g_acc[ni][0] += static_cast<float>(dg[0]) * (gs0 * bs0) - gm0 * bm0;
                    g_acc[ni][1] += static_cast<float>(dg[1]) * (gs0 * bs1) - gm0 * bm1;
                    g_acc[ni][2] += static_cast<float>(dg[2]) * (gs1 * bs0) - gm1 * bm0;
                    g_acc[ni][3] += static_cast<float>(dg[3]) * (gs1 * bs1) - gm1 * bm1;
                    u_acc[ni][0] += static_cast<float>(du[0]) * (us0 * bs0) - um0 * bm0;
                    u_acc[ni][1] += static_cast<float>(du[1]) * (us0 * bs1) - um0 * bm1;
                    u_acc[ni][2] += static_cast<float>(du[2]) * (us1 * bs0) - um1 * bm0;
                    u_acc[ni][3] += static_cast<float>(du[3]) * (us1 * bs1) - um1 * bm1;
                }
            }
        }
    }

    const u32 r0 = rg * 16 + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 2; ++ni) {
        const u32 t0 = (tg0 + ni) * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) {
            const float g = g_acc[ni][0];
            out[static_cast<u64>(t0) * rows + r0] = (g * sigmoid(g)) * u_acc[ni][0];
        }
        if (r0 < rows && t1 < count) {
            const float g = g_acc[ni][1];
            out[static_cast<u64>(t1) * rows + r0] = (g * sigmoid(g)) * u_acc[ni][1];
        }
        if (r1 < rows && t0 < count) {
            const float g = g_acc[ni][2];
            out[static_cast<u64>(t0) * rows + r1] = (g * sigmoid(g)) * u_acc[ni][2];
        }
        if (r1 < rows && t1 < count) {
            const float g = g_acc[ni][3];
            out[static_cast<u64>(t1) * rows + r1] = (g * sigmoid(g)) * u_acc[ni][3];
        }
    }
}
