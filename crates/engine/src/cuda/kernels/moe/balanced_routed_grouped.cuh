// Cross-lane expert-bucketed small-batch (2 <= count <= 16) INT8 Tensor-Core
// MoE kernels (mma.sync.aligned.m16n8k32) driven by `plan_routed_octets`.
// Double-buffered B ring (1 barrier per 256 columns), zero wasted octets,
// zero epilogue barriers, and <= 5 KB shared memory for high SM occupancy.
#pragma once
#include "moe/balanced_routed.cuh"

// 1-octet (<= 8 routes) fused Q4_K panel gate + up + SwiGLU Tensor-Core kernel.
// Grid: [ceil(rows / 128), max_groups, 1], Block: 256 (8 warps x 16 rows).
KERNEL __attribute__((launch_bounds(256, 4))) void decode_routed_grouped_q4_k_swiglu(
                                              const unsigned long long *table,
                                              const u32 *plan,
                                              const u8 *act_digits, const float *act_scales,
                                              const float *act_sums, float *out,
                                              u32 columns, u32 rows,
                                              u32 count, u32 max_groups) {
    SHARED u32 sh_b[2][8][2][32];    // 4096 B: 2-slot ring x 8 blocks x 8 routes
    SHARED float sh_b_sc[2][8][8];   // 512 B
    SHARED float sh_b_sum[2][8][8];  // 512 B

    const u32 routes = count * 8;
    const u32 g_idx = block_y();
    if (g_idx >= plan[routes + 3 * max_groups]) return;

    const u32 expert = plan[routes + 3 * g_idx];
    const u32 start = plan[routes + 3 * g_idx + 1];
    const u32 glen = plan[routes + 3 * g_idx + 2];
    const u32 *slots = plan + start;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 rg = block_x() * 8 + warp;
    const u32 total_rg = rows / 16;
    const u32 rg_ld = rg < total_rg ? rg : block_x() * 8;

    const u8 *gate_tiles = reinterpret_cast<const u8 *>(table[expert]);
    const u8 *up_tiles = reinterpret_cast<const u8 *>(table[64 + expert]);
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;

    const bool active_route = group < glen;
    const u32 tok = active_route ? (slots[group] >> 3) : 0;

    float g_acc[4] = {};
    float u_acc[4] = {};

    for (u32 sb = 0; sb < superblocks; ++sb) {
        const u32 s = sb & 1;
        const u32 b = sb * 8 + warp;
        if (active_route) {
            const u64 item = static_cast<u64>(tok) * blocks + b;
            sh_b[s][warp][0][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
            sh_b[s][warp][1][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
            if (part == 0) {
                sh_b_sc[s][warp][group] = act_scales[item];
                sh_b_sum[s][warp][group] = act_sums[item];
            }
        } else {
            sh_b[s][warp][0][lane] = 0;
            sh_b[s][warp][1][lane] = 0;
            if (part == 0) {
                sh_b_sc[s][warp][group] = 0.0f;
                sh_b_sum[s][warp][group] = 0.0f;
            }
        }
        barrier();

        const u64 toff = (static_cast<u64>(rg_ld) * superblocks + sb) * Q4_TILE_BYTES;
        const u8 *gt = gate_tiles + toff;
        const u8 *ut = up_tiles + toff;
        const u32 gdm0 = *reinterpret_cast<const u32 *>(gt + 2048 + group * 4);
        const u32 gdm1 = *reinterpret_cast<const u32 *>(gt + 2048 + (group + 8) * 4);
        const u32 udm0 = *reinterpret_cast<const u32 *>(ut + 2048 + group * 4);
        const u32 udm1 = *reinterpret_cast<const u32 *>(ut + 2048 + (group + 8) * 4);
        const float gd0 = half_value(static_cast<u16>(gdm0 & 0xffffu));
        const float gm0 = half_value(static_cast<u16>(gdm0 >> 16));
        const float gd1 = half_value(static_cast<u16>(gdm1 & 0xffffu));
        const float gm1 = half_value(static_cast<u16>(gdm1 >> 16));
        const float ud0 = half_value(static_cast<u16>(udm0 & 0xffffu));
        const float um0 = half_value(static_cast<u16>(udm0 >> 16));
        const float ud1 = half_value(static_cast<u16>(udm1 & 0xffffu));
        const float um1 = half_value(static_cast<u16>(udm1 >> 16));
        const u16 *gfac = reinterpret_cast<const u16 *>(gt + 2112);
        const u16 *ufac = reinterpret_cast<const u16 *>(ut + 2112);

        #pragma unroll
        for (u32 pair = 0; pair < 4; ++pair) {
            u32 gr[4], ur[4];
            int8_load4(gt + pair * 512 + lane * 16, gr);
            int8_load4(ut + pair * 512 + lane * 16, ur);
            #pragma unroll
            for (u32 half = 0; half < 2; ++half) {
                const u32 g = pair * 2 + half;
                const u32 sh = half * 4;
                const u32 ga[4] = {
                    (gr[0] >> sh) & 0x0f0f0f0fu, (gr[1] >> sh) & 0x0f0f0f0fu,
                    (gr[2] >> sh) & 0x0f0f0f0fu, (gr[3] >> sh) & 0x0f0f0f0fu
                };
                const u32 ua[4] = {
                    (ur[0] >> sh) & 0x0f0f0f0fu, (ur[1] >> sh) & 0x0f0f0f0fu,
                    (ur[2] >> sh) & 0x0f0f0f0fu, (ur[3] >> sh) & 0x0f0f0f0fu
                };
                const u32 bf[2] = {sh_b[s][g][0][lane], sh_b[s][g][1][lane]};
                const float bs0 = sh_b_sc[s][g][part * 2];
                const float bs1 = sh_b_sc[s][g][part * 2 + 1];
                const float bm0 = sh_b_sum[s][g][part * 2];
                const float bm1 = sh_b_sum[s][g][part * 2 + 1];

                const u32 gf0 = gfac[g * 16 + group], gf1 = gfac[g * 16 + group + 8];
                const u32 uf0 = ufac[g * 16 + group], uf1 = ufac[g * 16 + group + 8];
                const float gsd0 = gd0 * static_cast<float>(gf0 & 63u);
                const float gsd1 = gd1 * static_cast<float>(gf1 & 63u);
                const float gsm0 = gm0 * static_cast<float>((gf0 >> 6) & 63u);
                const float gsm1 = gm1 * static_cast<float>((gf1 >> 6) & 63u);
                const float usd0 = ud0 * static_cast<float>(uf0 & 63u);
                const float usd1 = ud1 * static_cast<float>(uf1 & 63u);
                const float usm0 = um0 * static_cast<float>((uf0 >> 6) & 63u);
                const float usm1 = um1 * static_cast<float>((uf1 >> 6) & 63u);

                int dg[4], du[4];
                mma_s8_m16n8k32(dg, ga, bf);
                mma_s8_m16n8k32(du, ua, bf);
                g_acc[0] += static_cast<float>(dg[0]) * (gsd0 * bs0) - gsm0 * bm0;
                g_acc[1] += static_cast<float>(dg[1]) * (gsd0 * bs1) - gsm0 * bm1;
                g_acc[2] += static_cast<float>(dg[2]) * (gsd1 * bs0) - gsm1 * bm0;
                g_acc[3] += static_cast<float>(dg[3]) * (gsd1 * bs1) - gsm1 * bm1;
                u_acc[0] += static_cast<float>(du[0]) * (usd0 * bs0) - usm0 * bm0;
                u_acc[1] += static_cast<float>(du[1]) * (usd0 * bs1) - usm0 * bm1;
                u_acc[2] += static_cast<float>(du[2]) * (usd1 * bs0) - usm1 * bm0;
                u_acc[3] += static_cast<float>(du[3]) * (usd1 * bs1) - usm1 * bm1;
            }
        }
    }

    const u32 r0 = rg * 16 + group;
    const u32 r1 = r0 + 8;
    const u32 s0 = part * 2;
    const u32 s1 = s0 + 1;
    if (r0 < rows && s0 < glen) out[static_cast<u64>(slots[s0]) * rows + r0] = (g_acc[0] * sigmoid(g_acc[0])) * u_acc[0];
    if (r0 < rows && s1 < glen) out[static_cast<u64>(slots[s1]) * rows + r0] = (g_acc[1] * sigmoid(g_acc[1])) * u_acc[1];
    if (r1 < rows && s0 < glen) out[static_cast<u64>(slots[s0]) * rows + r1] = (g_acc[2] * sigmoid(g_acc[2])) * u_acc[2];
    if (r1 < rows && s1 < glen) out[static_cast<u64>(slots[s1]) * rows + r1] = (g_acc[3] * sigmoid(g_acc[3])) * u_acc[3];
}

// 1-octet (<= 8 routes) Q8_0 down projection Tensor-Core kernel (256 cols/barrier).
// Grid: [ceil(rows / 128), max_groups, 1], Block: 256 (8 warps x 16 rows).
KERNEL __attribute__((launch_bounds(256, 4))) void decode_routed_grouped_q8_0(
                                       const unsigned long long *table,
                                       const u32 *plan,
                                       const u8 *act_digits, const float *act_scales,
                                       float *out, u32 columns, u32 rows,
                                       u32 count, u32 max_groups) {
    SHARED u32 sh_b[2][8][2][32];    // 4096 B: 2-slot ring x 8 blocks (256 cols)
    SHARED float sh_b_sc[2][8][8];   // 512 B

    const u32 routes = count * 8;
    const u32 g_idx = block_y();
    if (g_idx >= plan[routes + 3 * max_groups]) return;

    const u32 expert = plan[routes + 3 * g_idx];
    const u32 start = plan[routes + 3 * g_idx + 1];
    const u32 glen = plan[routes + 3 * g_idx + 2];
    const u32 *slots = plan + start;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 rg = block_x() * 8 + warp;
    const u32 total_rg = rows / 16;
    const u32 rg_ld = rg < total_rg ? rg : block_x() * 8;

    const u8 *weights = reinterpret_cast<const u8 *>(table[128 + expert]);
    const u32 padded_rows = ((rows + 15) / 16) * 16;
    const u16 *w_scales = reinterpret_cast<const u16 *>(
        weights + static_cast<u64>(padded_rows) * columns);
    const u32 blocks = columns / 32;

    const bool active_route = group < glen;
    const u32 slot_route = active_route ? slots[group] : 0;
    float acc[4] = {};

    u32 step = 0;
    for (u32 b0 = 0; b0 < blocks; b0 += 8, ++step) {
        const u32 s = step & 1;
        const u32 b_ld = b0 + warp;
        if (active_route && b_ld < blocks) {
            const u64 item = static_cast<u64>(slot_route) * blocks + b_ld;
            sh_b[s][warp][0][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
            sh_b[s][warp][1][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
            if (part == 0) sh_b_sc[s][warp][group] = act_scales[item];
        } else {
            sh_b[s][warp][0][lane] = 0;
            sh_b[s][warp][1][lane] = 0;
            if (part == 0) sh_b_sc[s][warp][group] = 0.0f;
        }
        barrier();

        const u32 rem = blocks - b0;
        const u32 nb = rem < 8 ? rem : 8;
        for (u32 j = 0; j < nb; ++j) {
            const u32 b = b0 + j;
            const u64 tile = static_cast<u64>(rg_ld) * blocks + b;
            u32 a[4];
            int8_load4(weights + tile * 512 + lane * 16, a);
            const u32 ws = reinterpret_cast<const u32 *>(w_scales)[tile * 8 + group];
            const float as0 = half_value(static_cast<u16>(ws & 0xffffu));
            const float as1 = half_value(static_cast<u16>(ws >> 16));
            const u32 bf[2] = {sh_b[s][j][0][lane], sh_b[s][j][1][lane]};
            const float bs0 = sh_b_sc[s][j][part * 2];
            const float bs1 = sh_b_sc[s][j][part * 2 + 1];
            int d[4];
            mma_s8_m16n8k32(d, a, bf);
            acc[0] += static_cast<float>(d[0]) * (as0 * bs0);
            acc[1] += static_cast<float>(d[1]) * (as0 * bs1);
            acc[2] += static_cast<float>(d[2]) * (as1 * bs0);
            acc[3] += static_cast<float>(d[3]) * (as1 * bs1);
        }
    }

    const u32 r0 = rg * 16 + group;
    const u32 r1 = r0 + 8;
    const u32 s0 = part * 2;
    const u32 s1 = s0 + 1;
    if (r0 < rows && s0 < glen) out[static_cast<u64>(slots[s0]) * rows + r0] = acc[0];
    if (r0 < rows && s1 < glen) out[static_cast<u64>(slots[s1]) * rows + r0] = acc[1];
    if (r1 < rows && s0 < glen) out[static_cast<u64>(slots[s0]) * rows + r1] = acc[2];
    if (r1 < rows && s1 < glen) out[static_cast<u64>(slots[s1]) * rows + r1] = acc[3];
}

// 1-octet (<= 8 routes) Q5_0 down projection Tensor-Core kernel (256 cols/barrier).
// Grid: [ceil(rows / 128), max_groups, 1], Block: 256 (8 warps x 16 rows).
KERNEL __attribute__((launch_bounds(256, 4))) void decode_routed_grouped_q5_0(
                                       const unsigned long long *table,
                                       const u32 *plan,
                                       const u8 *act_digits, const float *act_scales,
                                       float *out, u32 columns, u32 rows,
                                       u32 count, u32 max_groups) {
    SHARED u32 sh_b[2][8][2][32];    // 4096 B: 2-slot ring x 8 blocks (256 cols)
    SHARED float sh_b_sc[2][8][8];   // 512 B

    const u32 routes = count * 8;
    const u32 g_idx = block_y();
    if (g_idx >= plan[routes + 3 * max_groups]) return;

    const u32 expert = plan[routes + 3 * g_idx];
    const u32 start = plan[routes + 3 * g_idx + 1];
    const u32 glen = plan[routes + 3 * g_idx + 2];
    const u32 *slots = plan + start;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 rg = block_x() * 8 + warp;
    const u32 r0 = rg * 16 + group;
    const u32 r1 = r0 + 8;

    const u8 *weights = reinterpret_cast<const u8 *>(table[128 + expert]);
    const u32 blocks = columns / 32;
    const u64 row_stride = static_cast<u64>(blocks) * 22;
    const u8 *row0_ptr = weights + static_cast<u64>(r0 < rows ? r0 : 0) * row_stride;
    const u8 *row1_ptr = weights + static_cast<u64>(r1 < rows ? r1 : 0) * row_stride;

    const bool active_route = group < glen;
    const u32 slot_route = active_route ? slots[group] : 0;
    float acc[4] = {};

    u32 step = 0;
    for (u32 b0 = 0; b0 < blocks; b0 += 8, ++step) {
        const u32 s = step & 1;
        const u32 b_ld = b0 + warp;
        if (active_route && b_ld < blocks) {
            const u64 item = static_cast<u64>(slot_route) * blocks + b_ld;
            sh_b[s][warp][0][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
            sh_b[s][warp][1][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
            if (part == 0) sh_b_sc[s][warp][group] = act_scales[item];
        } else {
            sh_b[s][warp][0][lane] = 0;
            sh_b[s][warp][1][lane] = 0;
            if (part == 0) sh_b_sc[s][warp][group] = 0.0f;
        }
        barrier();

        const u32 rem = blocks - b0;
        const u32 nb = rem < 8 ? rem : 8;
        for (u32 j = 0; j < nb; ++j) {
            const u32 b = b0 + j;
            const u8 *blk0 = row0_ptr + b * 22;
            const u8 *blk1 = row1_ptr + b * 22;
            u32 a[4];
            load_q5_0_pair(blk0, part, a[0], a[2]);
            load_q5_0_pair(blk1, part, a[1], a[3]);
            const float as0 = half_value(encoded_u16(blk0));
            const float as1 = half_value(encoded_u16(blk1));
            const u32 bf[2] = {sh_b[s][j][0][lane], sh_b[s][j][1][lane]};
            const float bs0 = sh_b_sc[s][j][part * 2];
            const float bs1 = sh_b_sc[s][j][part * 2 + 1];
            int d[4];
            mma_s8_m16n8k32(d, a, bf);
            acc[0] += static_cast<float>(d[0]) * (as0 * bs0);
            acc[1] += static_cast<float>(d[1]) * (as0 * bs1);
            acc[2] += static_cast<float>(d[2]) * (as1 * bs0);
            acc[3] += static_cast<float>(d[3]) * (as1 * bs1);
        }
    }

    const u32 s0 = part * 2;
    const u32 s1 = s0 + 1;
    if (r0 < rows && s0 < glen) out[static_cast<u64>(slots[s0]) * rows + r0] = acc[0];
    if (r0 < rows && s1 < glen) out[static_cast<u64>(slots[s1]) * rows + r0] = acc[1];
    if (r1 < rows && s0 < glen) out[static_cast<u64>(slots[s0]) * rows + r1] = acc[2];
    if (r1 < rows && s1 < glen) out[static_cast<u64>(slots[s1]) * rows + r1] = acc[3];
}
