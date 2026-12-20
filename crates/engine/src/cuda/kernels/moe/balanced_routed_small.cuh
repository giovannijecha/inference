// Deduplicated multi-token (2 <= count <= 4) dp4a routed MoE kernels driven by
// `plan_routed_octets`. Reads each unique active expert's weights once into
// registers and evaluates up to 4 routed tokens per expert with zero loop
// barriers and <= 512 B shared memory for maximum SM occupancy.
#pragma once
#include "projection/balanced_decode_raw.cuh"

// Deduplicated Q4_K panel fused gate + up + SwiGLU dp4a kernel (2 <= count <= 4).
// Grid: [rows / 16, max_groups, 1], Block: 128 (4 warps x 16 rows).
KERNEL void decode_routed_small_q4_k_swiglu_dp4a(const unsigned long long *table,
                                                 const u32 *plan,
                                                 const u8 *act_digits, const float *act_scales,
                                                 const float *act_sums, float *out,
                                                 u32 columns, u32 rows,
                                                 u32 count, u32 max_groups) {
    SHARED float sh_g[4][16];
    SHARED float sh_u[4][16];
    const u32 routes = count * 8;
    const u32 g_idx = block_y();
    if (g_idx >= plan[routes + 3 * max_groups]) return;

    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 expert = plan[routes + 3 * g_idx];
    const u32 start = plan[routes + 3 * g_idx + 1];
    const u32 glen = plan[routes + 3 * g_idx + 2];
    const u32 *slots = plan + start;

    u32 slot_id[4];
    u32 tok_id[4];
    #pragma unroll
    for (u32 gi = 0; gi < 4; ++gi) {
        const u32 s = gi < glen ? slots[gi] : 0;
        slot_id[gi] = s;
        tok_id[gi] = s >> 3;
    }

    const u8 *gate_tiles = reinterpret_cast<const u8 *>(table[expert]);
    const u8 *up_tiles = reinterpret_cast<const u8 *>(table[64 + expert]);

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;
    const u32 total_pairs = superblocks * 4;

    float g0[4] = {}, g1[4] = {}, u0[4] = {}, u1[4] = {};

    for (u32 p = warp; p < total_pairs; p += 4) {
        const u32 sb = p >> 2;
        const u32 pair = p & 3;
        const u64 off = (static_cast<u64>(rg) * superblocks + sb) * Q4_TILE_BYTES;
        const u8 *gt = gate_tiles + off;
        const u8 *ut = up_tiles + off;
        u32 gr[4], ur[4];
        int8_load4(gt + pair * 512 + lane * 16, gr);
        int8_load4(ut + pair * 512 + lane * 16, ur);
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
        for (u32 half = 0; half < 2; ++half) {
            const u32 g = pair * 2 + half;
            const u32 b = sb * 8 + g;
            const u32 sh = half * 4;
            const u32 ga0 = (gr[0] >> sh) & 0x0f0f0f0fu;
            const u32 ga1 = (gr[1] >> sh) & 0x0f0f0f0fu;
            const u32 ga2 = (gr[2] >> sh) & 0x0f0f0f0fu;
            const u32 ga3 = (gr[3] >> sh) & 0x0f0f0f0fu;
            const u32 ua0 = (ur[0] >> sh) & 0x0f0f0f0fu;
            const u32 ua1 = (ur[1] >> sh) & 0x0f0f0f0fu;
            const u32 ua2 = (ur[2] >> sh) & 0x0f0f0f0fu;
            const u32 ua3 = (ur[3] >> sh) & 0x0f0f0f0fu;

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

            #pragma unroll
            for (u32 gi = 0; gi < 4; ++gi) {
                if (gi >= glen) break;
                const u64 item = static_cast<u64>(tok_id[gi]) * blocks + b;
                const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
                const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
                const float bs = act_scales[item];
                const int gp0 = dp4a_s8(ga0, x0, dp4a_s8(ga2, x1, 0));
                const int gp1 = dp4a_s8(ga1, x0, dp4a_s8(ga3, x1, 0));
                const int up0 = dp4a_s8(ua0, x0, dp4a_s8(ua2, x1, 0));
                const int up1 = dp4a_s8(ua1, x0, dp4a_s8(ua3, x1, 0));
                g0[gi] += static_cast<float>(gp0) * (gsd0 * bs);
                g1[gi] += static_cast<float>(gp1) * (gsd1 * bs);
                u0[gi] += static_cast<float>(up0) * (usd0 * bs);
                u1[gi] += static_cast<float>(up1) * (usd1 * bs);
                if (part == 0) {
                    const float bm = act_sums[item];
                    g0[gi] -= gsm0 * bm;
                    g1[gi] -= gsm1 * bm;
                    u0[gi] -= usm0 * bm;
                    u1[gi] -= usm1 * bm;
                }
            }
        }
    }

    for (u32 gi = 0; gi < glen; ++gi) {
        const float rg0 = reduce_group4_f32(g0[gi]);
        const float rg1 = reduce_group4_f32(g1[gi]);
        const float ru0 = reduce_group4_f32(u0[gi]);
        const float ru1 = reduce_group4_f32(u1[gi]);
        if (part == 0) {
            sh_g[warp][group] = rg0;     sh_g[warp][group + 8] = rg1;
            sh_u[warp][group] = ru0;     sh_u[warp][group + 8] = ru1;
        }
        barrier();
        if (tid < 16 && rg * 16 + tid < rows) {
            const float gv = sh_g[0][tid] + sh_g[1][tid] + sh_g[2][tid] + sh_g[3][tid];
            const float uv = sh_u[0][tid] + sh_u[1][tid] + sh_u[2][tid] + sh_u[3][tid];
            out[static_cast<u64>(slot_id[gi]) * rows + rg * 16 + tid] =
                (gv / (1.0f + exponential(-gv))) * uv;
        }
        if (gi + 1 < glen) barrier();
    }
}

// Deduplicated Q8_0 fused gate + up + SwiGLU dp4a kernel (2 <= count <= 4).
// Grid: [ceil(rows / 16), max_groups, 1], Block: 128 (4 warps x 16 rows).
KERNEL void decode_routed_small_q8_0_swiglu_dp4a(const unsigned long long *table,
                                                 const u32 *plan,
                                                 const u8 *act_digits, const float *act_scales,
                                                 float *out, u32 columns, u32 rows,
                                                 u32 count, u32 max_groups) {
    SHARED float sh_g[4][16];
    SHARED float sh_u[4][16];
    const u32 routes = count * 8;
    const u32 g_idx = block_y();
    if (g_idx >= plan[routes + 3 * max_groups]) return;

    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 expert = plan[routes + 3 * g_idx];
    const u32 start = plan[routes + 3 * g_idx + 1];
    const u32 glen = plan[routes + 3 * g_idx + 2];
    const u32 *slots = plan + start;

    u32 slot_id[4];
    u32 tok_id[4];
    #pragma unroll
    for (u32 gi = 0; gi < 4; ++gi) {
        const u32 s = gi < glen ? slots[gi] : 0;
        slot_id[gi] = s;
        tok_id[gi] = s >> 3;
    }

    const u8 *gate_w = reinterpret_cast<const u8 *>(table[expert]);
    const u8 *up_w = reinterpret_cast<const u8 *>(table[64 + expert]);
    const u32 padded_rows = ((rows + 15) / 16) * 16;
    const u16 *gate_s = reinterpret_cast<const u16 *>(gate_w + static_cast<u64>(padded_rows) * columns);
    const u16 *up_s = reinterpret_cast<const u16 *>(up_w + static_cast<u64>(padded_rows) * columns);

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float g0[4] = {}, g1[4] = {}, u0[4] = {}, u1[4] = {};

    for (u32 b = warp; b < blocks; b += 4) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 ga[4], ua[4];
        int8_load4(gate_w + tile * 512 + lane * 16, ga);
        int8_load4(up_w + tile * 512 + lane * 16, ua);
        const u32 gs = reinterpret_cast<const u32 *>(gate_s)[tile * 8 + group];
        const u32 us = reinterpret_cast<const u32 *>(up_s)[tile * 8 + group];
        const float gs0 = half_value(static_cast<u16>(gs & 0xffffu));
        const float gs1 = half_value(static_cast<u16>(gs >> 16));
        const float us0 = half_value(static_cast<u16>(us & 0xffffu));
        const float us1 = half_value(static_cast<u16>(us >> 16));

        #pragma unroll
        for (u32 gi = 0; gi < 4; ++gi) {
            if (gi >= glen) break;
            const u64 item = static_cast<u64>(tok_id[gi]) * blocks + b;
            const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
            const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
            const float bs = act_scales[item];
            g0[gi] += static_cast<float>(dp4a_s8(ga[0], x0, dp4a_s8(ga[2], x1, 0))) * (gs0 * bs);
            g1[gi] += static_cast<float>(dp4a_s8(ga[1], x0, dp4a_s8(ga[3], x1, 0))) * (gs1 * bs);
            u0[gi] += static_cast<float>(dp4a_s8(ua[0], x0, dp4a_s8(ua[2], x1, 0))) * (us0 * bs);
            u1[gi] += static_cast<float>(dp4a_s8(ua[1], x0, dp4a_s8(ua[3], x1, 0))) * (us1 * bs);
        }
    }

    for (u32 gi = 0; gi < glen; ++gi) {
        const float rg0 = reduce_group4_f32(g0[gi]);
        const float rg1 = reduce_group4_f32(g1[gi]);
        const float ru0 = reduce_group4_f32(u0[gi]);
        const float ru1 = reduce_group4_f32(u1[gi]);
        if (part == 0) {
            sh_g[warp][group] = rg0;     sh_g[warp][group + 8] = rg1;
            sh_u[warp][group] = ru0;     sh_u[warp][group + 8] = ru1;
        }
        barrier();
        if (tid < 16 && rg * 16 + tid < rows) {
            const float gv = sh_g[0][tid] + sh_g[1][tid] + sh_g[2][tid] + sh_g[3][tid];
            const float uv = sh_u[0][tid] + sh_u[1][tid] + sh_u[2][tid] + sh_u[3][tid];
            out[static_cast<u64>(slot_id[gi]) * rows + rg * 16 + tid] =
                (gv / (1.0f + exponential(-gv))) * uv;
        }
        if (gi + 1 < glen) barrier();
    }
}

// Deduplicated Q8_0 down projection dp4a kernel (2 <= count <= 4).
// Grid: [ceil(rows / 16), max_groups, 1], Block: 128 (4 warps x 16 rows).
KERNEL void decode_routed_small_q8_0_dp4a(const unsigned long long *table,
                                          const u32 *plan,
                                          const u8 *act_digits, const float *act_scales,
                                          float *out, u32 columns, u32 rows,
                                          u32 count, u32 max_groups) {
    SHARED float sh_red[4][16];
    const u32 routes = count * 8;
    const u32 g_idx = block_y();
    if (g_idx >= plan[routes + 3 * max_groups]) return;

    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 expert = plan[routes + 3 * g_idx];
    const u32 start = plan[routes + 3 * g_idx + 1];
    const u32 glen = plan[routes + 3 * g_idx + 2];
    const u32 *slots = plan + start;

    u32 slot_id[4];
    #pragma unroll
    for (u32 gi = 0; gi < 4; ++gi) {
        slot_id[gi] = gi < glen ? slots[gi] : 0;
    }

    const u8 *weights = reinterpret_cast<const u8 *>(table[128 + expert]);
    const u32 padded_rows = ((rows + 15) / 16) * 16;
    const u16 *w_scales = reinterpret_cast<const u16 *>(
        weights + static_cast<u64>(padded_rows) * columns);

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float acc0[4] = {}, acc1[4] = {};

    for (u32 b = warp; b < blocks; b += 4) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        const u32 ws = reinterpret_cast<const u32 *>(w_scales)[tile * 8 + group];
        const float ws0 = half_value(static_cast<u16>(ws & 0xffffu));
        const float ws1 = half_value(static_cast<u16>(ws >> 16));

        #pragma unroll
        for (u32 gi = 0; gi < 4; ++gi) {
            if (gi >= glen) break;
            const u64 item = static_cast<u64>(slot_id[gi]) * blocks + b;
            const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
            const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
            const float bs = act_scales[item];
            acc0[gi] += static_cast<float>(dp4a_s8(a[0], x0, dp4a_s8(a[2], x1, 0))) * (ws0 * bs);
            acc1[gi] += static_cast<float>(dp4a_s8(a[1], x0, dp4a_s8(a[3], x1, 0))) * (ws1 * bs);
        }
    }

    for (u32 gi = 0; gi < glen; ++gi) {
        const float r0 = reduce_group4_f32(acc0[gi]);
        const float r1 = reduce_group4_f32(acc1[gi]);
        if (part == 0) {
            sh_red[warp][group] = r0;
            sh_red[warp][group + 8] = r1;
        }
        barrier();
        if (tid < 16 && rg * 16 + tid < rows) {
            out[static_cast<u64>(slot_id[gi]) * rows + rg * 16 + tid] =
                sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
        }
        if (gi + 1 < glen) barrier();
    }
}

// Deduplicated Q5_0 down projection dp4a kernel (2 <= count <= 4, 4 rows/CTA).
// Grid: [ceil(rows / 4), max_groups, 1], Block: 128.
KERNEL void decode_routed_small_q5_0_dp4a(const unsigned long long *table,
                                          const u32 *plan,
                                          const u8 *act_digits, const float *act_scales,
                                          float *out, u32 columns, u32 rows,
                                          u32 count, u32 max_groups) {
    const u32 routes = count * 8;
    const u32 g_idx = block_y();
    if (g_idx >= plan[routes + 3 * max_groups]) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;

    const u32 expert = plan[routes + 3 * g_idx];
    const u32 start = plan[routes + 3 * g_idx + 1];
    const u32 glen = plan[routes + 3 * g_idx + 2];
    const u32 *slots = plan + start;

    u32 slot_id[4];
    #pragma unroll
    for (u32 gi = 0; gi < 4; ++gi) {
        slot_id[gi] = gi < glen ? slots[gi] : 0;
    }

    const u8 *weights = reinterpret_cast<const u8 *>(table[128 + expert]);
    const u32 blocks = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * blocks * 22;

    float acc[4] = {};
    for (u32 b = lane; b < blocks; b += 32) {
        const u8 *blk = row_ptr + b * 22;
        const float ws = half_value(encoded_u16(blk));
        u32 w4[8];
        #pragma unroll
        for (u32 j = 0; j < 8; ++j) {
            w4[j] = load_q5_0_i8x4(blk, j * 4);
        }
        #pragma unroll
        for (u32 gi = 0; gi < 4; ++gi) {
            if (gi >= glen) break;
            const u64 item = static_cast<u64>(slot_id[gi]) * blocks + b;
            const u8 *xd = act_digits + item * 32;
            int dot = 0;
            #pragma unroll
            for (u32 j = 0; j < 8; ++j) {
                dot = dp4a_s8(w4[j], *reinterpret_cast<const u32 *>(xd + j * 4), dot);
            }
            acc[gi] += static_cast<float>(dot) * (ws * act_scales[item]);
        }
    }
    for (u32 gi = 0; gi < glen; ++gi) {
        const float sum = warp_sum(acc[gi]);
        if (lane == 0) out[static_cast<u64>(slot_id[gi]) * rows + row] = sum;
    }
}
