// Direct raw GGUF Q5_K and Q6_K single-token (count == 1) dp4a GEMV kernels.
// Keeps huge output heads (e.g. 248,320 rows) in compact native GGUF storage
// without panel inflation while streaming at full memory bandwidth.
#pragma once
#include "projection/balanced_decode.cuh"

DEVICE u32 load_u32_h(const u8 *p) {
    const u16 *h = reinterpret_cast<const u16 *>(p);
    return static_cast<u32>(h[0]) | (static_cast<u32>(h[1]) << 16);
}

// Converts 4 packed unsigned 6-bit Q6_K codes (0..63) to signed i8 (-32..31) in place.
DEVICE u32 q6_u6_to_s8x4(u32 u) {
    return (u & 0x1f1f1f1fu) | (((~u) & 0x20202020u) * 7u);
}

// 1 warp per output row, 4 rows/CTA, zero shared memory, zero CTA barriers.
// Operates directly on raw GGUF Q5_K (176 B per 256-column superblock).
// Grid: [ceil(rows / 4), 1, 1], Block: 128.
KERNEL void decode_q5_k_dp4a(const u8 *weights, const u8 *act_digits,
                             const float *act_scales, const float *act_sums,
                             float *out, u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;

    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 shift = (group & 1) * 4;
    const u32 superblocks = columns / 256;
    const u8 *row_ptr = weights + static_cast<u64>(row) * superblocks * 176;

    float acc = 0.0f;
    for (u32 sb = 0; sb < superblocks; ++sb) {
        const u8 *block = row_ptr + static_cast<u64>(sb) * 176;
        const u8 *qs_ptr = block + 48 + (group >> 1) * 32 + part * 8;
        const u8 *qh_ptr = block + 16 + part * 8;

        const u32 qs0 = *reinterpret_cast<const u32 *>(qs_ptr);
        const u32 qs1 = *reinterpret_cast<const u32 *>(qs_ptr + 4);
        const u32 qh0 = *reinterpret_cast<const u32 *>(qh_ptr);
        const u32 qh1 = *reinterpret_cast<const u32 *>(qh_ptr + 4);

        const u32 w0 = ((qs0 >> shift) & 0x0f0f0f0fu) | (((qh0 >> group) & 0x01010101u) << 4);
        const u32 w1 = ((qs1 >> shift) & 0x0f0f0f0fu) | (((qh1 >> group) & 0x01010101u) << 4);

        const u32 b = sb * 8 + group;
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 8);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 8 + 4);

        int dot = warp_sum_4(dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0)));
        if (part == 0) {
            const float d = half_value(*reinterpret_cast<const u16 *>(block));
            const float dmin = half_value(*reinterpret_cast<const u16 *>(block + 2));
            u32 slope, offset;
            q4_group_factors(block + 4, group, slope, offset);
            acc += static_cast<float>(dot) * (d * static_cast<float>(slope) * act_scales[b])
                 - (dmin * static_cast<float>(offset)) * act_sums[b];
        }
    }

    acc += shuffle_xor(acc, 4);
    acc += shuffle_xor(acc, 8);
    acc += shuffle_xor(acc, 16);
    if (lane == 0) out[row] = acc;
}

// 1 warp per output row, 4 rows/CTA, zero shared memory, zero CTA barriers.
// Processes 2 superblocks per warp in parallel (16 lanes/sb, 0 duplicate ql/qh
// loads and 0 inner-loop shuffles) on raw GGUF Q6_K (210 B/superblock).
// Grid: [ceil(rows / 4), 1, 1], Block: 128.
KERNEL void decode_q6_k_raw_dp4a(const u8 *weights, const u8 *act_digits,
                                 const float *act_scales, float *out,
                                 u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;

    const u32 sb_half = lane >> 4;    // 0 or 1 -> 2 superblocks in parallel
    const u32 sb_lane = lane & 15;    // 0..15 within a 256-col superblock
    const u32 half128 = sb_lane >> 3; // 0 or 1
    const u32 k_grp = sb_lane & 7;    // 0..7 -> 4 contiguous elements per plane
    const u32 sub = k_grp >> 2;       // 0 or 1 (sub-block of 16)
    const u32 superblocks = columns / 256;
    const u8 *row_ptr = weights + static_cast<u64>(row) * superblocks * 210;

    float acc = 0.0f;
    for (u32 sb = sb_half; sb < superblocks; sb += 2) {
        const u8 *block = row_ptr + static_cast<u64>(sb) * 210;
        const u32 ql_lo = load_u32_h(block + half128 * 64 + k_grp * 4);
        const u32 ql_hi = load_u32_h(block + half128 * 64 + 32 + k_grp * 4);
        const u32 qh = load_u32_h(block + 128 + half128 * 32 + k_grp * 4);

        const u32 w0 = q6_u6_to_s8x4((ql_lo & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
        const u32 w1 = q6_u6_to_s8x4((ql_hi & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
        const u32 w2 = q6_u6_to_s8x4(((ql_lo >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
        const u32 w3 = q6_u6_to_s8x4(((ql_hi >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));

        const u32 b0 = sb * 8 + half128 * 4;
        const u8 *sc_ptr = block + 192 + half128 * 8 + sub;
        const u32 k_off = k_grp * 4;
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + (b0 + 0) * 32 + k_off);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + (b0 + 1) * 32 + k_off);
        const u32 x2 = *reinterpret_cast<const u32 *>(act_digits + (b0 + 2) * 32 + k_off);
        const u32 x3 = *reinterpret_cast<const u32 *>(act_digits + (b0 + 3) * 32 + k_off);

        const int d0 = dp4a_s8(w0, x0, 0);
        const int d1 = dp4a_s8(w1, x1, 0);
        const int d2 = dp4a_s8(w2, x2, 0);
        const int d3 = dp4a_s8(w3, x3, 0);

        float sb_acc = static_cast<float>(d0) * (static_cast<float>(static_cast<i8>(sc_ptr[0])) * act_scales[b0 + 0]);
        sb_acc += static_cast<float>(d1) * (static_cast<float>(static_cast<i8>(sc_ptr[2])) * act_scales[b0 + 1]);
        sb_acc += static_cast<float>(d2) * (static_cast<float>(static_cast<i8>(sc_ptr[4])) * act_scales[b0 + 2]);
        sb_acc += static_cast<float>(d3) * (static_cast<float>(static_cast<i8>(sc_ptr[6])) * act_scales[b0 + 3]);

        const float d = half_value(*reinterpret_cast<const u16 *>(block + 208));
        acc += d * sb_acc;
    }

    acc = warp_sum(acc);
    if (lane == 0) out[row] = acc;
}

// Single-token (count == 1) fused routed MoE Q4_K gate + up + SwiGLU dp4a GEMV.
// Grid: [rows / 16, 8, 1], Block: 128 (4 warps x 16 rows).
KERNEL void decode_routed_q4_k_swiglu_dp4a(const unsigned long long *table,
                                           const float *router,
                                           const u8 *act_digits, const float *act_scales,
                                           const float *act_sums, float *out,
                                           u32 columns, u32 rows) {
    SHARED float sh_g[4][16];
    SHARED float sh_u[4][16];
    const u32 rg = block_x();
    const u32 global_slot = block_y();
    const u32 tok = global_slot >> 3;
    const u32 slot = global_slot & 7;
    if (rg * 16 >= rows) return;

    const u32 expert = static_cast<u32>(router[tok * 64 + slot]);
    const u8 *gate_tiles = reinterpret_cast<const u8 *>(table[expert]);
    const u8 *up_tiles = reinterpret_cast<const u8 *>(table[64 + expert]);
    const u8 *tok_digits = act_digits + static_cast<u64>(tok) * columns;
    const float *tok_scales = act_scales + static_cast<u64>(tok) * (columns / 32);
    const float *tok_sums = act_sums + static_cast<u64>(tok) * (columns / 32);

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 total_pairs = superblocks * 4;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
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
            const u32 shift = half * 4;
            const u32 x0 = *reinterpret_cast<const u32 *>(tok_digits + b * 32 + part * 4);
            const u32 x1 = *reinterpret_cast<const u32 *>(tok_digits + b * 32 + 16 + part * 4);
            const int gp0 = dp4a_s8((gr[0] >> shift) & 0x0f0f0f0fu, x0,
                            dp4a_s8((gr[2] >> shift) & 0x0f0f0f0fu, x1, 0));
            const int gp1 = dp4a_s8((gr[1] >> shift) & 0x0f0f0f0fu, x0,
                            dp4a_s8((gr[3] >> shift) & 0x0f0f0f0fu, x1, 0));
            const int up0 = dp4a_s8((ur[0] >> shift) & 0x0f0f0f0fu, x0,
                            dp4a_s8((ur[2] >> shift) & 0x0f0f0f0fu, x1, 0));
            const int up1 = dp4a_s8((ur[1] >> shift) & 0x0f0f0f0fu, x0,
                            dp4a_s8((ur[3] >> shift) & 0x0f0f0f0fu, x1, 0));
            const float bs = tok_scales[b];
            const u32 gf0 = gfac[g * 16 + group], gf1 = gfac[g * 16 + group + 8];
            const u32 uf0 = ufac[g * 16 + group], uf1 = ufac[g * 16 + group + 8];
            g0 += static_cast<float>(gp0) * (gd0 * static_cast<float>(gf0 & 63u) * bs);
            g1 += static_cast<float>(gp1) * (gd1 * static_cast<float>(gf1 & 63u) * bs);
            u0 += static_cast<float>(up0) * (ud0 * static_cast<float>(uf0 & 63u) * bs);
            u1 += static_cast<float>(up1) * (ud1 * static_cast<float>(uf1 & 63u) * bs);
            if (part == 0) {
                const float bm = tok_sums[b];
                g0 -= (gm0 * static_cast<float>((gf0 >> 6) & 63u)) * bm;
                g1 -= (gm1 * static_cast<float>((gf1 >> 6) & 63u)) * bm;
                u0 -= (um0 * static_cast<float>((uf0 >> 6) & 63u)) * bm;
                u1 -= (um1 * static_cast<float>((uf1 >> 6) & 63u)) * bm;
            }
        }
    }

    g0 = reduce_group4_f32(g0); g1 = reduce_group4_f32(g1);
    u0 = reduce_group4_f32(u0); u1 = reduce_group4_f32(u1);
    if (part == 0) {
        sh_g[warp][group] = g0; sh_g[warp][group + 8] = g1;
        sh_u[warp][group] = u0; sh_u[warp][group + 8] = u1;
    }
    barrier();
    if (tid < 16 && rg * 16 + tid < rows) {
        const float gv = sh_g[0][tid] + sh_g[1][tid] + sh_g[2][tid] + sh_g[3][tid];
        const float uv = sh_u[0][tid] + sh_u[1][tid] + sh_u[2][tid] + sh_u[3][tid];
        out[static_cast<u64>(global_slot) * rows + rg * 16 + tid] =
            (gv / (1.0f + exponential(-gv))) * uv;
    }
}

// Routed MoE Q8_0 fused gate + up + SwiGLU dp4a GEMV (count <= 4).
// Grid: [ceil(rows / 16), count * 8, 1], Block: 128 (4 warps x 16 rows).
KERNEL void decode_routed_q8_0_swiglu_dp4a(const unsigned long long *table,
                                           const float *router,
                                           const u8 *act_digits, const float *act_scales,
                                           float *out, u32 columns, u32 rows) {
    const u32 global_slot = block_y();
    const u32 tok = global_slot >> 3;
    const u32 slot = global_slot & 7;
    const u32 expert = static_cast<u32>(router[tok * 64 + slot]);
    const u8 *gate_w = reinterpret_cast<const u8 *>(table[expert]);
    const u8 *up_w = reinterpret_cast<const u8 *>(table[64 + expert]);
    const u32 padded_rows = ((rows + 15) / 16) * 16;
    const u16 *gate_s = reinterpret_cast<const u16 *>(
        gate_w + static_cast<u64>(padded_rows) * columns);
    const u16 *up_s = reinterpret_cast<const u16 *>(
        up_w + static_cast<u64>(padded_rows) * columns);
    const u32 blocks = columns / 32;
    decode_q8_0_swiglu_tile(gate_w, gate_s, up_w, up_s,
                            act_digits + static_cast<u64>(tok) * columns,
                            act_scales + static_cast<u64>(tok) * blocks,
                            out + static_cast<u64>(global_slot) * rows, columns, rows, block_x());
}

// Single-token (count == 1) routed MoE Q8_0 down projection dp4a GEMV.
// Grid: [ceil(rows / 16), 8, 1], Block: 128 (4 warps x 16 rows).
KERNEL void decode_routed_q8_0_dp4a(const unsigned long long *table,
                                    const float *router,
                                    const u8 *act_digits, const float *act_scales,
                                    float *out, u32 columns, u32 rows) {
    const u32 global_slot = block_y();
    const u32 tok = global_slot >> 3;
    const u32 slot = global_slot & 7;
    const u32 expert = static_cast<u32>(router[tok * 64 + slot]);
    const u8 *weights = reinterpret_cast<const u8 *>(table[128 + expert]);
    const u32 padded_rows = ((rows + 15) / 16) * 16;
    const u16 *w_scales = reinterpret_cast<const u16 *>(
        weights + static_cast<u64>(padded_rows) * columns);
    const u32 blocks = columns / 32;
    decode_q8_0_tile(weights, w_scales,
                     act_digits + static_cast<u64>(global_slot) * columns,
                     act_scales + static_cast<u64>(global_slot) * blocks,
                     out + static_cast<u64>(global_slot) * rows, columns, rows, block_x());
}

// Single-token (count == 1) routed MoE Q5_0 down projection dp4a GEMV.
// 1 warp per row, 4 rows/CTA, zero shared memory, zero CTA barriers.
// Grid: [ceil(rows / 4), 8, 1], Block: 128.
KERNEL void decode_routed_q5_0_dp4a(const unsigned long long *table,
                                    const float *router,
                                    const u8 *act_digits, const float *act_scales,
                                    float *out, u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;

    const u32 global_slot = block_y();
    const u32 tok = global_slot >> 3;
    const u32 slot = global_slot & 7;
    const u32 expert = static_cast<u32>(router[tok * 64 + slot]);
    const u8 *weights = reinterpret_cast<const u8 *>(table[128 + expert]);
    const u32 blocks = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * blocks * 22;
    const u8 *x_dig = act_digits + static_cast<u64>(global_slot) * columns;
    const float *x_sc = act_scales + static_cast<u64>(global_slot) * blocks;

    float acc = 0.0f;
    for (u32 b = lane; b < blocks; b += 32) {
        const u8 *blk = row_ptr + b * 22;
        int dot = 0;
        #pragma unroll
        for (u32 k = 0; k < 32; k += 4) {
            const u32 w4 = load_q5_0_i8x4(blk, k);
            const u32 x4 = *reinterpret_cast<const u32 *>(x_dig + b * 32 + k);
            dot = dp4a_s8(w4, x4, dot);
        }
        acc += static_cast<float>(dot) * (half_value(encoded_u16(blk)) * x_sc[b]);
    }
    acc = warp_sum(acc);
    if (lane == 0) out[static_cast<u64>(global_slot) * rows + row] = acc;
}

// 128-bit coalesced BF16 routed MoE fused gate + up + SwiGLU (count <= 2, 4 rows/CTA).
// Grid: [ceil(inner / 4), count * 8, 1], Block: 128.
KERNEL void decode_routed_bf16_swiglu(const unsigned long long *table, const float *router,
                                      const float *input, float *out,
                                      u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;
    const u32 global_slot = block_y();
    const u32 tok = global_slot >> 3;
    const u32 slot = global_slot & 7;
    const u32 expert = static_cast<u32>(router[tok * 64 + slot]);
    const u8 *g_row = reinterpret_cast<const u8 *>(table[expert]) + static_cast<u64>(row) * columns * 2;
    const u8 *u_row = reinterpret_cast<const u8 *>(table[64 + expert]) + static_cast<u64>(row) * columns * 2;
    const float *x = input + static_cast<u64>(tok) * columns;
    float g = 0.0f, u = 0.0f;
    for (u32 k = lane * 8; k < columns; k += 256) {
        u32 gw[4], uw[4];
        int8_load4(g_row + static_cast<u64>(k) * 2, gw);
        int8_load4(u_row + static_cast<u64>(k) * 2, uw);
        const F32x4 x0 = *reinterpret_cast<const F32x4 *>(x + k);
        const F32x4 x1 = *reinterpret_cast<const F32x4 *>(x + k + 4);
        g += encoded_bfloat(static_cast<u16>(gw[0] & 0xffffu)) * x0[0]
           + encoded_bfloat(static_cast<u16>(gw[0] >> 16))     * x0[1]
           + encoded_bfloat(static_cast<u16>(gw[1] & 0xffffu)) * x0[2]
           + encoded_bfloat(static_cast<u16>(gw[1] >> 16))     * x0[3]
           + encoded_bfloat(static_cast<u16>(gw[2] & 0xffffu)) * x1[0]
           + encoded_bfloat(static_cast<u16>(gw[2] >> 16))     * x1[1]
           + encoded_bfloat(static_cast<u16>(gw[3] & 0xffffu)) * x1[2]
           + encoded_bfloat(static_cast<u16>(gw[3] >> 16))     * x1[3];
        u += encoded_bfloat(static_cast<u16>(uw[0] & 0xffffu)) * x0[0]
           + encoded_bfloat(static_cast<u16>(uw[0] >> 16))     * x0[1]
           + encoded_bfloat(static_cast<u16>(uw[1] & 0xffffu)) * x0[2]
           + encoded_bfloat(static_cast<u16>(uw[1] >> 16))     * x0[3]
           + encoded_bfloat(static_cast<u16>(uw[2] & 0xffffu)) * x1[0]
           + encoded_bfloat(static_cast<u16>(uw[2] >> 16))     * x1[1]
           + encoded_bfloat(static_cast<u16>(uw[3] & 0xffffu)) * x1[2]
           + encoded_bfloat(static_cast<u16>(uw[3] >> 16))     * x1[3];
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0) {
        out[static_cast<u64>(global_slot) * rows + row] = (g / (1.0f + exponential(-g))) * u;
    }
}

// 128-bit coalesced BF16 routed MoE down projection (count <= 2, 4 rows/CTA).
// Grid: [ceil(width / 4), count * 8, 1], Block: 128.
KERNEL void decode_routed_bf16_down(const unsigned long long *table, const float *router,
                                    const float *input, float *out,
                                    u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;
    const u32 global_slot = block_y();
    const u32 tok = global_slot >> 3;
    const u32 slot = global_slot & 7;
    const u32 expert = static_cast<u32>(router[tok * 64 + slot]);
    const u8 *d_row = reinterpret_cast<const u8 *>(table[128 + expert]) + static_cast<u64>(row) * columns * 2;
    const float *x = input + static_cast<u64>(global_slot) * columns;
    float sum = 0.0f;
    for (u32 k = lane * 8; k < columns; k += 256) {
        u32 w4[4];
        int8_load4(d_row + static_cast<u64>(k) * 2, w4);
        const F32x4 x0 = *reinterpret_cast<const F32x4 *>(x + k);
        const F32x4 x1 = *reinterpret_cast<const F32x4 *>(x + k + 4);
        sum += encoded_bfloat(static_cast<u16>(w4[0] & 0xffffu)) * x0[0]
             + encoded_bfloat(static_cast<u16>(w4[0] >> 16))     * x0[1]
             + encoded_bfloat(static_cast<u16>(w4[1] & 0xffffu)) * x0[2]
             + encoded_bfloat(static_cast<u16>(w4[1] >> 16))     * x0[3]
             + encoded_bfloat(static_cast<u16>(w4[2] & 0xffffu)) * x1[0]
             + encoded_bfloat(static_cast<u16>(w4[2] >> 16))     * x1[1]
             + encoded_bfloat(static_cast<u16>(w4[3] & 0xffffu)) * x1[2]
             + encoded_bfloat(static_cast<u16>(w4[3] >> 16))     * x1[3];
    }
    sum = warp_sum(sum);
    if (lane == 0) out[static_cast<u64>(global_slot) * rows + row] = sum;
}

// 128-bit coalesced BF16 GEMV (4 warps x 1 row = 4 rows/CTA, 256 cols/iter/warp).
// Grid: [ceil(rows / 4), 1, 1], Block: 128.
KERNEL void decode_bf16_vec(const u8 *weights, const float *input, float *out,
                            u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;

    const u8 *row_ptr = weights + static_cast<u64>(row) * columns * 2;
    float sum = 0.0f;
    for (u32 k = lane * 8; k < columns; k += 256) {
        u32 w4[4];
        int8_load4(row_ptr + static_cast<u64>(k) * 2, w4);
        const F32x4 x0 = *reinterpret_cast<const F32x4 *>(input + k);
        const F32x4 x1 = *reinterpret_cast<const F32x4 *>(input + k + 4);
        sum += encoded_bfloat(static_cast<u16>(w4[0] & 0xffffu)) * x0[0]
             + encoded_bfloat(static_cast<u16>(w4[0] >> 16))     * x0[1]
             + encoded_bfloat(static_cast<u16>(w4[1] & 0xffffu)) * x0[2]
             + encoded_bfloat(static_cast<u16>(w4[1] >> 16))     * x0[3]
             + encoded_bfloat(static_cast<u16>(w4[2] & 0xffffu)) * x1[0]
             + encoded_bfloat(static_cast<u16>(w4[2] >> 16))     * x1[1]
             + encoded_bfloat(static_cast<u16>(w4[3] & 0xffffu)) * x1[2]
             + encoded_bfloat(static_cast<u16>(w4[3] >> 16))     * x1[3];
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}

// Variable-warp split-K F32x4 coalesced GEMV (1 row/CTA, ideal for small F32 beta/alpha).
// Grid: [rows, 1, 1], Block: 128 / 256 / 512.
KERNEL void decode_f32_vec(const float *weights, const float *input, float *out,
                           u32 columns, u32 rows) {
    SHARED float sh_red[16];
    const u32 row = block_x();
    if (row >= rows) return;
    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const float *rp = weights + static_cast<u64>(row) * columns;
    const u32 stride = block_size() * 4;
    float sum = 0.0f;
    for (u32 k = tid * 4; k < columns; k += stride) {
        const F32x4 w = *reinterpret_cast<const F32x4 *>(rp + k);
        const F32x4 x = *reinterpret_cast<const F32x4 *>(input + k);
        sum += w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
    }
    sum = warp_sum(sum);
    if (lane == 0) sh_red[warp] = sum;
    barrier();
    if (tid == 0) {
        float total = 0.0f;
        for (u32 w = 0; w < warps; ++w) total += sh_red[w];
        out[row] = total;
    }
}
