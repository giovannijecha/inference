// Vectorized single-token (count == 1) CUDA balanced decode kernels on sm_120:
// Variable-warp (128/256/512 threads) hoisted-shuffle dp4a GEMV for Q4_K panels
// (+ fused SwiGLU), Q8_0 (+ group4 + fused SwiGLU), Q6_K panels, plus 128-bit
// coalesced BF16 and F32 GEMV.
#pragma once
#include "projection/balanced_bf16.cuh"
#include "projection/balanced_mmq.cuh"

DEVICE int dp4a_s8(u32 a, u32 b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

DEVICE int warp_sum_4(int v) {
    v += static_cast<int>(int8_shuffle_xor(static_cast<u32>(v), 1));
    v += static_cast<int>(int8_shuffle_xor(static_cast<u32>(v), 2));
    return v;
}

DEVICE float reduce_group4_f32(float v) {
    v += shuffle_xor(v, 1);
    v += shuffle_xor(v, 2);
    return v;
}

// Pair-split hoisted-shuffle dp4a GEMV for packed Q4_K panels (16 rows/CTA).
// Splits across total_pairs = (columns / 256) * 4 for exact 8/16-warp balance.
// Grid: [rows / 16, 1, 1], Block: 128 / 256 / 512.
KERNEL void decode_q4_k_dp4a(const u8 *q4_tiles, const u8 *act_digits,
                             const float *act_scales, const float *act_sums,
                             float *out, u32 columns, u32 rows) {
    SHARED float sh_red[16][16];
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 total_pairs = superblocks * 4;

    float acc0 = 0.0f, acc1 = 0.0f;

    if ((superblocks & (warps - 1)) == 0) {
        for (u32 sb = warp; sb < superblocks; sb += warps) {
            const u8 *tile = q4_tiles
                + (static_cast<u64>(rg) * superblocks + sb) * Q4_TILE_BYTES;
            const u32 dm0 = *reinterpret_cast<const u32 *>(tile + 2048 + group * 4);
            const u32 dm1 = *reinterpret_cast<const u32 *>(tile + 2048 + (group + 8) * 4);
            const u16 *fac = reinterpret_cast<const u16 *>(tile + 2112);
            float sa0 = 0.0f, sa1 = 0.0f, sm0 = 0.0f, sm1 = 0.0f;

            #pragma unroll
            for (u32 pair = 0; pair < 4; ++pair) {
                u32 raw[4];
                int8_load4(tile + pair * 512 + lane * 16, raw);
                #pragma unroll
                for (u32 half = 0; half < 2; ++half) {
                    const u32 g = pair * 2 + half;
                    const u32 b = sb * 8 + g;
                    const u32 shift = half * 4;
                    const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
                    const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
                    const int p0 = dp4a_s8((raw[0] >> shift) & 0x0f0f0f0fu, x0,
                                   dp4a_s8((raw[2] >> shift) & 0x0f0f0f0fu, x1, 0));
                    const int p1 = dp4a_s8((raw[1] >> shift) & 0x0f0f0f0fu, x0,
                                   dp4a_s8((raw[3] >> shift) & 0x0f0f0f0fu, x1, 0));
                    const u32 f0 = fac[g * 16 + group];
                    const u32 f1 = fac[g * 16 + group + 8];
                    const float bs = act_scales[b];
                    sa0 += static_cast<float>(p0) * (static_cast<float>(f0 & 63u) * bs);
                    sa1 += static_cast<float>(p1) * (static_cast<float>(f1 & 63u) * bs);
                    if (part == 0) {
                        const float bm = act_sums[b];
                        sm0 += static_cast<float>((f0 >> 6) & 63u) * bm;
                        sm1 += static_cast<float>((f1 >> 6) & 63u) * bm;
                    }
                }
            }
            acc0 += half_value(static_cast<u16>(dm0 & 0xffffu)) * sa0
                  - half_value(static_cast<u16>(dm0 >> 16)) * sm0;
            acc1 += half_value(static_cast<u16>(dm1 & 0xffffu)) * sa1
                  - half_value(static_cast<u16>(dm1 >> 16)) * sm1;
        }
    } else {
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
                const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
                const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
                const int p0 = dp4a_s8((raw[0] >> shift) & 0x0f0f0f0fu, x0,
                               dp4a_s8((raw[2] >> shift) & 0x0f0f0f0fu, x1, 0));
                const int p1 = dp4a_s8((raw[1] >> shift) & 0x0f0f0f0fu, x0,
                               dp4a_s8((raw[3] >> shift) & 0x0f0f0f0fu, x1, 0));
                const u32 f0 = fac[g * 16 + group];
                const u32 f1 = fac[g * 16 + group + 8];
                const float bs = act_scales[b];
                acc0 += static_cast<float>(p0) * (d0 * static_cast<float>(f0 & 63u) * bs);
                acc1 += static_cast<float>(p1) * (d1 * static_cast<float>(f1 & 63u) * bs);
                if (part == 0) {
                    const float bm = act_sums[b];
                    acc0 -= (m0 * static_cast<float>((f0 >> 6) & 63u)) * bm;
                    acc1 -= (m1 * static_cast<float>((f1 >> 6) & 63u)) * bm;
                }
            }
        }
    }

    acc0 = reduce_group4_f32(acc0);
    acc1 = reduce_group4_f32(acc1);
    if (part == 0) {
        sh_red[warp][group] = acc0;
        sh_red[warp][group + 8] = acc1;
    }
    barrier();
    if (tid < 16 && rg * 16 + tid < rows) {
        float sum = 0.0f;
        for (u32 w = 0; w < warps; ++w) sum += sh_red[w][tid];
        out[rg * 16 + tid] = sum;
    }
}

// Fused Q4_K gate + up SwiGLU decode (silu(gate) * up) with hoisted shuffles.
// Grid: [rows / 16, 1, 1], Block: 128 / 256 / 512.
KERNEL void decode_q4_k_swiglu_dp4a(const u8 *gate_tiles, const u8 *up_tiles,
                                    const u8 *act_digits, const float *act_scales,
                                    const float *act_sums, float *out,
                                    u32 columns, u32 rows) {
    SHARED float sh_g[16][16];
    SHARED float sh_u[16][16];
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 total_pairs = superblocks * 4;

    float g0 = 0.0f, g1 = 0.0f, u0_acc = 0.0f, u1_acc = 0.0f;

    if ((superblocks & (warps - 1)) == 0) {
        for (u32 sb = warp; sb < superblocks; sb += warps) {
            const u64 off = (static_cast<u64>(rg) * superblocks + sb) * Q4_TILE_BYTES;
            const u8 *gt = gate_tiles + off;
            const u8 *ut = up_tiles + off;
            const u16 *gfac = reinterpret_cast<const u16 *>(gt + 2112);
            const u16 *ufac = reinterpret_cast<const u16 *>(ut + 2112);
            float ga0 = 0.0f, ga1 = 0.0f, gm0 = 0.0f, gm1 = 0.0f;
            float ua0 = 0.0f, ua1 = 0.0f, um0 = 0.0f, um1 = 0.0f;
            #pragma unroll
            for (u32 pair = 0; pair < 4; ++pair) {
                u32 gr[4], ur[4];
                int8_load4(gt + pair * 512 + lane * 16, gr);
                int8_load4(ut + pair * 512 + lane * 16, ur);
                #pragma unroll
                for (u32 half = 0; half < 2; ++half) {
                    const u32 g = pair * 2 + half;
                    const u32 b = sb * 8 + g;
                    const u32 shift = half * 4;
                    const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
                    const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
                    const int gp0 = dp4a_s8((gr[0] >> shift) & 0x0f0f0f0fu, x0,
                                    dp4a_s8((gr[2] >> shift) & 0x0f0f0f0fu, x1, 0));
                    const int gp1 = dp4a_s8((gr[1] >> shift) & 0x0f0f0f0fu, x0,
                                    dp4a_s8((gr[3] >> shift) & 0x0f0f0f0fu, x1, 0));
                    const int up0 = dp4a_s8((ur[0] >> shift) & 0x0f0f0f0fu, x0,
                                    dp4a_s8((ur[2] >> shift) & 0x0f0f0f0fu, x1, 0));
                    const int up1 = dp4a_s8((ur[1] >> shift) & 0x0f0f0f0fu, x0,
                                    dp4a_s8((ur[3] >> shift) & 0x0f0f0f0fu, x1, 0));
                    const float bs = act_scales[b];
                    const u32 gf0 = gfac[g * 16 + group], gf1 = gfac[g * 16 + group + 8];
                    const u32 uf0 = ufac[g * 16 + group], uf1 = ufac[g * 16 + group + 8];
                    ga0 += static_cast<float>(gp0) * (static_cast<float>(gf0 & 63u) * bs);
                    ga1 += static_cast<float>(gp1) * (static_cast<float>(gf1 & 63u) * bs);
                    ua0 += static_cast<float>(up0) * (static_cast<float>(uf0 & 63u) * bs);
                    ua1 += static_cast<float>(up1) * (static_cast<float>(uf1 & 63u) * bs);
                    if (part == 0) {
                        const float bm = act_sums[b];
                        gm0 += static_cast<float>((gf0 >> 6) & 63u) * bm;
                        gm1 += static_cast<float>((gf1 >> 6) & 63u) * bm;
                        um0 += static_cast<float>((uf0 >> 6) & 63u) * bm;
                        um1 += static_cast<float>((uf1 >> 6) & 63u) * bm;
                    }
                }
            }
            const u32 gdm0 = *reinterpret_cast<const u32 *>(gt + 2048 + group * 4);
            const u32 gdm1 = *reinterpret_cast<const u32 *>(gt + 2048 + (group + 8) * 4);
            const u32 udm0 = *reinterpret_cast<const u32 *>(ut + 2048 + group * 4);
            const u32 udm1 = *reinterpret_cast<const u32 *>(ut + 2048 + (group + 8) * 4);
            g0 += half_value(static_cast<u16>(gdm0 & 0xffffu)) * ga0 - half_value(static_cast<u16>(gdm0 >> 16)) * gm0;
            g1 += half_value(static_cast<u16>(gdm1 & 0xffffu)) * ga1 - half_value(static_cast<u16>(gdm1 >> 16)) * gm1;
            u0_acc += half_value(static_cast<u16>(udm0 & 0xffffu)) * ua0 - half_value(static_cast<u16>(udm0 >> 16)) * um0;
            u1_acc += half_value(static_cast<u16>(udm1 & 0xffffu)) * ua1 - half_value(static_cast<u16>(udm1 >> 16)) * um1;
        }
    } else {
        for (u32 p = warp; p < total_pairs; p += warps) {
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
                const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
                const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
                const int gp0 = dp4a_s8((gr[0] >> shift) & 0x0f0f0f0fu, x0, dp4a_s8((gr[2] >> shift) & 0x0f0f0f0fu, x1, 0));
                const int gp1 = dp4a_s8((gr[1] >> shift) & 0x0f0f0f0fu, x0, dp4a_s8((gr[3] >> shift) & 0x0f0f0f0fu, x1, 0));
                const int up0 = dp4a_s8((ur[0] >> shift) & 0x0f0f0f0fu, x0, dp4a_s8((ur[2] >> shift) & 0x0f0f0f0fu, x1, 0));
                const int up1 = dp4a_s8((ur[1] >> shift) & 0x0f0f0f0fu, x0, dp4a_s8((ur[3] >> shift) & 0x0f0f0f0fu, x1, 0));
                const float bs = act_scales[b];
                const u32 gf0 = gfac[g * 16 + group], gf1 = gfac[g * 16 + group + 8];
                const u32 uf0 = ufac[g * 16 + group], uf1 = ufac[g * 16 + group + 8];
                g0 += static_cast<float>(gp0) * (gd0 * static_cast<float>(gf0 & 63u) * bs);
                g1 += static_cast<float>(gp1) * (gd1 * static_cast<float>(gf1 & 63u) * bs);
                u0_acc += static_cast<float>(up0) * (ud0 * static_cast<float>(uf0 & 63u) * bs);
                u1_acc += static_cast<float>(up1) * (ud1 * static_cast<float>(uf1 & 63u) * bs);
                if (part == 0) {
                    const float bm = act_sums[b];
                    g0 -= (gm0 * static_cast<float>((gf0 >> 6) & 63u)) * bm;
                    g1 -= (gm1 * static_cast<float>((gf1 >> 6) & 63u)) * bm;
                    u0_acc -= (um0 * static_cast<float>((uf0 >> 6) & 63u)) * bm;
                    u1_acc -= (um1 * static_cast<float>((uf1 >> 6) & 63u)) * bm;
                }
            }
        }
    }

    g0 = reduce_group4_f32(g0);
    g1 = reduce_group4_f32(g1);
    u0_acc = reduce_group4_f32(u0_acc);
    u1_acc = reduce_group4_f32(u1_acc);
    if (part == 0) {
        sh_g[warp][group] = g0;      sh_g[warp][group + 8] = g1;
        sh_u[warp][group] = u0_acc;  sh_u[warp][group + 8] = u1_acc;
    }
    barrier();
    if (tid < 16 && rg * 16 + tid < rows) {
        float gv = 0.0f, uv = 0.0f;
        for (u32 w = 0; w < warps; ++w) {
            gv += sh_g[w][tid];
            uv += sh_u[w][tid];
        }
        out[rg * 16 + tid] = (gv / (1.0f + exponential(-gv))) * uv;
    }
}

DEVICE void decode_q8_0_tile(const u8 *weights, const u16 *w_scales,
                             const u8 *act_digits, const float *act_scales,
                             float *out, u32 columns, u32 rows, u32 rg) {
    SHARED float sh_red[16][16];
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float acc0 = 0.0f, acc1 = 0.0f;

    for (u32 b = warp; b < blocks; b += warps) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
        const int p0 = dp4a_s8(a[0], x0, dp4a_s8(a[2], x1, 0));
        const int p1 = dp4a_s8(a[1], x0, dp4a_s8(a[3], x1, 0));
        const u32 ws = reinterpret_cast<const u32 *>(w_scales)[tile * 8 + group];
        const float bs = act_scales[b];
        acc0 += static_cast<float>(p0) * (half_value(static_cast<u16>(ws & 0xffffu)) * bs);
        acc1 += static_cast<float>(p1) * (half_value(static_cast<u16>(ws >> 16)) * bs);
    }

    acc0 = reduce_group4_f32(acc0);
    acc1 = reduce_group4_f32(acc1);
    if (part == 0) {
        sh_red[warp][group] = acc0;
        sh_red[warp][group + 8] = acc1;
    }
    barrier();
    if (tid < 16 && rg * 16 + tid < rows) {
        float sum = 0.0f;
        for (u32 w = 0; w < warps; ++w) sum += sh_red[w][tid];
        out[rg * 16 + tid] = sum;
    }
}

KERNEL void decode_q8_0_dp4a(const u8 *weights, const u16 *w_scales,
                             const u8 *act_digits, const float *act_scales,
                             float *out, u32 columns, u32 rows) {
    decode_q8_0_tile(weights, w_scales, act_digits, act_scales, out, columns, rows, block_x());
}

KERNEL void decode_q8_0_group4_dp4a(
    const u8 *w0, const u16 *s0, const u8 *w1, const u16 *s1,
    const u8 *w2, const u16 *s2, const u8 *w3, const u16 *s3,
    const u8 *act_digits, const float *act_scales,
    float *y0, float *y1, float *y2, float *y3,
    u32 columns, u32 r0, u32 r1, u32 r2, u32 r3) {
    u32 tile = block_x();
    const u8 *w = w0; const u16 *s = s0; float *y = y0; u32 r = r0;
    if (tile >= (r0 + 15) / 16) {
        tile -= (r0 + 15) / 16; w = w1; s = s1; y = y1; r = r1;
        if (tile >= (r1 + 15) / 16) {
            tile -= (r1 + 15) / 16; w = w2; s = s2; y = y2; r = r2;
            if (tile >= (r2 + 15) / 16) {
                tile -= (r2 + 15) / 16; w = w3; s = s3; y = y3; r = r3;
            }
        }
    }
    decode_q8_0_tile(w, s, act_digits, act_scales, y, columns, r, tile);
}

DEVICE void decode_q8_0_swiglu_tile(const u8 *gate_w, const u16 *gate_s,
                                    const u8 *up_w, const u16 *up_s,
                                    const u8 *act_digits, const float *act_scales,
                                    float *out, u32 columns, u32 rows, u32 rg) {
    SHARED float sh_g[16][16];
    SHARED float sh_u[16][16];
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

    for (u32 b = warp; b < blocks; b += warps) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 ga[4], ua[4];
        int8_load4(gate_w + tile * 512 + lane * 16, ga);
        int8_load4(up_w + tile * 512 + lane * 16, ua);
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
        const int gp0 = dp4a_s8(ga[0], x0, dp4a_s8(ga[2], x1, 0));
        const int gp1 = dp4a_s8(ga[1], x0, dp4a_s8(ga[3], x1, 0));
        const int up0 = dp4a_s8(ua[0], x0, dp4a_s8(ua[2], x1, 0));
        const int up1 = dp4a_s8(ua[1], x0, dp4a_s8(ua[3], x1, 0));
        const u32 gs = reinterpret_cast<const u32 *>(gate_s)[tile * 8 + group];
        const u32 us = reinterpret_cast<const u32 *>(up_s)[tile * 8 + group];
        const float bs = act_scales[b];
        g0 += static_cast<float>(gp0) * (half_value(static_cast<u16>(gs & 0xffffu)) * bs);
        g1 += static_cast<float>(gp1) * (half_value(static_cast<u16>(gs >> 16)) * bs);
        u0 += static_cast<float>(up0) * (half_value(static_cast<u16>(us & 0xffffu)) * bs);
        u1 += static_cast<float>(up1) * (half_value(static_cast<u16>(us >> 16)) * bs);
    }

    g0 = reduce_group4_f32(g0);
    g1 = reduce_group4_f32(g1);
    u0 = reduce_group4_f32(u0);
    u1 = reduce_group4_f32(u1);
    if (part == 0) {
        sh_g[warp][group] = g0; sh_g[warp][group + 8] = g1;
        sh_u[warp][group] = u0; sh_u[warp][group + 8] = u1;
    }
    barrier();
    if (tid < 16 && rg * 16 + tid < rows) {
        float gv = 0.0f, uv = 0.0f;
        for (u32 w = 0; w < warps; ++w) {
            gv += sh_g[w][tid];
            uv += sh_u[w][tid];
        }
        out[rg * 16 + tid] = (gv / (1.0f + exponential(-gv))) * uv;
    }
}

// Fused Q8_0 gate + up SwiGLU decode (silu(gate) * up) with hoisted shuffles.
// Grid: [ceil(rows / 16), 1, 1], Block: 128 / 256 / 512.
KERNEL void decode_q8_0_swiglu_dp4a(const u8 *gate_w, const u16 *gate_s,
                                    const u8 *up_w, const u16 *up_s,
                                    const u8 *act_digits, const float *act_scales,
                                    float *out, u32 columns, u32 rows) {
    decode_q8_0_swiglu_tile(gate_w, gate_s, up_w, up_s, act_digits, act_scales,
                            out, columns, rows, block_x());
}

// Hoisted-shuffle dp4a GEMV for packed Q6_K panels (576 B, 16 rows/CTA).
// Grid: [rows / 16, 1, 1], Block: 128 / 256 / 512.
KERNEL void decode_q6_panel_dp4a(const u8 *q6_panels, const u8 *act_digits,
                                 const float *act_scales, float *out,
                                 u32 columns, u32 rows) {
    SHARED float sh_red[16][16];
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float acc0 = 0.0f, acc1 = 0.0f;

    for (u32 b = warp; b < blocks; b += warps) {
        const u8 *panel = q6_panels
            + (static_cast<u64>(rg) * blocks + b) * Q6_PANEL_BYTES;
        u32 a[4];
        int8_load4(panel + lane * 16, a);
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
        const int p0_lo = dp4a_s8(a[0], x0, 0);
        const int p1_lo = dp4a_s8(a[1], x0, 0);
        const int p0_hi = dp4a_s8(a[2], x1, 0);
        const int p1_hi = dp4a_s8(a[3], x1, 0);
        const u16 *sc_lo = reinterpret_cast<const u16 *>(panel + 512);
        const u16 *sc_hi = reinterpret_cast<const u16 *>(panel + 544);
        const float bs = act_scales[b];
        acc0 += (static_cast<float>(p0_lo) * half_value(sc_lo[group])
               + static_cast<float>(p0_hi) * half_value(sc_hi[group])) * bs;
        acc1 += (static_cast<float>(p1_lo) * half_value(sc_lo[group + 8])
               + static_cast<float>(p1_hi) * half_value(sc_hi[group + 8])) * bs;
    }

    acc0 = reduce_group4_f32(acc0);
    acc1 = reduce_group4_f32(acc1);
    if (part == 0) {
        sh_red[warp][group] = acc0;
        sh_red[warp][group + 8] = acc1;
    }
    barrier();
    if (tid < 16 && rg * 16 + tid < rows) {
        float sum = 0.0f;
        for (u32 w = 0; w < warps; ++w) sum += sh_red[w][tid];
        out[rg * 16 + tid] = sum;
    }
}
