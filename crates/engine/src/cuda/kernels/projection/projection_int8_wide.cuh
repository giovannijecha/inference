// One strict F32 activation fragment feeds two independent Q8 weight panels.
#pragma once
#include "projection/projection_int8.cuh"

template<bool Split>
DEVICE void int8_wide(const u8 *weights, const u16 *scales, const u8 *digits,
                      const float *activation_scales, const float *residuals,
                      const u32 *flags, float *out, u32 columns, u32 rows) {
    SHARED float partial[2][4][32][4];
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const u32 parts = Split ? 2 : 1;
    const u32 part = warp % parts;
    const u32 tile = warp / parts;
    const u32 group = block_y() * (block_size() / 32 / parts) + tile;
    const u32 blocks = columns / 32;
    const u32 token_base = group * 8;
    float sums[2][4] = {};
    for (u32 b = part; b < blocks; b += parts) {
        Int8Activation activation;
        int8_activation_block(digits, activation_scales, flags, group * blocks + b, lane, activation);
        #pragma unroll
        for (u32 r = 0; r < 2; ++r) {
            const u32 w = (block_x() * 2 + r) * blocks + b;
            int8_accumulate_block(weights, scales, residuals, activation, w,
                                  columns, b, token_base, lane, sums[r]);
        }
    }
    if (Split) {
        if (part != 0) {
            #pragma unroll
            for (u32 r = 0; r < 2; ++r)
                #pragma unroll
                for (u32 i = 0; i < 4; ++i) partial[r][tile][lane][i] = sums[r][i];
        }
        barrier();
    }
    if (part == 0) {
        #pragma unroll
        for (u32 r = 0; r < 2; ++r) {
            #pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const u32 row = (block_x() * 2 + r) * 16 + lane / 4 + (i >= 2 ? 8 : 0);
                const u32 token = token_base + (lane % 4) * 2 + i % 2;
                out[token * rows + row] = Split ? sums[r][i] + partial[r][tile][lane][i] : sums[r][i];
            }
        }
    }
}

KERNEL void batch_q8_int8_wide(const u8 *weights, const u16 *scales, const u8 *digits,
                               const float *activation_scales, const float *residuals,
                               const u32 *flags, float *out, u32 columns, u32 rows) {
    int8_wide<false>(weights, scales, digits, activation_scales, residuals,
                     flags, out, columns, rows);
}

KERNEL void batch_q8_int8_wide_split(const u8 *weights, const u16 *scales, const u8 *digits,
                                     const float *activation_scales, const float *residuals,
                                     const u32 *flags, float *out, u32 columns, u32 rows) {
    int8_wide<true>(weights, scales, digits, activation_scales, residuals,
                    flags, out, columns, rows);
}
