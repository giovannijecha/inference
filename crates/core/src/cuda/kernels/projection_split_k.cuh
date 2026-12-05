// Split-K full-batch Q8_0 projection; two warps share one 16 x 8 output tile.
#pragma once
#include "projection_int8.cuh"

// Select only when rows are divisible by 16 and count by 32.
// Launch exactly 256 threads, grid (rows/16, count/32, 1).
// The odd warp writes four F32 partials/lane, then the even warp combines
// the same output cells after a CTA barrier. This changes only K summation.
KERNEL void batch_q8_int8_split_k(const u8 *weights, const u8 *digits,
                                  const float *activation_scales,
                                  const float *residuals, const u32 *flags,
                                  float *out, u32 columns, u32 rows, u32 count) {
    SHARED float partial[4][32][4];
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const u32 pair = warp / 2;
    const u32 split = warp % 2;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = block_x() * 16;
    const u32 token_base = block_y() * 32 + pair * 8;
    const u32 blocks = columns / 32;
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
    float sum[4] = {};

    for (u32 block = split; block < blocks; block += 2) {
        const u32 activation_tile = (block_y() * 4 + pair) * blocks + block;
        Int8Activation activation;
        int8_activation_block(digits, activation_scales, flags,
                              activation_tile, lane, activation);
        int8_accumulate_block(weights, weight_scales, residuals, activation,
                             block_x() * blocks + block, columns, block,
                             token_base, lane, sum);
    }
    if (split == 1) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) partial[pair][lane][i] = sum[i];
    }
    barrier();
    if (split == 0) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 row = row_base + group + (i >= 2 ? 8 : 0);
            const u32 token = token_base + within * 2 + i % 2;
            out[token * rows + row] = sum[i] + partial[pair][lane][i];
        }
    }
}

// Fused gate/up split-K projection and SwiGLU with the same activation load.
// Select the same aligned shapes, 256 threads, and grid as above.
KERNEL void batch_q8_int8_swiglu_split_k(
    const u8 *gate, const u8 *up, const u8 *digits,
    const float *activation_scales, const float *residuals,
    const u32 *flags, float *out, u32 columns, u32 rows, u32 count) {
    SHARED float partial[2][4][32][4];
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const u32 pair = warp / 2;
    const u32 split = warp % 2;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = block_x() * 16;
    const u32 token_base = block_y() * 32 + pair * 8;
    const u32 blocks = columns / 32;
    const Q8ScalePlane gate_scales = q8_scales(gate, columns, rows);
    const Q8ScalePlane up_scales = q8_scales(up, columns, rows);
    float g[4] = {}, u[4] = {};

    for (u32 block = split; block < blocks; block += 2) {
        const u32 activation_tile = (block_y() * 4 + pair) * blocks + block;
        Int8Activation activation;
        int8_activation_block(digits, activation_scales, flags,
                              activation_tile, lane, activation);
        const u32 weight_tile = block_x() * blocks + block;
        int8_accumulate_block(gate, gate_scales, residuals, activation,
                             weight_tile, columns, block, token_base, lane, g);
        int8_accumulate_block(up, up_scales, residuals, activation,
                             weight_tile, columns, block, token_base, lane, u);
    }
    if (split == 1) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            partial[0][pair][lane][i] = g[i];
            partial[1][pair][lane][i] = u[i];
        }
    }
    barrier();
    if (split == 0) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 row = row_base + group + (i >= 2 ? 8 : 0);
            const u32 token = token_base + within * 2 + i % 2;
            const float gate_value = g[i] + partial[0][pair][lane][i];
            const float up_value = u[i] + partial[1][pair][lane][i];
            out[token * rows + row] =
                (gate_value / (1.0f + exponential(-gate_value))) * up_value;
        }
    }
}
