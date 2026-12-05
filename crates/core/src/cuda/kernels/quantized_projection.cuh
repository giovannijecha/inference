// Explicit Q8x2 activation compute over lossless packed Q8_0 weights.
#pragma once
#include "quantized_pack.cuh"
#include "projection_int8.cuh"

DEVICE float quantized_exact_block(const u8 *weight_block, const float *input,
                                   u32 columns, u32 token, u32 block,
                                   u32 within_row) {
    float dot = 0.0f;
    for (u32 k = 0; k < 32; ++k) {
        const u32 weight_lane = (within_row % 8) * 4 + (k % 16) / 4;
        const u32 word = (within_row >= 8 ? 1 : 0) + (k >= 16 ? 2 : 0);
        const float weight = static_cast<float>(static_cast<i8>(
            weight_block[weight_lane * 16 + word * 4 + k % 4]));
        dot += weight * input[token * columns + block * 32 + k];
    }
    return dot;
}

DEVICE void quantized_load_b(const u8 *digits, u32 token_base,
                             u32 block, u32 blocks, u32 count,
                             u32 lane, u32 b[2][2]) {
    const u32 token = token_base + lane / 4;
    const u32 k = (lane % 4) * 4;
    #pragma unroll
    for (u32 plane = 0; plane < 2; ++plane) {
        b[plane][0] = 0;
        b[plane][1] = 0;
        if (token < count) {
            const u8 *base = digits + (token * blocks + block) * 64 + plane * 32 + k;
            b[plane][0] = *reinterpret_cast<const u32 *>(base);
            b[plane][1] = *reinterpret_cast<const u32 *>(base + 16);
        }
    }
}

DEVICE void quantized_accumulate(const u8 *weights, const u16 *weight_scales,
                                 const float *input,
                                 const float *activation_scales,
                                 const u32 *flags, const u32 b[2][2],
                                 u32 columns, u32 rows, u32 count,
                                 u32 row_group, u32 token_base,
                                 u32 block, u32 lane, float sum[4]) {
    const u32 blocks = columns / 32;
    const u32 tile = row_group * blocks + block;
    const u8 *weight_block = weights + tile * 512;
    u32 a[4];
    int8_load4(weight_block + lane * 16, a);
    int dots[2][4] = {};
    int8_mma_raw<true>(a, b[0], dots[0]);
    int8_mma_raw<true>(a, b[1], dots[1]);
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
        const u32 token = token_base + within * 2 + i % 2;
        if (row >= rows || token >= count) continue;
        const u32 item = token * blocks + block;
        const u32 within_row = group + (i >= 2 ? 8 : 0);
        const float dot = flags[item] != 0
            ? quantized_exact_block(weight_block, input, columns, token, block, within_row)
            : static_cast<float>(dots[0][i]) * activation_scales[item * 2]
                + static_cast<float>(dots[1][i]) * activation_scales[item * 2 + 1];
        sum[i] += half_value(weight_scales[tile * 16 + within_row]) * dot;
    }
}

// Launch 128 or 256 threads; grid (ceil(rows/16),
// ceil(count/(threads/4)), 1). Handles row and token tails.
KERNEL void batch_q8_quantized(const u8 *weights, const float *input,
                               const u8 *digits, const float *activation_scales,
                               const u32 *flags, float *out,
                               u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 token_base = block_y() * (block_size() / 4) + thread_x() / 32 * 8;
    const u32 row_group = block_x();
    const u32 blocks = columns / 32;
    const u16 *weight_scales = q8_scales(weights, columns, rows);
    float sum[4] = {};
    for (u32 block = 0; block < blocks; ++block) {
        u32 b[2][2];
        quantized_load_b(digits, token_base, block, blocks, count, lane, b);
        quantized_accumulate(weights, weight_scales, input,
                             activation_scales, flags, b,
                             columns, rows, count, row_group, token_base,
                             block, lane, sum);
    }
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
        const u32 token = token_base + within * 2 + i % 2;
        if (row < rows && token < count) out[token * rows + row] = sum[i];
    }
}

// Same grid; gate and up share each activation B fragment. SwiGLU is applied
// only after both full F32 projection sums have been formed.
KERNEL void batch_q8_quantized_swiglu(
    const u8 *gate, const u8 *up, const float *input,
    const u8 *digits, const float *activation_scales, const u32 *flags,
    float *out, u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 token_base = block_y() * (block_size() / 4) + thread_x() / 32 * 8;
    const u32 row_group = block_x();
    const u32 blocks = columns / 32;
    const u16 *gate_scales = q8_scales(gate, columns, rows);
    const u16 *up_scales = q8_scales(up, columns, rows);
    float g[4] = {}, u[4] = {};
    for (u32 block = 0; block < blocks; ++block) {
        u32 b[2][2];
        quantized_load_b(digits, token_base, block, blocks, count, lane, b);
        quantized_accumulate(gate, gate_scales, input,
                             activation_scales, flags, b,
                             columns, rows, count, row_group, token_base,
                             block, lane, g);
        quantized_accumulate(up, up_scales, input,
                             activation_scales, flags, b,
                             columns, rows, count, row_group, token_base,
                             block, lane, u);
    }
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
        const u32 token = token_base + within * 2 + i % 2;
        if (row < rows && token < count)
            out[token * rows + row] = (g[i] / (1.0f + exponential(-g[i]))) * u[i];
    }
}
