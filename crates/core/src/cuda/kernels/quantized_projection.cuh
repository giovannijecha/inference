// Explicit Q16 activation compute over lossless packed Q8_0 weights.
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
    b[0][0] = b[0][1] = b[1][0] = b[1][1] = 0;
    if (token_base < count) {
        const u32 tile = token_base / 8 * blocks + block;
        u32 words[4];
        int8_load4(digits + tile * 512 + lane * 16, words);
        b[0][0] = words[0];
        b[0][1] = words[1];
        b[1][0] = words[2];
        b[1][1] = words[3];
    }
}

DEVICE void quantized_accumulate(const u8 *weights, const Q8ScalePlane weight_scales,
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
        const u32 item = (token / 8 * blocks + block) * 8 + token % 8;
        const u32 within_row = group + (i >= 2 ? 8 : 0);
        const float dot = flags[item] != 0
            ? quantized_exact_block(weight_block, input, columns, token, block, within_row)
            : static_cast<float>(dots[1][i] * 256 + dots[0][i]) * activation_scales[item];
        sum[i] += q8_scale_at(weight_scales, tile, within_row) * dot;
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
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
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
    const Q8ScalePlane gate_scales = q8_scales(gate, columns, rows);
    const Q8ScalePlane up_scales = q8_scales(up, columns, rows);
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

struct QuantizedFullActivation {
    u32 b[2][2];
    float scale[2];
    u32 flag[2];
    bool correction;
};

template<bool Check = true>
DEVICE void quantized_full_activation(const u8 *digits, const float *scales,
                                      const u32 *flags, u32 tile, u32 lane,
                                      QuantizedFullActivation &activation) {
    u32 words[4];
    int8_load4(digits + tile * 512 + lane * 16, words);
    activation.b[0][0] = words[0];
    activation.b[0][1] = words[1];
    activation.b[1][0] = words[2];
    activation.b[1][1] = words[3];
    const u32 item = tile * 8 + (lane % 4) * 2;
    u32 scale_words[2];
    int8_load2(reinterpret_cast<const u8 *>(scales + item), scale_words);
    activation.scale[0] = int8_float(scale_words[0]);
    activation.scale[1] = int8_float(scale_words[1]);
    if (Check) {
        int8_load2(reinterpret_cast<const u8 *>(flags + item), activation.flag);
        activation.correction = int8_warp_any(activation.flag[0] != 0 ||
                                              activation.flag[1] != 0);
    }
}

DEVICE void quantized_full_accumulate(const u8 *weights, const u16 *weight_scales,
                                      const float *input,
                                      const QuantizedFullActivation &activation,
                                      u32 columns, u32 row_group, u32 token_base,
                                      u32 block, u32 lane, float sum[4]) {
    const u32 blocks = columns / 32;
    const u32 tile = row_group * blocks + block;
    const u8 *weight_block = weights + tile * 512;
    u32 a[4];
    int8_load4(weight_block + lane * 16, a);
    int dots[2][4] = {};
    int8_mma_raw<true>(a, activation.b[0], dots[0]);
    int8_mma_raw<true>(a, activation.b[1], dots[1]);
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    float scale[2];
    q8_scale_pair(weight_scales, tile, group, scale);
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 within_row = group + (i >= 2 ? 8 : 0);
        const int fixed_dot = dots[1][i] * 256 + dots[0][i];
        float dot = static_cast<float>(fixed_dot) * activation.scale[i % 2];
        if (activation.correction && activation.flag[i % 2] != 0) {
            const u32 token = token_base + within * 2 + i % 2;
            dot = quantized_exact_block(weight_block, input, columns,
                                        token, block, within_row);
        }
        sum[i] += scale[i >= 2] * dot;
    }
}

// Select only for rows%16==0 and count%(threads/4)==0. Launch 128 or 256
// threads, grid (rows/16, count/(threads/4), 1).
KERNEL void batch_q8_quantized_full(
    const u8 *weights, const u16 *weight_scales, const float *input, const u8 *digits,
    const float *activation_scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 within = lane % 4;
    const u32 group = lane / 4;
    const u32 row_group = block_x();
    const u32 token_base = block_y() * (block_size() / 4) + thread_x() / 32 * 8;
    const u32 blocks = columns / 32;
    float sum[4] = {};
    for (u32 block = 0; block < blocks; ++block) {
        QuantizedFullActivation activation;
        quantized_full_activation(digits, activation_scales, flags,
                                  (token_base / 8 * blocks + block), lane, activation);
        quantized_full_accumulate(weights, weight_scales, input, activation,
                                  columns, row_group, token_base, block, lane, sum);
    }
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
        const u32 token = token_base + within * 2 + i % 2;
        out[token * rows + row] = sum[i];
    }
}

// Same full shapes; gate/up share each activation fragment and metadata.
KERNEL void batch_q8_quantized_swiglu_full(
    const u8 *gate, const u8 *up, const u16 *gate_scales, const u16 *up_scales, const float *input,
    const u8 *digits, const float *activation_scales,
    const u32 *flags, float *out, u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 within = lane % 4;
    const u32 group = lane / 4;
    const u32 row_group = block_x();
    const u32 token_base = block_y() * (block_size() / 4) + thread_x() / 32 * 8;
    const u32 blocks = columns / 32;
    float g[4] = {}, u[4] = {};
    for (u32 block = 0; block < blocks; ++block) {
        QuantizedFullActivation activation;
        quantized_full_activation(digits, activation_scales, flags,
                                  token_base / 8 * blocks + block, lane, activation);
        quantized_full_accumulate(gate, gate_scales, input, activation,
                                  columns, row_group, token_base, block, lane, g);
        quantized_full_accumulate(up, up_scales, input, activation,
                                  columns, row_group, token_base, block, lane, u);
    }
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
        const u32 token = token_base + within * 2 + i % 2;
        out[token * rows + row] = (g[i] / (1.0f + exponential(-g[i]))) * u[i];
    }
}
