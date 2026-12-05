// Two warps share a Q16 output tile to reduce short-batch K latency.
#pragma once
#include "quantized_projection.cuh"

template<bool Gated>
DEVICE void quantized_split_k(const u8 *weights, const u8 *up,
                              const u16 *weight_scales, const u16 *up_scales,
                              const float *input, const u8 *digits,
                              const float *scales, const u32 *flags, float *out,
                              u32 columns, u32 rows) {
    SHARED float partial[Gated ? 2 : 1][4][32][4];
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const u32 pair = warp / 2;
    const u32 split = warp % 2;
    const u32 row_group = block_x();
    const u32 token_base = block_y() * 32 + pair * 8;
    const u32 blocks = columns / 32;
    float g[4] = {}, u[4] = {};
    for (u32 block = split; block < blocks; block += 2) {
        QuantizedFullActivation activation;
        quantized_full_activation(digits, scales, flags,
            (token_base / 8 * blocks + block), lane, activation);
        quantized_full_accumulate(weights, weight_scales, input, activation,
            columns, row_group, token_base, block, lane, g);
        if (Gated)
            quantized_full_accumulate(up, up_scales, input, activation,
                columns, row_group, token_base, block, lane, u);
    }
    if (split != 0) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            partial[0][pair][lane][i] = g[i];
            if (Gated) partial[1][pair][lane][i] = u[i];
        }
    }
    barrier();
    if (split == 0) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 row = row_group * 16 + lane / 4 + (i >= 2 ? 8 : 0);
            const u32 token = token_base + (lane % 4) * 2 + i % 2;
            const float gate = g[i] + partial[0][pair][lane][i];
            if (Gated) {
                const float value = u[i] + partial[1][pair][lane][i];
                out[token * rows + row] = (gate / (1.0f + exponential(-gate))) * value;
            } else {
                out[token * rows + row] = gate;
            }
        }
    }
}

// Aligned rows/16, count/32 grid, 256 threads.
KERNEL void batch_q8_quantized_split_k(
    const u8 *weights, const u16 *weight_scales, const float *input,
    const u8 *digits, const float *scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    quantized_split_k<false>(weights, nullptr, weight_scales, nullptr,
                             input, digits, scales, flags, out, columns, rows);
}

KERNEL void batch_q8_quantized_swiglu_split_k(
    const u8 *gate, const u8 *up, const u16 *gate_scales, const u16 *up_scales,
    const float *input, const u8 *digits, const float *scales, const u32 *flags,
    float *out, u32 columns, u32 rows, u32 count) {
    quantized_split_k<true>(gate, up, gate_scales, up_scales,
                            input, digits, scales, flags, out, columns, rows);
}
