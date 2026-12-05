// Register-tiled Q16 projection over the owned packed Q8_0 fragments.
#pragma once
#include "quantized_projection.cuh"

DEVICE void qtile_dot(const u32 a[4], const QuantizedFullActivation &activation,
                      float fixed[4]) {
    int dot[4] = {};
    int8_mma_raw<true>(a, activation.b[1], dot);
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) dot[i] *= 256;
    // Accumulate the low plane into the shifted high dot directly. The
    // complete 32-coefficient Q16 block dot fits in signed I32.
    int8_mma_raw<true>(a, activation.b[0], dot);
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) fixed[i] = static_cast<float>(dot[i]);
}

template<bool Check, bool Fused = false>
DEVICE void qtile_apply(const u8 *weight_block, const float *input,
                        const QuantizedFullActivation &activation,
                        const float weight_scale[2], const float fixed[4],
                        u32 columns, u32 block, u32 token_base,
                        u32 lane, float sum[4]) {
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    if (!Check || !activation.correction) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const float dot = fixed[i] * activation.scale[i % 2];
            if (Fused && !Check)
                sum[i] = f32_madd(weight_scale[i >= 2], dot, sum[i]);
            else
                sum[i] += weight_scale[i >= 2] * dot;
        }
    } else {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 within_row = group + (i >= 2 ? 8 : 0);
            const u32 token = token_base + within * 2 + i % 2;
            const float dot = activation.flag[i % 2] != 0
                ? quantized_exact_block(weight_block, input, columns,
                                        token, block, within_row)
                : fixed[i] * activation.scale[i % 2];
            sum[i] += weight_scale[i >= 2] * dot;
        }
    }
}

// Every warp computes 32 rows x 16 tokens (two A groups x two B groups).
// Select only when rows%32==0 and count%(threads/2)==0. Launch 128 or 256
// threads, grid (rows/32, count/(threads/2), 1).
template<bool Check>
DEVICE void quantized_tiled32(
    const u8 *weights, const u16 *weight_scales, const float *input, const u8 *digits,
    const float *activation_scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 warp = thread_x() / 32;
    const u32 row_group = block_x() * 2;
    const u32 token_base = block_y() * (block_size() / 2) + warp * 16;
    const u32 blocks = columns / 32;
    float sum[2][2][4] = {};

    for (u32 block = 0; block < blocks; ++block) {
        u32 a[2][4];
        float weight_scale[2][2];
        const u8 *weight_block[2];
        #pragma unroll
        for (u32 rows_tile = 0; rows_tile < 2; ++rows_tile) {
            const u32 tile = (row_group + rows_tile) * blocks + block;
            weight_block[rows_tile] = weights + tile * 512;
            int8_load4(weight_block[rows_tile] + lane * 16, a[rows_tile]);
            q8_scale_pair(weight_scales, tile, group, weight_scale[rows_tile]);
        }
        #pragma unroll
        for (u32 tokens_tile = 0; tokens_tile < 2; ++tokens_tile) {
            QuantizedFullActivation activation;
            const u32 tile = (token_base / 8 + tokens_tile) * blocks + block;
            quantized_full_activation<Check>(digits, activation_scales, flags,
                                      tile, lane, activation);
            #pragma unroll
            for (u32 rows_tile = 0; rows_tile < 2; ++rows_tile) {
                float fixed[4];
                qtile_dot(a[rows_tile], activation, fixed);
                qtile_apply<Check, true>(weight_block[rows_tile], input, activation,
                            weight_scale[rows_tile], fixed, columns, block,
                            token_base + tokens_tile * 8, lane,
                            sum[rows_tile][tokens_tile]);
            }
        }
    }
    #pragma unroll
    for (u32 rows_tile = 0; rows_tile < 2; ++rows_tile) {
        #pragma unroll
        for (u32 tokens_tile = 0; tokens_tile < 2; ++tokens_tile) {
            #pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const u32 row = (row_group + rows_tile) * 16 + group + (i >= 2 ? 8 : 0);
                const u32 token = token_base + tokens_tile * 8 + within * 2 + i % 2;
                out[token * rows + row] = sum[rows_tile][tokens_tile][i];
            }
        }
    }
}

// Lower-register comparison: one A group x two B groups per warp. Select
// rows%16==0 and count%(threads/2)==0, grid (rows/16,count/(threads/2),1).
template<bool Check>
DEVICE void quantized_tiled16(
    const u8 *weights, const u16 *weight_scales, const float *input, const u8 *digits,
    const float *activation_scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 warp = thread_x() / 32;
    const u32 row_group = block_x();
    const u32 token_base = block_y() * (block_size() / 2) + warp * 16;
    const u32 blocks = columns / 32;
    float sum[2][4] = {};
    for (u32 block = 0; block < blocks; ++block) {
        const u32 tile = row_group * blocks + block;
        const u8 *weight_block = weights + tile * 512;
        u32 a[4];
        int8_load4(weight_block + lane * 16, a);
        float weight_scale[2];
        q8_scale_pair(weight_scales, tile, group, weight_scale);
        #pragma unroll
        for (u32 tokens_tile = 0; tokens_tile < 2; ++tokens_tile) {
            QuantizedFullActivation activation;
            quantized_full_activation<Check>(digits, activation_scales, flags,
                (token_base / 8 + tokens_tile) * blocks + block, lane, activation);
            float fixed[4];
            qtile_dot(a, activation, fixed);
            qtile_apply<Check>(weight_block, input, activation, weight_scale, fixed,
                        columns, block, token_base + tokens_tile * 8, lane,
                        sum[tokens_tile]);
        }
    }
    #pragma unroll
    for (u32 tokens_tile = 0; tokens_tile < 2; ++tokens_tile) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
            const u32 token = token_base + tokens_tile * 8 + within * 2 + i % 2;
            out[token * rows + row] = sum[tokens_tile][i];
        }
    }
}

// Fused gate/up over 16 rows x 16 tokens/warp, reusing two B fragments for
// both matrices. Select rows%16==0 and count%(threads/2)==0; launch 128 or
// 256 threads, grid (rows/16, count/(threads/2), 1).
template<bool Check>
DEVICE void quantized_swiglu_tiled(
    const u8 *gate, const u8 *up, const u16 *gate_scales, const u16 *up_scales, const float *input,
    const u8 *digits, const float *activation_scales, const u32 *flags,
    float *out, u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 warp = thread_x() / 32;
    const u32 row_group = block_x();
    const u32 token_base = block_y() * (block_size() / 2) + warp * 16;
    const u32 blocks = columns / 32;
    float g[2][4] = {}, u[2][4] = {};

    for (u32 block = 0; block < blocks; ++block) {
        const u32 tile = row_group * blocks + block;
        const u8 *gate_block = gate + tile * 512;
        const u8 *up_block = up + tile * 512;
        u32 gate_a[4], up_a[4];
        int8_load4(gate_block + lane * 16, gate_a);
        int8_load4(up_block + lane * 16, up_a);
        float gate_scale[2], up_scale[2];
        q8_scale_pair(gate_scales, tile, group, gate_scale);
        q8_scale_pair(up_scales, tile, group, up_scale);
        #pragma unroll
        for (u32 tokens_tile = 0; tokens_tile < 2; ++tokens_tile) {
            QuantizedFullActivation activation;
            quantized_full_activation<Check>(digits, activation_scales, flags,
                (token_base / 8 + tokens_tile) * blocks + block, lane, activation);
            float gate_fixed[4], up_fixed[4];
            qtile_dot(gate_a, activation, gate_fixed);
            qtile_dot(up_a, activation, up_fixed);
            qtile_apply<Check>(gate_block, input, activation, gate_scale, gate_fixed,
                        columns, block, token_base + tokens_tile * 8, lane,
                        g[tokens_tile]);
            qtile_apply<Check>(up_block, input, activation, up_scale, up_fixed,
                        columns, block, token_base + tokens_tile * 8, lane,
                        u[tokens_tile]);
        }
    }
    #pragma unroll
    for (u32 tokens_tile = 0; tokens_tile < 2; ++tokens_tile) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
            const u32 token = token_base + tokens_tile * 8 + within * 2 + i % 2;
            const float gate_value = g[tokens_tile][i];
            out[token * rows + row] =
                (gate_value / (1.0f + exponential(-gate_value))) * u[tokens_tile][i];
        }
    }
}

// All tiled launches consume multiples of 64 already-packed tokens. Every
// warp owns 16 complete tokens and decides uniformly once. The checked
// variant still uses the original per-block flags and F32 values.
DEVICE bool qtile_requires_correction(const u32 *flags, u32 columns, u32 count) {
    const u32 token_base = block_y() * (block_size() / 2) + thread_x() / 32 * 16;
    const u32 lane = thread_x() % 32;
    const u32 *token_flags = flags + count * (columns / 32);
    return int8_warp_any(lane < 16 && token_flags[token_base + lane] != 0);
}

KERNEL void batch_q8_quantized_tiled(
    const u8 *weights, const u16 *weight_scales, const float *input, const u8 *digits,
    const float *scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    if (qtile_requires_correction(flags, columns, count))
        quantized_tiled32<true>(weights, weight_scales, input, digits, scales, flags,
                                out, columns, rows, count);
    else
        quantized_tiled32<false>(weights, weight_scales, input, digits, scales, flags,
                                 out, columns, rows, count);
}

KERNEL void batch_q8_quantized_tiled16(
    const u8 *weights, const u16 *weight_scales, const float *input, const u8 *digits,
    const float *scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    if (qtile_requires_correction(flags, columns, count))
        quantized_tiled16<true>(weights, weight_scales, input, digits, scales, flags,
                                out, columns, rows, count);
    else
        quantized_tiled16<false>(weights, weight_scales, input, digits, scales, flags,
                                 out, columns, rows, count);
}

KERNEL void batch_q8_quantized_swiglu_tiled(
    const u8 *gate, const u8 *up, const u16 *gate_scales, const u16 *up_scales,
    const float *input, const u8 *digits, const float *scales, const u32 *flags,
    float *out, u32 columns, u32 rows, u32 count) {
    if (qtile_requires_correction(flags, columns, count))
        quantized_swiglu_tiled<true>(gate, up, gate_scales, up_scales, input, digits,
                                     scales, flags, out, columns, rows, count);
    else
        quantized_swiglu_tiled<false>(gate, up, gate_scales, up_scales, input, digits,
                                      scales, flags, out, columns, rows, count);
}
