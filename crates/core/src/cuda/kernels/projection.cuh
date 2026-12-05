// Encoded Q8_0/F32 embedding and projection on F32 activation rows.
#pragma once
#include "common.cuh"

KERNEL void embed(const u8 *weights, const u32 *ids, float *out,
                  u32 columns, u32 count, u32 single_id, u32 kind) {
    const u32 index = block_x() * block_size() + thread_x();
    if (index >= columns * count) return;
    const u32 column = index % columns;
    const u32 token = count == 1 ? single_id : ids[index / columns];
    out[index] = kind == 8
        ? q8_weight(weights + token * (columns / 32 * 34), column)
        : reinterpret_cast<const float *>(weights)[token * columns + column];
}

template<bool Quantized>
DEVICE void vector_projection(const u8 *weights, const float *input, float *out,
                              u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 row = block_x() * (block_size() / 32) + tid / 32;
    if (row >= rows) return;
    float sum = 0.0f;
    if (Quantized) {
        const u32 blocks = columns / 32;
        const u8 *encoded = weights + row * blocks * 34;
        // Keep the scalar Q8_0 block dot and block accumulation order.
        // Lanes independently compute whole block dots, then gather them.
        for (u32 group = 0; group < blocks; group += 32) {
            const u32 index = group + lane;
            float value = 0.0f;
            if (index < blocks) {
                const u8 *block = encoded + index * 34;
                float dot = 0.0f;
                #pragma unroll
                for (u32 i = 0; i < 32; ++i)
                    dot += static_cast<float>(static_cast<i8>(block[i + 2])) * input[index * 32 + i];
                value = half_value(*reinterpret_cast<const u16 *>(block)) * dot;
            }
            for (u32 i = 0; i < 32 && group + i < blocks; ++i)
                sum += shuffle_index(value, i);
        }
    } else {
        const float *values = reinterpret_cast<const float *>(weights) + row * columns;
        for (u32 k = lane; k < columns; k += 32)
            sum += values[k] * input[k];
        sum = warp_sum(sum);
    }
    if (lane == 0) out[row] = sum;
}

KERNEL void project_q8(const u8 *weights, const float *input, float *out,
                       u32 columns, u32 rows) {
    vector_projection<true>(weights, input, out, columns, rows);
}

KERNEL void project_f32(const u8 *weights, const float *input, float *out,
                        u32 columns, u32 rows) {
    vector_projection<false>(weights, input, out, columns, rows);
}

// A 32 x 32 output tile. Each weight block and activation panel is loaded
// once per tile; 256 threads each accumulate four F32 results.
template<bool Quantized>
DEVICE void batch_projection(const u8 *weights, const float *input, float *out,
                             u32 columns, u32 rows, u32 count) {
    SHARED float w[32][33];
    SHARED float x[32][33];
    SHARED float scales[32];
    const u32 tid = thread_x();
    const u32 row_base = block_x() * 32;
    const u32 token_base = block_y() * 32;
    const u32 r = tid % 16;
    const u32 t = tid / 16;
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (u32 begin = 0; begin < columns; begin += 32) {
        if (Quantized && tid < 32) {
            const u32 row = row_base + tid;
            scales[tid] = row < rows
                ? half_value(*reinterpret_cast<const u16 *>(
                    weights + row * (columns / 32 * 34) + (begin / 32) * 34))
                : 0.0f;
        }
        for (u32 i = tid; i < 1024; i += 256) {
            const u32 local = i / 32;
            const u32 k = i % 32;
            const u32 row = row_base + local;
            const u32 token = token_base + local;
            const u32 column = begin + k;
            float value = 0.0f;
            if (row < rows && column < columns) {
                if (Quantized)
                    value = static_cast<float>(static_cast<i8>(
                        weights[row * (columns / 32 * 34) + (begin / 32) * 34 + 2 + k]));
                else
                    value = reinterpret_cast<const float *>(weights)[row * columns + column];
            }
            w[k][local] = value;
            x[k][local] = token < count && column < columns
                ? input[token * columns + column] : 0.0f;
        }
        barrier();
        if (Quantized) {
            float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
            #pragma unroll
            for (u32 k = 0; k < 32; ++k) {
                const float a = x[k][t], b = x[k][t + 16];
                const float c = w[k][r], d = w[k][r + 16];
                b00 += a * c;
                b01 += a * d;
                b10 += b * c;
                b11 += b * d;
            }
            s00 += b00 * scales[r];
            s01 += b01 * scales[r + 16];
            s10 += b10 * scales[r];
            s11 += b11 * scales[r + 16];
        } else {
            #pragma unroll
            for (u32 k = 0; k < 32; ++k) {
                const float a = x[k][t], b = x[k][t + 16];
                const float c = w[k][r], d = w[k][r + 16];
                s00 += a * c;
                s01 += a * d;
                s10 += b * c;
                s11 += b * d;
            }
        }
        barrier();
    }
    const u32 row = row_base + r;
    const u32 token = token_base + t;
    if (token < count) {
        if (row < rows) out[token * rows + row] = s00;
        if (row + 16 < rows) out[token * rows + row + 16] = s01;
    }
    if (token + 16 < count) {
        if (row < rows) out[(token + 16) * rows + row] = s10;
        if (row + 16 < rows) out[(token + 16) * rows + row + 16] = s11;
    }
}

KERNEL void batch_q8(const u8 *weights, const float *input, float *out,
                     u32 columns, u32 rows, u32 count) {
    batch_projection<true>(weights, input, out, columns, rows, count);
}

KERNEL void batch_f32(const u8 *weights, const float *input, float *out,
                      u32 columns, u32 rows, u32 count) {
    batch_projection<false>(weights, input, out, columns, rows, count);
}
