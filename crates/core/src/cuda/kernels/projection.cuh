// Encoded Q8_0/F32 embedding and projection on F32 activation rows.
#pragma once
#include "common.cuh"

// Lossless conversion from GGUF blocks to contiguous signed bytes and
// original half-scale bits. It does not expand or requantize weights.
KERNEL void pack_q8(const u8 *encoded, u8 *packed, u32 blocks) {
    const u32 len = blocks * 32;
    u16 *scales = reinterpret_cast<u16 *>(packed + len);
    for (u32 i = block_x() * block_size() + thread_x(); i < len;
         i += grid_size() * block_size()) {
        const u32 block = i / 32;
        const u8 *source = encoded + block * 34;
        packed[i] = source[2 + i % 32];
        if (i % 32 == 0) scales[block] = *reinterpret_cast<const u16 *>(source);
    }
}

KERNEL void embed(const u8 *weights, const u32 *ids, float *out,
                  u32 columns, u32 rows, u32 count, u32 single_id, u32 kind) {
    const u32 index = block_x() * block_size() + thread_x();
    if (index >= columns * count) return;
    const u32 column = index % columns;
    const u32 token = count == 1 ? single_id : ids[index / columns];
    out[index] = kind == 8
        ? q8_weight(weights, columns, rows, token, column)
        : reinterpret_cast<const float *>(weights)[token * columns + column];
}

using U32x4 = u32 __attribute__((ext_vector_type(4)));
using F32x4 = float __attribute__((ext_vector_type(4)));

DEVICE float dot_four(u32 packed, F32x4 input) {
    float sum = 0.0f;
    #pragma unroll
    for (u32 j = 0; j < 4; ++j)
        sum += static_cast<float>(static_cast<i8>(packed >> (8 * j))) * input[j];
    return sum;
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
        const u8 *encoded = weights + row * columns;
        const u16 *scales = q8_scales(weights, columns, rows) + row * (columns / 32);
        // One aligned 16-byte load per lane covers half of a Q8 block.
        // Warps coalesce 512 coefficient bytes per iteration and reduce
        // F32 partial block dots only after consuming the complete row.
        for (u32 group = 0; group < columns; group += 512) {
            const u32 column = group + lane * 16;
            if (column < columns) {
                const U32x4 packed = *reinterpret_cast<const U32x4 *>(encoded + column);
                const F32x4 *x = reinterpret_cast<const F32x4 *>(input + column);
                const float a = dot_four(packed[0], x[0]);
                const float b = dot_four(packed[1], x[1]);
                const float c = dot_four(packed[2], x[2]);
                const float d = dot_four(packed[3], x[3]);
                sum += half_value(scales[column / 32]) * ((a + b) + (c + d));
            }
        }
        sum = warp_sum(sum);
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
                ? half_value(q8_scales(weights, columns, rows)[row * (columns / 32) + begin / 32])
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
                        weights[row * columns + column]));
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
