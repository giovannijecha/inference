// Lossless Q8_0 fragment storage and F32 embedding/projection kernels.
#pragma once
#include "common/common.cuh"
#include "common/encoded.cuh"

using U32x4 = u32 __attribute__((ext_vector_type(4)));
using F32x4 = float __attribute__((ext_vector_type(4)));

// Convert GGUF blocks to 16-row, 32-column fragments with aligned lane
// words and the original half-scale plane. Only the final row tile can
// contain zero padding; no coefficient or scale is changed.
KERNEL void pack_q8(const u8 *encoded, u8 *packed, u32 columns, u32 rows) {
    const u32 blocks = columns / 32;
    const u32 groups = (rows + 15) / 16;
    const u32 lane = thread_x() % 32;
    const u32 warps = block_size() / 32;
    u16 *scales = reinterpret_cast<u16 *>(packed + groups * 16 * columns);
    for (u32 tile = block_x() * warps + thread_x() / 32;
         tile < groups * blocks; tile += grid_size() * warps) {
        const u32 row_base = (tile / blocks) * 16;
        const u32 block = tile % blocks;
        U32x4 words;
        #pragma unroll
        for (u32 part = 0; part < 4; ++part) {
            const u32 row = row_base + lane / 4 + (part % 2) * 8;
            const u32 k = (lane % 4) * 4 + (part / 2) * 16;
            u32 value = 0;
            if (row < rows) {
                const u8 *source = encoded + (row * blocks + block) * 34 + 2 + k;
                const u16 *pairs = reinterpret_cast<const u16 *>(source);
                value = static_cast<u32>(pairs[0]) | (static_cast<u32>(pairs[1]) << 16);
            }
            words[part] = value;
        }
        *reinterpret_cast<U32x4 *>(packed + tile * 512 + lane * 16) = words;
        if (lane < 16) {
            const u32 row = row_base + lane;
            scales[tile * 16 + (lane % 8) * 2 + lane / 8] = row < rows
                ? *reinterpret_cast<const u16 *>(encoded + (row * blocks + block) * 34)
                : 0;
        }
    }
}

KERNEL void embed(const u8 *weights, const u32 *ids, float *out,
                  u32 columns, u32 rows, u32 count, u32 kind) {
    const u32 index = block_x() * block_size() + thread_x();
    if (index >= columns * count) return;
    const u32 column = index % columns;
    const u32 token = ids[1 + index / columns];
    if (kind == 8) {
        out[index] = q8_weight(weights, columns, rows, token, column);
    } else if (kind == 0) {
        out[index] = reinterpret_cast<const float *>(weights)[token * columns + column];
    } else {
        out[index] = encoded_at(weights, token, columns, column, kind);
    }
}

DEVICE float dot_four(u32 packed, F32x4 input) {
    float sum = 0.0f;
    #pragma unroll
    for (u32 j = 0; j < 4; ++j)
        sum += static_cast<float>(static_cast<i8>(packed >> (8 * j))) * input[j];
    return sum;
}

// A CTA owns 16 output rows. Its warps independently consume disjoint
// K blocks; a warp loads one whole fragment (512 coalesced coefficient
// bytes). Each four-lane group contributes to two output rows.
DEVICE void project_q8_tile(const u8 *weights, const float *input, float *out,
                            u32 columns, u32 rows, u32 row_group) {
    SHARED float partial[16][16];
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 warp = tid / 32;
    const u32 warps = block_size() / 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = row_group * 16;
    const u32 blocks = columns / 32;
    const Q8ScalePlane scales = q8_scales(weights, columns, rows);
    float sum0 = 0.0f, sum1 = 0.0f;
    for (u32 b = warp; b < blocks; b += warps) {
        const u32 tile = row_group * blocks + b;
        const U32x4 q = *reinterpret_cast<const U32x4 *>(
            weights + static_cast<unsigned long long>(tile) * 512 + lane * 16);
        const F32x4 *x = reinterpret_cast<const F32x4 *>(input + b * 32 + within * 4);
        const F32x4 a = x[0], c = x[4];
        const float dot0 = dot_four(q[0], a) + dot_four(q[2], c);
        const float dot1 = dot_four(q[1], a) + dot_four(q[3], c);
        float scale[2];
        q8_scale_pair(scales, tile, group, scale);
        sum0 += scale[0] * dot0;
        sum1 += scale[1] * dot1;
    }
    sum0 += shuffle_xor(sum0, 1);
    sum0 += shuffle_xor(sum0, 2);
    sum1 += shuffle_xor(sum1, 1);
    sum1 += shuffle_xor(sum1, 2);
    if (within == 0) {
        partial[warp][group] = sum0;
        partial[warp][group + 8] = sum1;
    }
    barrier();
    if (tid < 16 && row_base + tid < rows) {
        float sum = 0.0f;
        for (u32 w = 0; w < warps; ++w)
            sum += partial[w][tid];
        out[row_base + tid] = sum;
    }
}

KERNEL void project_q8(const u8 *weights, const float *input, float *out,
                       u32 columns, u32 rows) {
    const unsigned long long token = block_y();
    project_q8_tile(weights, input + token * columns, out + token * rows, columns, rows, block_x());
}

KERNEL void project_q8_group4(const u8 *w0, const u8 *w1, const u8 *w2, const u8 *w3,
                              const float *input, float *y0, float *y1, float *y2, float *y3,
                              u32 columns, u32 r0, u32 r1, u32 r2, u32 r3) {
    u32 tile = block_x();
    const u8 *weights = w0;
    float *out = y0;
    u32 rows = r0;
    if (tile >= (r0 + 15) / 16) {
        tile -= (r0 + 15) / 16;
        weights = w1;
        out = y1;
        rows = r1;
        if (tile >= (r1 + 15) / 16) {
            tile -= (r1 + 15) / 16;
            weights = w2;
            out = y2;
            rows = r2;
            if (tile >= (r2 + 15) / 16) {
                tile -= (r2 + 15) / 16;
                weights = w3;
                out = y3;
                rows = r3;
            }
        }
    }
    project_q8_tile(weights, input, out, columns, rows, tile);
}

// Fused pair projection and SwiGLU: both Q8 panels consume the same
// activation fragments. The complete F32 dots are retained before gating.
KERNEL void project_swiglu_q8(const u8 *gate, const u8 *up, const float *input,
                              float *out, u32 columns, u32 rows) {
    SHARED float partial[2][16][16];
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 warp = tid / 32;
    const u32 warps = block_size() / 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = block_x() * 16;
    const u32 blocks = columns / 32;
    const Q8ScalePlane gs = q8_scales(gate, columns, rows);
    const Q8ScalePlane us = q8_scales(up, columns, rows);
    float sums[4] = {};
    for (u32 b = warp; b < blocks; b += warps) {
        const u32 tile = block_x() * blocks + b;
        const U32x4 g = *reinterpret_cast<const U32x4 *>(
            gate + static_cast<unsigned long long>(tile) * 512 + lane * 16);
        const U32x4 u = *reinterpret_cast<const U32x4 *>(
            up + static_cast<unsigned long long>(tile) * 512 + lane * 16);
        const F32x4 *x = reinterpret_cast<const F32x4 *>(input + b * 32 + within * 4);
        const F32x4 a = x[0], c = x[4];
        float gate_scale[2], up_scale[2];
        q8_scale_pair(gs, tile, group, gate_scale);
        q8_scale_pair(us, tile, group, up_scale);
        sums[0] += gate_scale[0] * (dot_four(g[0], a) + dot_four(g[2], c));
        sums[1] += gate_scale[1] * (dot_four(g[1], a) + dot_four(g[3], c));
        sums[2] += up_scale[0] * (dot_four(u[0], a) + dot_four(u[2], c));
        sums[3] += up_scale[1] * (dot_four(u[1], a) + dot_four(u[3], c));
    }
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        sums[i] += shuffle_xor(sums[i], 1);
        sums[i] += shuffle_xor(sums[i], 2);
        if (within == 0) partial[i / 2][warp][group + (i % 2) * 8] = sums[i];
    }
    barrier();
    if (tid < 16 && row_base + tid < rows) {
        float g = 0.0f, u = 0.0f;
        for (u32 w = 0; w < warps; ++w) {
            g += partial[0][w][tid];
            u += partial[1][w][tid];
        }
        out[row_base + tid] = (g / (1.0f + exponential(-g))) * u;
    }
}

KERNEL void project_f32(const u8 *weights, const float *input, float *out,
                        u32 columns, u32 rows) {
    const unsigned long long token = block_y();
    input += token * columns;
    out += token * rows;
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 row = block_x() * (block_size() / 32) + tid / 32;
    if (row >= rows) return;
    const float *values = reinterpret_cast<const float *>(weights) + row * columns;
    float sum = 0.0f;
    for (u32 k = lane; k < columns; k += 32)
        sum += values[k] * input[k];
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}

// Small-batch F32 and Q8 projections use an ordered 32 x 32 SIMT tile.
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
            scales[tid] = row < rows ? q8_scale(weights, columns, rows, row, begin / 32) : 0.0f;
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
                    value = static_cast<float>(q8_coefficient(weights, columns, row, column));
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
