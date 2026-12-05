// Q16 single-token projection over original Q8_0 weight fragments.
#pragma once
#include "quantized_projection.cuh"

DEVICE int quantized_dp4a(u32 weights, u32 activation, int sum) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(result) : "r"(weights), "r"(activation), "r"(sum));
    return result;
}

DEVICE float quantized_vector_exact(const u32 a[4], const float *input,
                                    u32 block, u32 within, u32 row) {
    float dot = 0.0f;
    const u32 first = row == 0 ? 0 : 1;
    for (u32 half = 0; half < 2; ++half) {
        const u32 packed = a[first + half * 2];
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const float weight = static_cast<float>(static_cast<i8>(packed >> (i * 8)));
            dot += weight * input[block * 32 + half * 16 + within * 4 + i];
        }
    }
    return dot;
}

DEVICE void quantized_vector_load_b(const u8 *digits, u32 block,
                                    u32 within, u32 b[2][2]) {
    #pragma unroll
    for (u32 plane = 0; plane < 2; ++plane) {
        const u8 *base = digits + block * 64 + plane * 32 + within * 4;
        b[plane][0] = *reinterpret_cast<const u32 *>(base);
        b[plane][1] = *reinterpret_cast<const u32 *>(base + 16);
    }
}

template<bool Check = true>
DEVICE void quantized_vector_dots(const u32 a[4], const u32 b[2][2],
                                  const float *scales, const u32 *flags,
                                  const float *input, u32 block, u32 within,
                                  float result[2]) {
    if (Check && flags[block] != 0) {
        result[0] = quantized_vector_exact(a, input, block, within, 0);
        result[1] = quantized_vector_exact(a, input, block, within, 1);
        return;
    }
    int dot[2][2] = {};
    #pragma unroll
    for (u32 plane = 0; plane < 2; ++plane) {
        dot[0][plane] = quantized_dp4a(a[0], b[plane][0],
                                       quantized_dp4a(a[2], b[plane][1], 0));
        dot[1][plane] = quantized_dp4a(a[1], b[plane][0],
                                       quantized_dp4a(a[3], b[plane][1], 0));
    }
    result[0] = static_cast<float>(dot[0][1] * 256 + dot[0][0]) * scales[block];
    result[1] = static_cast<float>(dot[1][1] * 256 + dot[1][0]) * scales[block];
}

template<bool Check>
DEVICE void quantized_vector_accumulate(
    const u8 *weights, const float *input, const u8 *digits,
    const float *scales, const u32 *flags, u32 columns, u32 rows,
    u32 row_group, u32 lane, u32 split, u32 stride,
    float &sum0, float &sum1) {
    const u32 blocks = columns / 32;
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
    for (u32 block = split; block < blocks; block += stride) {
        const u32 tile = row_group * blocks + block;
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        u32 b[2][2] = {};
        if (!Check || flags[block] == 0)
            quantized_vector_load_b(digits, block, lane % 4, b);
        float dot[2];
        quantized_vector_dots<Check>(a, b, scales, flags, input,
                                      block, lane % 4, dot);
        float weight_scale[2];
        q8_scale_pair(weight_scales, tile, lane / 4, weight_scale);
        sum0 += weight_scale[0] * dot[0];
        sum1 += weight_scale[1] * dot[1];
    }
}

// Certify the K blocks assigned to this warp once. If any block needs the
// original F32 input, the checked loop keeps the per-block correction.
DEVICE void quantized_vector_warp(
    const u8 *weights, const float *input, const u8 *digits,
    const float *scales, const u32 *flags, u32 columns, u32 rows,
    u32 row_group, u32 lane, u32 split, u32 stride,
    float &sum0, float &sum1) {
    u32 unsafe = 0;
    for (u32 block = split + lane * stride; block < columns / 32;
         block += 32 * stride)
        unsafe |= flags[block];
    if (qpack_warp_or(unsafe) != 0)
        quantized_vector_accumulate<true>(weights, input, digits, scales, flags,
            columns, rows, row_group, lane, split, stride, sum0, sum1);
    else
        quantized_vector_accumulate<false>(weights, input, digits, scales, flags,
            columns, rows, row_group, lane, split, stride, sum0, sum1);
}

DEVICE void quantized_vector_tile(const u8 *weights, const float *input,
                                  const u8 *digits, const float *scales,
                                  const u32 *flags, float *out,
                                  u32 columns, u32 rows, u32 row_group) {
    SHARED float partial[16][16];
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 warp = tid / 32;
    const u32 warps = block_size() / 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = row_group * 16;
    float sum0 = 0.0f, sum1 = 0.0f;
    quantized_vector_warp(weights, input, digits, scales, flags, columns, rows,
                          row_group, lane, warp, warps, sum0, sum1);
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
        float result = 0.0f;
        for (u32 w = 0; w < warps; ++w) result += partial[w][tid];
        out[row_base + tid] = result;
    }
}

// Reuse one count=1 pack. Launch 128, 256 or 512 threads, grid ceil(rows/16).
KERNEL void project_q8_quantized(const u8 *weights, const float *input,
                                 const u8 *digits, const float *scales,
                                 const u32 *flags, float *out,
                                 u32 columns, u32 rows) {
    quantized_vector_tile(weights, input, digits, scales, flags,
                          out, columns, rows, block_x());
}

// Four projections share the same packed activation. Grid.x is the sum of
// ceil(ri/16), matching the existing Q8 group4 dispatch.
KERNEL void project_q8_quantized_group4(
    const u8 *w0, const u8 *w1, const u8 *w2, const u8 *w3,
    const float *input, const u8 *digits, const float *scales, const u32 *flags,
    float *y0, float *y1, float *y2, float *y3,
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
    quantized_vector_tile(weights, input, digits, scales, flags,
                          out, columns, rows, tile);
}

// Fused gate/up and SwiGLU, same launch as project_q8_quantized.
KERNEL void project_swiglu_q8_quantized(
    const u8 *gate, const u8 *up, const float *input,
    const u8 *digits, const float *scales, const u32 *flags,
    float *out, u32 columns, u32 rows) {
    SHARED float partial[2][8][16];
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 warp = tid / 32;
    const u32 warps = block_size() / 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_group = block_x();
    const u32 row_base = row_group * 16;
    const u32 blocks = columns / 32;
    const Q8ScalePlane gate_scales = q8_scales(gate, columns, rows);
    const Q8ScalePlane up_scales = q8_scales(up, columns, rows);
    float sums[4] = {};
    for (u32 block = warp; block < blocks; block += warps) {
        const u32 tile = row_group * blocks + block;
        const u8 *panels[2] = {gate + tile * 512, up + tile * 512};
        const Q8ScalePlane weight_scales[2] = {gate_scales, up_scales};
        u32 b[2][2] = {};
        if (flags[block] == 0) quantized_vector_load_b(digits, block, within, b);
        #pragma unroll
        for (u32 matrix = 0; matrix < 2; ++matrix) {
            u32 a[4];
            int8_load4(panels[matrix] + lane * 16, a);
            float dot[2];
            quantized_vector_dots(a, b, scales, flags, input, block, within, dot);
            float weight_scale[2];
            q8_scale_pair(weight_scales[matrix], tile, group, weight_scale);
            sums[matrix * 2] += weight_scale[0] * dot[0];
            sums[matrix * 2 + 1] += weight_scale[1] * dot[1];
        }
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
