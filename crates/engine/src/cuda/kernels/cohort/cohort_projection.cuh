// Strict F32 Q8 projections reuse each packed weight fragment across lanes.
#pragma once
#include "projection/projection.cuh"

template<u32 MaxTokens, bool Gated>
DEVICE void cohort_project_q8_tile(const u8 *weights, const u8 *up,
                                   const float *input, float *out,
                                   u32 columns, u32 rows, u32 count, u32 row_group) {
    SHARED float partial[Gated ? 2 : 1][8][MaxTokens][16];
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 warp = tid / 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = row_group * 16;
    const u32 blocks = columns / 32;
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
    const Q8ScalePlane up_scales = Gated ? q8_scales(up, columns, rows) : weight_scales;
    float sums[Gated ? 2 : 1][MaxTokens][2] = {};
    for (u32 block = warp; block < blocks; block += 8) {
        const u32 tile = row_group * blocks + block;
        const U32x4 q = *reinterpret_cast<const U32x4 *>(weights + tile * 512 + lane * 16);
        U32x4 u = {};
        if (Gated)
            u = *reinterpret_cast<const U32x4 *>(up + tile * 512 + lane * 16);
        float scale[2], up_scale[2];
        q8_scale_pair(weight_scales, tile, group, scale);
        if (Gated) q8_scale_pair(up_scales, tile, group, up_scale);
        #pragma unroll
        for (u32 token = 0; token < MaxTokens; ++token) {
            if (token >= count) continue;
            const F32x4 *x = reinterpret_cast<const F32x4 *>(
                input + token * columns + block * 32 + within * 4);
            const F32x4 a = x[0], c = x[4];
            sums[0][token][0] += scale[0] * (dot_four(q[0], a) + dot_four(q[2], c));
            sums[0][token][1] += scale[1] * (dot_four(q[1], a) + dot_four(q[3], c));
            if (Gated) {
                sums[1][token][0] += up_scale[0] * (dot_four(u[0], a) + dot_four(u[2], c));
                sums[1][token][1] += up_scale[1] * (dot_four(u[1], a) + dot_four(u[3], c));
            }
        }
    }
    #pragma unroll
    for (u32 token = 0; token < MaxTokens; ++token) {
        if (token >= count) continue;
        for (u32 which = 0; which < (Gated ? 2u : 1u); ++which) {
            float left = sums[which][token][0];
            float right = sums[which][token][1];
            left += shuffle_xor(left, 1);
            left += shuffle_xor(left, 2);
            right += shuffle_xor(right, 1);
            right += shuffle_xor(right, 2);
            if (within == 0) {
                partial[which][warp][token][group] = left;
                partial[which][warp][token][group + 8] = right;
            }
        }
    }
    barrier();
    if (tid >= 16 || row_base + tid >= rows) return;
    #pragma unroll
    for (u32 token = 0; token < MaxTokens; ++token) {
        if (token >= count) continue;
        float value = 0.0f, up_value = 0.0f;
        #pragma unroll
        for (u32 part = 0; part < 8; ++part) {
            value += partial[0][part][token][tid];
            if (Gated) up_value += partial[1][part][token][tid];
        }
        out[token * rows + row_base + tid] = Gated
            ? (value / (1.0f + exponential(-value))) * up_value : value;
    }
}

KERNEL void cohort_project_q8_four(const u8 *weights, const float *input,
                                   float *out, u32 columns, u32 rows, u32 count) {
    cohort_project_q8_tile<4, false>(weights, nullptr, input, out, columns, rows, count, block_x());
}

KERNEL void cohort_project_q8_eight(const u8 *weights, const float *input,
                                    float *out, u32 columns, u32 rows, u32 count) {
    cohort_project_q8_tile<8, false>(weights, nullptr, input, out, columns, rows, count, block_x());
}

KERNEL void cohort_swiglu_q8_four(const u8 *gate, const u8 *up, const float *input,
                                  float *out, u32 columns, u32 rows, u32 count) {
    cohort_project_q8_tile<4, true>(gate, up, input, out, columns, rows, count, block_x());
}

KERNEL void cohort_swiglu_q8_eight(const u8 *gate, const u8 *up, const float *input,
                                   float *out, u32 columns, u32 rows, u32 count) {
    cohort_project_q8_tile<8, true>(gate, up, input, out, columns, rows, count, block_x());
}

template<u32 MaxTokens>
DEVICE void cohort_project_group4(
    const u8 *w0, const u8 *w1, const u8 *w2, const u8 *w3,
    const float *input, float *y0, float *y1, float *y2, float *y3,
    u32 columns, u32 r0, u32 r1, u32 r2, u32 r3, u32 count) {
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
    cohort_project_q8_tile<MaxTokens, false>(weights, nullptr, input, out,
                                              columns, rows, count, tile);
}

KERNEL void cohort_project_q8_group4_four(
    const u8 *w0, const u8 *w1, const u8 *w2, const u8 *w3,
    const float *input, float *y0, float *y1, float *y2, float *y3,
    u32 columns, u32 r0, u32 r1, u32 r2, u32 r3, u32 count) {
    cohort_project_group4<4>(w0, w1, w2, w3, input, y0, y1, y2, y3,
                             columns, r0, r1, r2, r3, count);
}

KERNEL void cohort_project_q8_group4_eight(
    const u8 *w0, const u8 *w1, const u8 *w2, const u8 *w3,
    const float *input, float *y0, float *y1, float *y2, float *y3,
    u32 columns, u32 r0, u32 r1, u32 r2, u32 r3, u32 count) {
    cohort_project_group4<8>(w0, w1, w2, w3, input, y0, y1, y2, y3,
                             columns, r0, r1, r2, r3, count);
}
