// Four K partitions share one live eight-token Q16 tile in a decode cohort.
#pragma once
#include "quantized_projection.cuh"

template<bool Gated>
DEVICE void cohort_quantized_split_k(
    const u8 *weights, const u8 *up, const float *input,
    const u8 *digits, const float *scales, const u32 *flags,
    float *out, u32 columns, u32 rows, u32 count, u32 row_group) {
    SHARED float partial[Gated ? 2 : 1][4][32][4];
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const u32 blocks = columns / 32;
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
    const Q8ScalePlane up_scales = Gated ? q8_scales(up, columns, rows) : weight_scales;
    float gate[4] = {}, value[4] = {};
    for (u32 block = warp; block < blocks; block += 4) {
        u32 activation[2][2];
        quantized_load_b(digits, 0, block, blocks, count, lane, activation);
        quantized_accumulate(weights, weight_scales, input, scales, flags,
                             activation, columns, rows, count,
                             row_group, 0, block, lane, gate);
        if (Gated)
            quantized_accumulate(up, up_scales, input, scales, flags,
                                 activation, columns, rows, count,
                                 row_group, 0, block, lane, value);
    }
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        partial[0][warp][lane][i] = gate[i];
        if (Gated) partial[1][warp][lane][i] = value[i];
    }
    barrier();
    if (warp != 0) return;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_group * 16 + group + (i >= 2 ? 8 : 0);
        const u32 token = within * 2 + i % 2;
        if (row >= rows || token >= count) continue;
        float sum = partial[0][0][lane][i];
        #pragma unroll
        for (u32 part = 1; part < 4; ++part)
            sum += partial[0][part][lane][i];
        if (Gated) {
            float up_sum = partial[1][0][lane][i];
            #pragma unroll
            for (u32 part = 1; part < 4; ++part)
                up_sum += partial[1][part][lane][i];
            sum = (sum / (1.0f + exponential(-sum))) * up_sum;
        }
        out[token * rows + row] = sum;
    }
}

KERNEL void cohort_q8_quantized_split_k(
    const u8 *weights, const float *input, const u8 *digits,
    const float *scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    cohort_quantized_split_k<false>(weights, nullptr, input, digits,
                                    scales, flags, out, columns, rows, count, block_x());
}

KERNEL void cohort_q8_quantized_swiglu_split_k(
    const u8 *gate, const u8 *up, const float *input, const u8 *digits,
    const float *scales, const u32 *flags, float *out,
    u32 columns, u32 rows, u32 count) {
    cohort_quantized_split_k<true>(gate, up, input, digits,
                                   scales, flags, out, columns, rows, count, block_x());
}

KERNEL void cohort_q8_quantized_group4_split_k(
    const u8 *w0, const u8 *w1, const u8 *w2, const u8 *w3,
    const float *input, const u8 *digits, const float *scales, const u32 *flags,
    float *y0, float *y1, float *y2, float *y3,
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
    cohort_quantized_split_k<false>(weights, nullptr, input, digits,
        scales, flags, out, columns, rows, count, tile);
}
