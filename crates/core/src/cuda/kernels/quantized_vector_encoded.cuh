// Fused Q16 decode gate/up, SwiGLU, and encoding for the down projection.
#pragma once
#include "quantized_vector.cuh"

// Select only when rows%32==0. Launch 256 threads and grid (rows/32,1,1).
// Eight warps cover two 16-row groups; four warps split K in each group.
// Warp zero writes 32 contiguous F32 results and their count=1 Q16 encoding.
KERNEL void project_swiglu_q8_quantized_encoded(
    const u8 *gate, const u8 *up, const float *input,
    const u8 *digits, const float *scales, const u32 *flags,
    float *out, u8 *out_digits, float *out_scales, u32 *out_flags,
    u32 columns, u32 rows) {
    SHARED float partial[2][2][4][16];
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 warp = tid / 32;
    const u32 row_tile = warp / 4;
    const u32 split = warp % 4;
    const u32 row_group = block_x() * 2 + row_tile;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 blocks = columns / 32;
    const Q8ScalePlane gate_scales = q8_scales(gate, columns, rows);
    const Q8ScalePlane up_scales = q8_scales(up, columns, rows);
    float sums[4] = {};

    for (u32 block = split; block < blocks; block += 4) {
        const u32 tile = row_group * blocks + block;
        u32 b[2][2] = {};
        if (flags[block] == 0)
            quantized_vector_load_b(digits, block, within, b);
        const u8 *panels[2] = {gate + tile * 512, up + tile * 512};
        const Q8ScalePlane weight_scales[2] = {gate_scales, up_scales};
        #pragma unroll
        for (u32 matrix = 0; matrix < 2; ++matrix) {
            u32 a[4];
            int8_load4(panels[matrix] + lane * 16, a);
            float dot[2];
            quantized_vector_dots(a, b, scales, flags, input,
                                  block, within, dot);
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
        if (within == 0)
            partial[i / 2][row_tile][split][group + (i % 2) * 8] = sums[i];
    }
    barrier();

    if (warp == 0) {
        const u32 local_row_tile = lane / 16;
        const u32 local_row = lane % 16;
        float g = 0.0f, u = 0.0f;
        #pragma unroll
        for (u32 part = 0; part < 4; ++part) {
            g += partial[0][local_row_tile][part][local_row];
            u += partial[1][local_row_tile][part][local_row];
        }
        const float value = (g / (1.0f + exponential(-g))) * u;
        const u32 row = block_x() * 32 + lane;
        out[row] = value;
        qpack_store_vector(value, row, out_digits, out_scales, out_flags);
    }
}
