// Wide Q16 decode: partition gate/up and row groups across warps.
#pragma once
#include "quantized_vector.cuh"

// Select only when rows%32==0 and the input is one encoded Q16 token.
// Launch 256 or 512 threads, grid (rows/32,1,1). Four warp groups cover
// (gate/up) x (two 16-row tiles); each group has threads/128 K splits.
// Warp zero writes 32 contiguous F32 results and their count=1 Q16 encoding.
KERNEL void project_swiglu_q8_quantized_gate_partition(
    const u8 *gate, const u8 *up, const float *input,
    const u8 *digits, const float *scales, const u32 *flags,
    float *out, u8 *out_digits, float *out_scales, u32 *out_flags,
    u32 columns, u32 rows) {
    SHARED float partial[2][2][4][16];
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const u32 warp = tid / 32;
    const u32 splits = block_size() / 128;
    const u32 matrix = warp / (2 * splits);
    const u32 row_tile = (warp / splits) % 2;
    const u32 split = warp % splits;
    const u32 row_group = block_x() * 2 + row_tile;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 blocks = columns / 32;
    const u8 *weights = matrix == 0 ? gate : up;
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
    float sum0 = 0.0f, sum1 = 0.0f;

    for (u32 block = split; block < blocks; block += splits) {
        const u32 tile = row_group * blocks + block;
        u32 b[2][2] = {};
        if (flags[block] == 0)
            quantized_vector_load_b(digits, block, within, b);
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        float dot[2];
        quantized_vector_dots(a, b, scales, flags, input,
                              block, within, dot);
        float weight_scale[2];
        q8_scale_pair(weight_scales, tile, group, weight_scale);
        sum0 += weight_scale[0] * dot[0];
        sum1 += weight_scale[1] * dot[1];
    }
    sum0 += shuffle_xor(sum0, 1);
    sum0 += shuffle_xor(sum0, 2);
    sum1 += shuffle_xor(sum1, 1);
    sum1 += shuffle_xor(sum1, 2);
    if (within == 0) {
        partial[matrix][row_tile][split][group] = sum0;
        partial[matrix][row_tile][split][group + 8] = sum1;
    }
    barrier();

    if (warp == 0) {
        const u32 local_tile = lane / 16;
        const u32 local_row = lane % 16;
        float g = 0.0f, u = 0.0f;
        for (u32 part = 0; part < splits; ++part) {
            g += partial[0][local_tile][part][local_row];
            u += partial[1][local_tile][part][local_row];
        }
        const float value = (g / (1.0f + exponential(-g))) * u;
        const u32 row = block_x() * 32 + lane;
        out[row] = value;
        qpack_store_vector(value, row, out_digits, out_scales, out_flags);
    }
}


