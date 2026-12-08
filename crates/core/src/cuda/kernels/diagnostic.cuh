// Test-only serial dot probes for F32 routers and packed Q8_0 matrices.
#pragma once
#include "projection.cuh"

KERNEL void positive_sum_probe(const float *terms, float *out, u32 width) {
    const u32 row = block_x();
    const float *values = terms + row * width;
    const float fast = ordered_positive_sum(values, width);
    if (thread_x() == 0) {
        float serial = 0.0f;
        for (u32 i = 0; i < width; ++i) serial += values[i];
        out[2 * row] = fast;
        out[2 * row + 1] = serial;
    }
}

KERNEL void project_f32_serial(const u8 *weights, const float *input, float *out,
                               u32 columns, u32 rows) {
    const unsigned long long token = block_y();
    const u32 row = block_x() * block_size() + thread_x();
    if (row >= rows) return;
    const float *w = reinterpret_cast<const float *>(weights) + row * columns;
    const float *x = input + token * columns;
    float sum = 0.0f;
    for (u32 k = 0; k < columns; ++k) sum += w[k] * x[k];
    out[token * rows + row] = sum;
}

DEVICE void project_q8_tile_scalar(const u8 *weights, const float *x, float *out,
                                   u32 columns, u32 rows, u32 group) {
    const u32 row = group * block_size() + thread_x();
    if (row >= rows) return;
    float sum = 0.0f;
    for (u32 block = 0; block < columns / 32; ++block) {
        float dot = 0.0f;
        for (u32 j = 0; j < 32; ++j)
            dot += static_cast<float>(q8_coefficient(weights, columns, row, block * 32 + j))
                * x[block * 32 + j];
        sum += q8_scale(weights, columns, rows, row, block) * dot;
    }
    out[row] = sum;
}

KERNEL void project_q8_scalar(const u8 *weights, const float *input, float *out,
                              u32 columns, u32 rows) {
    const unsigned long long token = block_y();
    project_q8_tile_scalar(weights, input + token * columns, out + token * rows,
                           columns, rows, block_x());
}
