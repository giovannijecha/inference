// CPU-ordered projections with parallel coefficient reads and certified sums.
#pragma once
#include "encoded.cuh"
#include "ordered_signed_sum.cuh"

DEVICE void ordered_encoded_tile(const u8 *weights, const float *x, float *out,
                                 u32 columns, u32 rows, u32 kind, u32 group,
                                 float *terms) {
    const u32 warp = thread_x() / 32, lane = thread_x() % 32;
    const u32 row = group * 4 + warp;
    if (row >= rows) return;
    float sum = 0.0f;
    u32 hits = 0;
    for (u32 k = 0; k < columns; k += 32) {
        const float product = encoded_at(weights,row,columns,k+lane,kind) * x[k+lane];
        sum = ordered_signed32(sum,product,terms + warp * 32,hits);
    }
    if (lane == 0) out[row] = sum;
}

KERNEL void project_encoded_ordered_warp(const u8 *weights, const float *input,
                                        float *out, u32 columns, u32 rows, u32 kind) {
    SHARED float terms[128];
    const unsigned long long token = block_y();
    ordered_encoded_tile(weights,input + token * columns,out + token * rows,
                         columns,rows,kind,block_x(),terms);
}

KERNEL void project_f32_ordered_warp(const u8 *weights, const float *input,
                                    float *out, u32 columns, u32 rows) {
    SHARED float terms[128];
    const u32 warp = thread_x() / 32, lane = thread_x() % 32;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;
    const unsigned long long token = block_y();
    const float *w = reinterpret_cast<const float *>(weights) + static_cast<unsigned long long>(row) * columns;
    const float *x = input + token * columns;
    float sum = 0.0f;
    u32 hits = 0;
    for (u32 k = 0; k < columns; k += 32)
        sum = ordered_signed32(sum,w[k+lane] * x[k+lane],terms + warp * 32,hits);
    if (lane == 0) out[token * rows + row] = sum;
}

KERNEL void routed_project_ordered_warp(const unsigned long long *table, const float *router,
                                        const float *input, float *first_out, float *second_out,
                                        u32 columns, u32 rows, u32 kind, u32 down) {
    SHARED float terms[128];
    const u32 route = block_y(), token = route / 8;
    const float selected = router[token * 64 + route % 8];
    const u32 groups = (rows + 3) / 4;
    const u32 role = down ? 2 : block_x() / groups;
    const u32 group = block_x() % groups;
    float *out = (role == 1 ? second_out : first_out) + route * rows;
    if (!(selected >= 0.0f && selected < 64.0f && selected == static_cast<float>(static_cast<u32>(selected)))) {
        const u32 row = group * 4 + thread_x() / 32;
        if (thread_x() % 32 == 0 && row < rows) out[row] = __builtin_nanf("");
        return;
    }
    const u8 *weights = reinterpret_cast<const u8 *>(table[role * 64 + static_cast<u32>(selected)]);
    const float *x = input + (down ? route : token) * columns;
    ordered_encoded_tile(weights,x,out,columns,rows,kind,group,terms);
}
