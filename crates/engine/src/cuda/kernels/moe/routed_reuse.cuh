// Reuse the resident Q8 or Q5 weights across selected token rows while
// retaining the existing single-route accumulation and reduction order.
#pragma once
#include "projection/projection.cuh"

template<bool Down>
DEVICE void reuse_inputs(const float *input, const u32 *slots, u32 columns,
                         u32 count, const float *(&x)[4], u32 (&routes)[4]) {
    #pragma unroll
    for (u32 item = 0; item < 4; ++item) {
        routes[item] = slots[item < count ? item : 0];
        x[item] = input + static_cast<unsigned long long>(Down ? routes[item] : routes[item] / 8) * columns;
    }
}

template<bool Down>
DEVICE void reused_q8_tile(const u8 *weights, const float *input, float *out,
                           u32 columns, u32 rows, u32 row_group, const u32 *slots, u32 count) {
    SHARED float partial[4][8][16];
    const u32 tid = thread_x(), lane = tid % 32, warp = tid / 32;
    const u32 group = lane / 4, within = lane % 4;
    const u32 blocks = columns / 32;
    const Q8ScalePlane scales = q8_scales(weights, columns, rows);
    const float *x[4];
    u32 routes[4];
    reuse_inputs<Down>(input,slots,columns,count,x,routes);
    float sums[4][2] = {};
    for (u32 block = warp; block < blocks; block += 8) {
        const u32 tile = row_group * blocks + block;
        const U32x4 q = *reinterpret_cast<const U32x4 *>(weights + tile * 512 + lane * 16);
        float scale[2];
        q8_scale_pair(scales, tile, group, scale);
        #pragma unroll
        for (u32 item = 0; item < 4; ++item) {
            if (item >= count) continue;
            const F32x4 *a = reinterpret_cast<const F32x4 *>(x[item] + block * 32 + within * 4);
            const F32x4 left = a[0], right = a[4];
            const float p0 = dot_four(q[0], left) + dot_four(q[2], right);
            const float p1 = dot_four(q[1], left) + dot_four(q[3], right);
            sums[item][0] += scale[0] * p0;
            sums[item][1] += scale[1] * p1;
        }
    }
    #pragma unroll
    for (u32 item = 0; item < 4; ++item) {
        if (item >= count) continue;
        #pragma unroll
        for (u32 r = 0; r < 2; ++r) {
            float sum = sums[item][r];
            sum += shuffle_xor(sum, 1);
            sum += shuffle_xor(sum, 2);
            if (within == 0) partial[item][warp][group + r * 8] = sum;
        }
    }
    barrier();
    if (tid < count * 16) {
        const u32 item = tid / 16, row = row_group * 16 + tid % 16;
        if (row < rows) {
            float value = 0.0f;
            #pragma unroll
            for (u32 w = 0; w < 8; ++w) value += partial[item][w][tid % 16];
            out[static_cast<unsigned long long>(routes[item]) * rows + row] = value;
        }
    }
}

template<bool Down>
DEVICE void reused_q5_tile(const u8 *weights, const float *input, float *out,
                           u32 columns, u32 rows, u32 row_group, const u32 *slots, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 row = row_group * 4 + thread_x() / 32;
    if (row >= rows) return;
    const float *x[4];
    u32 routes[4];
    reuse_inputs<Down>(input,slots,columns,count,x,routes);
    const u8 *encoded = weights + static_cast<unsigned long long>(row) * (columns / 32) * 22;
    float sum[4] = {};
    for (u32 b = 0; b < columns / 32; ++b) {
        const u8 *block = encoded + 22 * b;
        const u32 low = (block[6 + lane % 16] >> (4 * (lane / 16))) & 15;
        const u32 high = (encoded_u32(block + 2) >> lane) & 1;
        const float p = half_value(encoded_u16(block))
            * static_cast<float>(static_cast<int>(low | (high << 4)) - 16);
        #pragma unroll
        for (u32 item = 0; item < 4; ++item) {
            if (item < count) sum[item] += p * x[item][b * 32 + lane];
        }
    }
    #pragma unroll
    for (u32 item = 0; item < 4; ++item) {
        if (item >= count) continue;
        const float value = warp_sum(sum[item]);
        if (lane == 0) out[static_cast<unsigned long long>(routes[item]) * rows + row] = value;
    }
}

KERNEL void routed_project_reuse(const unsigned long long *table,
                                 const float *input, float *first_out, float *second_out,
                                 const u32 *plan, u32 columns, u32 rows, u32 count,
                                 u32 max_groups, u32 kind, u32 down) {
    const u32 routes = count * 8, group = block_y();
    if (group >= plan[routes + 3 * max_groups]) return;
    const u32 *desc = plan + routes + group * 3;
    const u32 row_tiles = (rows + (kind == 8 ? 15 : 3)) / (kind == 8 ? 16 : 4);
    const u32 role = down ? 2 : block_x() / row_tiles;
    const u32 tile = block_x() % row_tiles;
    const auto *w = reinterpret_cast<const u8 *>(table[role * 64 + desc[0]]);
    float *output = role == 1 ? second_out : first_out;
    const u32 *slots = plan + desc[1];
    if (kind == 8) {
        if (down) reused_q8_tile<true>(w,input,output,columns,rows,tile,slots,desc[2]);
        else reused_q8_tile<false>(w,input,output,columns,rows,tile,slots,desc[2]);
    } else {
        if (down) reused_q5_tile<true>(w,input,output,columns,rows,tile,slots,desc[2]);
        else reused_q5_tile<false>(w,input,output,columns,rows,tile,slots,desc[2]);
    }
}
