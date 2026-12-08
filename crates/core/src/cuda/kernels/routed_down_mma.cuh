// Full F32 activation planes applied to selected Q5_0 and Q8_0 expert rows.
#pragma once
#include "projection_int8.cuh"
#include "encoded.cuh"

// Expand four one-bit values into bit 4 of four separate bytes.
DEVICE u32 q5_high_bytes(u32 x) {
    return ((x & 1) << 4) | ((x & 2) << 11) | ((x & 4) << 18) | ((x & 8) << 25);
}

DEVICE u32 q5_signed_bytes(u32 x) {
    const u32 sign = x ^ 0x10101010u;
    return sign | ((sign & 0x10101010u) * 15u);
}

// The original GGUF nibbles and high bit plane require just one pair of
// four-column fragments per row; no expanded resident copy of Q5 weights.
DEVICE void q5_mma_fragment(const u8 *block, u32 part, u32 &left, u32 &right) {
    const u32 codes = encoded_u32(block + 6 + part * 4);
    const u32 high = encoded_u32(block + 2) >> (part * 4);
    left = q5_signed_bytes((codes & 0x0f0f0f0fu) | q5_high_bytes(high));
    right = q5_signed_bytes(((codes >> 4) & 0x0f0f0f0fu) | q5_high_bytes(high >> 16));
}

template<bool Q8>
DEVICE int down_mma_code(const u8 *weight_block, const u8 *q5, u32 row, u32 k) {
    if (Q8) {
        const u32 lane = (row % 8) * 4 + (k % 16) / 4;
        const u32 word = (row >= 8 ? 1 : 0) + (k >= 16 ? 2 : 0);
        return static_cast<i8>(weight_block[lane * 16 + word * 4 + k % 4]);
    }
    const u32 low = (q5[6 + k % 16] >> (4 * (k / 16))) & 15;
    const u32 high = (encoded_u32(q5 + 2) >> k) & 1;
    return static_cast<int>(low | (high << 4)) - 16;
}

template<bool Q8>
DEVICE void routed_down_mma_rows(const u8 *weights, const float *input, const u8 *digits,
                                 const float *scales, const u32 *flags, const float *residuals,
                                 float *out, u32 columns, u32 rows, u32 row_group,
                                 const u32 *slots, u32 count) {
    const u32 lane = thread_x() % 32, group = lane / 4, part = lane % 4;
    const u32 row_base = row_group * 16, blocks = columns / 32;
    const Q8ScalePlane weights_scales = Q8 ? q8_scales(weights, columns, rows) : nullptr;
    const u32 fragment_route = slots[group < count ? group : 0];
    const u32 route[2] = {slots[part * 2 < count ? part * 2 : 0],
                         slots[part * 2 + 1 < count ? part * 2 + 1 : 0]};
    const u8 *row[2] = {
        weights + static_cast<unsigned long long>(row_base + group) * blocks * 22,
        weights + static_cast<unsigned long long>(row_base + group + 8) * blocks * 22};
    float sum[4] = {};
    for (u32 b = 0; b < blocks; ++b) {
        const u32 tile = row_group * blocks + b;
        const u8 *weight_block = Q8 ? weights + tile * 512 : nullptr;
        const u8 *q5[2] = {Q8 ? nullptr : row[0] + b * 22,
                            Q8 ? nullptr : row[1] + b * 22};
        float weight_scale[2];
        u32 fragment[4];
        if (Q8) {
            int8_load4(weight_block + lane * 16, fragment);
            q8_scale_pair(weights_scales, tile, group, weight_scale);
        } else {
            q5_mma_fragment(q5[0], part, fragment[0], fragment[2]);
            q5_mma_fragment(q5[1], part, fragment[1], fragment[3]);
            weight_scale[0] = half_value(encoded_u16(q5[0]));
            weight_scale[1] = half_value(encoded_u16(q5[1]));
        }
        Int8Activation activation;
        const u32 f = (fragment_route / 8) * blocks + b;
        int8_load_planes(digits + f * 1280, (fragment_route % 8) * 4 + part, activation.digits);
        #pragma unroll
        for (u32 j = 0; j < 2; ++j) {
            const u32 item = ((route[j] / 8) * blocks + b) * 8 + route[j] % 8;
            activation.scale[j] = scales[item];
            activation.mask[j] = flags[item];
        }
        float fixed[4];
        int8_fixed_dot(fragment, activation, fixed);
        #pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            if (part * 2 + j % 2 >= count) continue;
            const u32 row_id = group + (j / 2) * 8;
            const float xs = activation.scale[j % 2], ws = weight_scale[j / 2];
            u32 mask = activation.mask[j % 2];
            const u32 token = route[j % 2];
            if (!mask && int8_scale_product_safe(xs)) {
                sum[j] = f32_madd(fixed[j], ws * xs, sum[j]);
            } else if (xs && int8_scale_product_safe(xs)) {
                float correction = 0.0f;
                const float *r = residuals + token * columns + b * 32;
                while (mask) {
                    const u32 k = __builtin_ctz(mask);
                    mask &= mask - 1;
                    correction += static_cast<float>(down_mma_code<Q8>(weight_block,q5[j / 2],row_id,k)) * r[k];
                }
                sum[j] += ws * f32_madd(fixed[j], xs, correction);
            } else {
                const float *x = input + token * columns + b * 32;
                for (u32 k = 0; k < 32; ++k) {
                    const float w = ws * static_cast<float>(down_mma_code<Q8>(weight_block,q5[j / 2],row_id,k));
                    sum[j] += w * x[k];
                }
            }
        }
    }
    #pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        if (part * 2 + j % 2 < count)
            out[route[j % 2] * rows + row_base + group + (j / 2) * 8] = sum[j];
    }
}

KERNEL void routed_down_mma(const unsigned long long *table, const float *input,
                            const u8 *digits, const float *scales, const u32 *flags,
                            const float *residuals, float *out, const u32 *plan,
                            u32 columns, u32 rows, u32 tokens, u32 max_groups, u32 kind) {
    const u32 routes = tokens * 8, group = block_y();
    if (group >= plan[routes + 3 * max_groups]) return;
    const u32 *desc = plan + routes + group * 3;
    const u32 row_group = block_x() * 4 + thread_x() / 32;
    if (row_group * 16 >= rows) return;
    const auto *w = reinterpret_cast<const u8 *>(table[2 * 64 + desc[0]]);
    if (kind == 8)
        routed_down_mma_rows<true>(w,input,digits,scales,flags,residuals,out,columns,rows,row_group,plan + desc[1],desc[2]);
    else
        routed_down_mma_rows<false>(w,input,digits,scales,flags,residuals,out,columns,rows,row_group,plan + desc[1],desc[2]);
}
