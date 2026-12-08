// Experimental Q4_K prefill over original GGUF nibbles and F32 activations.
#pragma once
#include "projection_int8.cuh"
#include "encoded.cuh"

#include "q4_tiles.cuh"

KERNEL void q4_block_sums(const float *input, float *sums, u32 blocks) {
    const u32 b = block_x() * block_size() + thread_x();
    if (b >= blocks) return;
    double sum = 0.0;
    for (u32 k = 0; k < 32; ++k) sum += static_cast<double>(input[b * 32 + k]);
    sums[b] = static_cast<float>(sum);
}

// One warp computes sixteen output rows for up to eight real tokens.
// The ordinary encoded projection remains available for unaligned row counts.
template<bool Packed, bool Routed>
DEVICE void q4_mma_rows(const u8 *weights, const float *input, const float *input_sums,
                        const u8 *digits, const float *scales, const u32 *flags,
                        float *out, u32 columns, u32 rows, u32 row_group,
                        u32 first, u32 n, const u32 *slots,
                        const float *residuals, u32 masked) {
    const u32 lane = thread_x() & 31, group = lane / 4, part = lane % 4;
    const u32 row_base = row_group * 16;
    const u32 stride = encoded_row_bytes(4, columns), blocks = columns / 32;
    // The B fragment and the two columns of the output fragment map to
    // different tokens. Predicated padding repeats a live input and never writes.
    const u32 fragment_token = Routed ? slots[group < n ? group : 0] / 8 : first + group;
    u32 dst[2], src[2];
    for (u32 i = 0; i < 2; ++i) {
        const u32 local = part * 2 + i;
        dst[i] = Routed ? slots[local < n ? local : 0] : first + local;
        src[i] = Routed ? dst[i] / 8 : dst[i];
    }
    const u8 *row[2] = {
        weights + static_cast<unsigned long long>(row_base + group) * stride,
        weights + static_cast<unsigned long long>(row_base + group + 8) * stride
    };
    float result[4] = {};
    u32 pair_codes[4];
    for (u32 b = 0; b < blocks; ++b) {
        const u32 g = b % 8;
        const u8 *tile = Packed ? weights + (static_cast<unsigned long long>(row_group) *
            (columns / 256) + b / 8) * Q4_TILE_BYTES : nullptr;
        const u8 *base[2] = {Packed ? nullptr : row[0] + (b / 8) * 144,
                             Packed ? nullptr : row[1] + (b / 8) * 144};
        const Q4Affine affine[2] = {
            Packed ? q4_tile_affine(tile,group,g) : q4_affine(base[0],g),
            Packed ? q4_tile_affine(tile,group + 8,g) : q4_affine(base[1],g)};
        Int8Activation activation;
        const u32 fragment_tile = (fragment_token / 8) * blocks + b;
        int8_load_planes(digits + fragment_tile * 1280, (fragment_token % 8) * 4 + part, activation.digits);
        for (u32 i = 0; i < 2; ++i) {
            const u32 token = src[i];
            const u32 item = ((token / 8) * blocks + b) * 8 + token % 8;
            activation.scale[i] = scales[item];
            activation.mask[i] = flags[item];
        }
        u32 fragment[4];
        if (!(g & 1)) {
            if (Packed) {
                int8_load4(tile + (g / 2) * 512 + lane * 16, pair_codes);
            } else {
                #pragma unroll
                for (u32 j = 0; j < 4; ++j) {
                    const u8 *p = base[j % 2] + 16 + (g / 2) * 32 + part * 4 + (j / 2) * 16;
                    pair_codes[j] = *reinterpret_cast<const u32 *>(p);
                }
            }
        }
        #pragma unroll
        for (u32 j = 0; j < 4; ++j)
            fragment[j] = (pair_codes[j] >> ((g & 1) * 4)) & 0x0f0f0f0fu;
        float fixed[4];
        int8_fixed_dot(fragment, activation, fixed);
        #pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            if (part * 2 + j % 2 >= n) continue;
            const u32 token = src[j % 2];
            const Q4Affine f = affine[j / 2];
            const float xs = activation.scale[j % 2];
            const float product = xs * f.scale;
            const u32 exp = (int8_bits(product) >> 23) & 255;
            const bool valid_scale = !xs || !f.scale || (exp > 0 && exp < 255);
            const float shift = f.minimum ? f.minimum * input_sums[token * blocks + b] : 0.0f;
            const u32 mask = activation.mask[j % 2];
            if (f.exact && !mask && valid_scale &&
                ((int8_bits(shift) >> 23) & 255) != 255) {
                result[j] += f32_madd(fixed[j], product, -shift);
            } else {
                if (masked && f.exact && mask && xs && valid_scale &&
                    ((int8_bits(shift) >> 23) & 255) != 255) {
                    // The stored remainder retains the complete original
                    // F32 input. Only its nonzero positions require a dot.
                    float extra = 0.0f;
                    u32 bits = mask;
                    const float *r = residuals + token * columns + b * 32;
                    while (bits) {
                        const u32 k = __builtin_ctz(bits);
                        bits &= bits - 1;
                        const u32 code = Packed ? q4_tile_code(tile,group + (j / 2) * 8,g,k)
                            : (base[j / 2][16 + (g / 2) * 32 + k] >> ((g & 1) * 4)) & 15;
                        extra += static_cast<float>(code) * r[k];
                    }
                    const float value = f32_madd(fixed[j],product,f.scale * extra - shift);
                    if ((int8_bits(value) & 0x7f800000u) != 0x7f800000u) {
                        result[j] += value;
                        continue;
                    }
                }
                const float *x = input + token * columns + b * 32;
                for (u32 k = 0; k < 32; ++k) {
                    float weight = Packed ? f.scale * static_cast<float>(
                        q4_tile_code(tile,group + (j / 2) * 8,g,k)) - f.minimum :
                        encoded_weight(row[j / 2], b * 32 + k, 4);
                    result[j] += weight * x[k];
                }
            }
        }
    }
    #pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        if (part * 2 + j % 2 < n)
            out[dst[j % 2] * rows + row_base + group + (j / 2) * 8] = result[j];
    }
}

KERNEL void q4_mma_prefill(const u8 *w, const float *x, const float *sums,
                           const u8 *digits, const float *scales, const u32 *flags,
                           float *out, u32 columns, u32 rows, u32 count,
                           const float *residuals, u32 masked) {
    const u32 first = (block_y() * (block_size() / 32) + thread_x() / 32) * 8;
    if (first < count)
        q4_mma_rows<false,false>(w,x,sums,digits,scales,flags,out,columns,rows,block_x(),first,count-first,nullptr,residuals,masked);
}

KERNEL void q4_tile_mma_prefill(const u8 *w, const float *x, const float *sums,
                                const u8 *digits, const float *scales, const u32 *flags,
                                float *out, u32 columns, u32 rows, u32 count,
                                const float *residuals, u32 masked) {
    const u32 first = (block_y() * (block_size() / 32) + thread_x() / 32) * 8;
    if (first < count)
        q4_mma_rows<true,false>(w,x,sums,digits,scales,flags,out,columns,rows,block_x(),first,count-first,nullptr,residuals,masked);
}

// Each CTA owns one expert's token group, gate or up role, and up to four
// 16-row output tiles. Only the original token rows are packed, once per layer.
KERNEL void q4_routed_mma(const unsigned long long *table, const float *input,
                          const float *sums, const u8 *digits, const float *scales,
                          const u32 *flags, float *gate, float *up, const u32 *plan,
                          u32 columns, u32 rows, u32 count, u32 max_groups, u32 packed,
                          const float *residuals, u32 masked) {
    const u32 routes = count * 8, group = block_y();
    if (group >= plan[routes + 3 * max_groups]) return;
    const u32 *descriptor = plan + routes + 3 * group;
    const u32 groups = (rows + 63) / 64;
    const u32 role = block_x() / groups;
    const u32 row_group = (block_x() % groups) * 4 + thread_x() / 32;
    if (row_group * 16 >= rows) return;
    const u8 *weights = reinterpret_cast<const u8 *>(table[role * 64 + descriptor[0]]);
    if (packed)
        q4_mma_rows<true,true>(weights,input,sums,digits,scales,flags,role ? up : gate,
            columns,rows,row_group,0,descriptor[2],plan + descriptor[1],residuals,masked);
    else
        q4_mma_rows<false,true>(weights,input,sums,digits,scales,flags,role ? up : gate,
            columns,rows,row_group,0,descriptor[2],plan + descriptor[1],residuals,masked);
}
