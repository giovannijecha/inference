// Compensated INT8 tensor-core Q8_0 projection with F32 activations and state.
#pragma once
#include "common.cuh"

using i64 = long long;
using u64 = unsigned long long;

DEVICE u32 int8_bits(float value) {
    u32 bits;
    asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
}

DEVICE float int8_float(u32 bits) {
    float value;
    asm("mov.b32 %0, %1;" : "=f"(value) : "r"(bits));
    return value;
}

DEVICE u32 int8_shuffle_xor(u32 value, u32 bit) {
    u32 other;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
        : "=r"(other) : "r"(value), "r"(bit));
    return other;
}

DEVICE u32 int8_group_or(u32 value) {
    value |= int8_shuffle_xor(value, 1);
    value |= int8_shuffle_xor(value, 2);
    return value;
}

DEVICE bool int8_group_any(bool predicate) {
    return int8_group_or(static_cast<u32>(predicate)) != 0;
}

DEVICE i64 int8_round(float value) {
    i64 fixed;
    asm("cvt.rni.s64.f32 %0, %1;" : "=l"(fixed) : "f"(value));
    return fixed;
}

DEVICE float int8_sub(float left, float right) {
    float value;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(left), "f"(right));
    return value;
}

DEVICE void int8_load4(const u8 *source, u32 values[4]) {
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
        : "l"(source));
}

DEVICE void int8_load2(const u8 *source, u32 values[2]) {
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];"
        : "=r"(values[0]), "=r"(values[1]) : "l"(source));
}

using U64x2 = u64 __attribute__((ext_vector_type(2)));

DEVICE void int8_load_planes(const u8 *tile, u32 lane, u32 digits[5][2]) {
    // Adjacent pairs use one aligned 16-byte load per lane; the highest
    // signed plane has its own 8-byte fragment. No digit bits are changed.
    u32 pair[4];
    #pragma unroll
    for (u32 p = 0; p < 2; ++p) {
        int8_load4(tile + p * 512 + lane * 16, pair);
        #pragma unroll
        for (u32 i = 0; i < 4; ++i)
            digits[p * 2 + i / 2][i % 2] = pair[i];
    }
    int8_load2(tile + 1024 + lane * 8, digits[4]);
}

// Launch with 128 or 256 threads and grid
// (ceil(ceil(count/8) * (columns/32) / (threads/32)), 1, 1).
// Each warp packs eight tokens' 32 F32 values into five MMA B fragments.
// The exact F32 remainder and a bitmask of its nonzero entries are retained.
KERNEL void pack_activations(const float *input, u8 *digits, float *scales,
                             float *residuals, u32 *flags, u32 columns, u32 count) {
    const u32 blocks = columns / 32;
    const u32 item = block_x() * (block_size() / 32) + thread_x() / 32;
    if (item >= ((count + 7) / 8) * blocks) return;
    const u32 token_group = item / blocks;
    const u32 block = item % blocks;
    const u32 lane = thread_x() % 32;
    const u32 token = token_group * 8 + lane / 4;
    const u32 within = lane % 4;
    float original[8];
    u32 exponent = 0;
    #pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        const u32 k = within * 4 + i % 4 + (i >= 4 ? 16 : 0);
        original[i] = token < count ? input[token * columns + block * 32 + k] : 0.0f;
        const u32 current = (int8_bits(original[i]) >> 23) & 255;
        exponent = exponent > current ? exponent : current;
    }
    for (u32 bit = 2; bit != 0; bit >>= 1) {
        const u32 other = int8_shuffle_xor(exponent, bit);
        exponent = exponent > other ? exponent : other;
    }
    const int unbiased = static_cast<int>(exponent) - 127;
    const bool safe = exponent != 0 && exponent != 255
        && unbiased >= -88 && unbiased <= 87;
    const float scale = safe ? int8_float(static_cast<u32>(unbiased + 89) << 23) : 0.0f;
    const float inverse = safe ? int8_float(static_cast<u32>(165 - unbiased) << 23) : 0.0f;
    i64 fixed[8];
    bool overflow_local = false;
    #pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        fixed[i] = safe ? int8_round(original[i] * inverse) : 0;
        overflow_local |= fixed[i] >= (1LL << 39) || fixed[i] < -(1LL << 39);
    }
    const bool overflow = int8_group_any(overflow_local);
    const bool packed = safe && !overflow;
    u64 bits[8];
    u32 missing = 0;
    #pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        const u32 k = within * 4 + i % 4 + (i >= 4 ? 16 : 0);
        const i64 value = packed ? fixed[i] : 0;
        const float residual = packed
            ? int8_sub(original[i], static_cast<float>(value) * scale)
            : original[i];
        bits[i] = static_cast<u64>(value);
        if (token < count) residuals[token * columns + block * 32 + k] = residual;
        if (residual != 0.0f) missing |= 1u << k;
    }
    u64 words[5];
    #pragma unroll
    for (u32 plane = 0; plane < 5; ++plane) {
        u64 word = 0;
        #pragma unroll
        for (u32 i = 0; i < 8; ++i)
            word |= static_cast<u64>((bits[i] >> (plane * 8)) & 255) << (i * 8);
        words[plane] = word;
    }
    u8 *tile = digits + item * 1280;
    *reinterpret_cast<U64x2 *>(tile + lane * 16) = U64x2{words[0], words[1]};
    *reinterpret_cast<U64x2 *>(tile + 512 + lane * 16) = U64x2{words[2], words[3]};
    *reinterpret_cast<u64 *>(tile + 1024 + lane * 8) = words[4];
    const u32 correction = int8_group_or(missing);
    if (within == 0) {
        const u32 output = item * 8 + lane / 4;
        scales[output] = scale;
        flags[output] = correction;
    }
}

template<bool Signed>
DEVICE void int8_mma(const u32 a[4], const u32 b[2], float fixed[4]) {
    int d[4] = {};
    if (Signed) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    // Each 32-coefficient plane dot fits exactly in F32. Reconstruct all
    // planes with F32 accumulation, the same output precision as the oracle.
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const float digit = static_cast<float>(d[i]);
        asm("fma.rn.f32 %0, %0, 0f43800000, %1;" : "+f"(fixed[i]) : "f"(digit));
    }
}

// One warp computes 16 output rows by eight tokens, with five complete
// INT8 planes per 32-column Q8 block and F32 remainder correction.
KERNEL void batch_q8_int8(const u8 *weights, const u8 *digits,
                          const float *activation_scales, const float *residuals,
                          const u32 *flags, float *out,
                          u32 columns, u32 rows, u32 count) {
    const u32 tid = thread_x();
    const u32 warp = tid / 32;
    const u32 lane = tid % 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = block_x() * 16;
    const u32 token_base = block_y() * (block_size() / 4) + warp * 8;
    const u32 blocks = columns / 32;
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
    float sum[4] = {};

    for (u32 block = 0; block < blocks; ++block) {
        const u32 weight_tile = block_x() * blocks + block;
        const u8 *weight_block = weights + weight_tile * 512;
        u32 a[4];
        int8_load4(weight_block + lane * 16, a);
        float fixed[4] = {};
        const u32 activation_tile = token_base / 8 * blocks + block;
        u32 b[5][2] = {};
        if (token_base < count)
            int8_load_planes(digits + activation_tile * 1280, lane, b);
        #pragma unroll
        for (int plane = 4; plane >= 0; --plane) {
            if (plane == 4) int8_mma<true>(a, b[plane], fixed);
            else int8_mma<false>(a, b[plane], fixed);
        }
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 within_row = group + (i >= 2 ? 8 : 0);
            const u32 row = row_base + within_row;
            const u32 index = token_base + within * 2 + i % 2;
            const u32 item = activation_tile * 8 + within * 2 + i % 2;
            if (row >= rows || index >= count) continue;
            float value = fixed[i] * activation_scales[item];
            u32 mask = flags[item];
            if (mask != 0) {
                float extra = 0.0f;
                while (mask != 0) {
                    const u32 k = __builtin_ctz(mask);
                    mask &= mask - 1;
                    const u32 weight_lane = (within_row % 8) * 4 + (k % 16) / 4;
                    const u32 word = (within_row >= 8 ? 1 : 0) + (k >= 16 ? 2 : 0);
                    const float weight = static_cast<float>(static_cast<i8>(
                        weight_block[weight_lane * 16 + word * 4 + k % 4]));
                    extra += weight * residuals[index * columns + block * 32 + k];
                }
                value += extra;
            }
            sum[i] += q8_scale_at(weight_scales, weight_tile, within_row) * value;
        }
    }
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_base + group + (i >= 2 ? 8 : 0);
        const u32 index = token_base + within * 2 + i % 2;
        if (row < rows && index < count) out[index * rows + row] = sum[i];
    }
}

DEVICE bool int8_warp_any(bool predicate) {
    u32 ballot;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; "
                 "vote.ballot.sync.b32 %0, p, 0xffffffff; }"
                 : "=r"(ballot) : "r"(static_cast<u32>(predicate)));
    return ballot != 0;
}

DEVICE float int8_fma(float left, float right, float addend) {
    float value;
    asm("fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(value) : "f"(left), "f"(right), "f"(addend));
    return value;
}

DEVICE bool int8_scale_product_safe(float scale) {
    const u32 exponent = (int8_bits(scale) >> 23) & 255;
    // The packed scale is zero or a bounded power of two. Every nonzero
    // finite F16 weight scale is at least 2^-24, so a scale >= 2^-102
    // makes their product exactly representable in normal F32.
    return exponent == 0 || exponent >= 25;
}

template<bool Signed>
DEVICE void int8_mma_raw(const u32 a[4], const u32 b[2], int d[4]) {
    if (Signed) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
}

struct Int8Activation {
    float scale[2];
    u32 mask[2];
    bool correction;
    u32 digits[5][2];
};

DEVICE void int8_activation_block(const u8 *digits, const float *scales,
                                 const u32 *flags, u32 tile, u32 lane,
                                 Int8Activation &activation) {
    const u32 item = tile * 8 + (lane % 4) * 2;
    activation.scale[0] = scales[item];
    activation.scale[1] = scales[item + 1];
    activation.mask[0] = flags[item];
    activation.mask[1] = flags[item + 1];
    activation.correction = int8_warp_any(activation.mask[0] != 0 || activation.mask[1] != 0
        || !int8_scale_product_safe(activation.scale[0])
        || !int8_scale_product_safe(activation.scale[1]));
    int8_load_planes(digits + tile * 1280, lane, activation.digits);
}

DEVICE void int8_accumulate_block(const u8 *weights, const Q8ScalePlane weight_scales,
                                 const float *residuals, const Int8Activation &activation,
                                 u32 weight_tile, u32 columns, u32 block, u32 token_base,
                                 u32 lane, float sum[4]) {
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u8 *weight_block = weights + weight_tile * 512;
    const float weight0 = q8_scale_at(weight_scales, weight_tile, group);
    const float weight1 = q8_scale_at(weight_scales, weight_tile, group + 8);
    u32 a[4];
    int8_load4(weight_block + lane * 16, a);
    int dot[5][4] = {};
    int8_mma_raw<true>(a, activation.digits[4], dot[4]);
    #pragma unroll
    for (u32 plane = 0; plane < 4; ++plane)
        int8_mma_raw<false>(a, activation.digits[plane], dot[plane]);
    float fixed[4];
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        // Two adjacent plane dots combine exactly in signed I32;
        // even 32*128*255*257 is below 2^29. Convert each pair once.
        const int high = dot[4][i] * 256 + dot[3][i];
        const int low = dot[1][i] * 256 + dot[0][i];
        const float upper = int8_fma(static_cast<float>(high), 256.0f,
                                     static_cast<float>(dot[2][i]));
        fixed[i] = int8_fma(upper, 65536.0f, static_cast<float>(low));
    }
    if (!activation.correction) {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const float weight = i < 2 ? weight0 : weight1;
            sum[i] = int8_fma(fixed[i], weight * activation.scale[i % 2], sum[i]);
        }
    } else {
        #pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            const u32 within_row = group + (i >= 2 ? 8 : 0);
            const u32 index = token_base + within * 2 + i % 2;
            u32 mask = activation.mask[i % 2];
            float value = fixed[i] * activation.scale[i % 2];
            if (mask != 0) {
                float extra = 0.0f;
                while (mask != 0) {
                    const u32 k = __builtin_ctz(mask);
                    mask &= mask - 1;
                    const u32 weight_lane = (within_row % 8) * 4 + (k % 16) / 4;
                    const u32 word = (within_row >= 8 ? 1 : 0) + (k >= 16 ? 2 : 0);
                    const float encoded = static_cast<float>(static_cast<i8>(
                        weight_block[weight_lane * 16 + word * 4 + k % 4]));
                    extra += encoded * residuals[index * columns + block * 32 + k];
                }
                value += extra;
            }
            sum[i] += (i < 2 ? weight0 : weight1) * value;
        }
    }
}

// Select only when rows are a multiple of 16 and count a multiple of
// threads/4. The generic kernel handles every other shape.
KERNEL void batch_q8_int8_full(const u8 *weights, const u8 *digits,
                               const float *activation_scales, const float *residuals,
                               const u32 *flags, float *out,
                               u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = block_x() * 16;
    const u32 token_base = block_y() * (block_size() / 4) + thread_x() / 32 * 8;
    const u32 blocks = columns / 32;
    const Q8ScalePlane weight_scales = q8_scales(weights, columns, rows);
    float sum[4] = {};

    for (u32 block = 0; block < blocks; ++block) {
        Int8Activation activation;
        int8_activation_block(digits, activation_scales, flags,
                              token_base / 8 * blocks + block, lane, activation);
        int8_accumulate_block(weights, weight_scales, residuals, activation,
                             block_x() * blocks + block, columns, block, token_base, lane, sum);
    }
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_base + group + (i >= 2 ? 8 : 0);
        const u32 index = token_base + within * 2 + i % 2;
        out[index * rows + row] = sum[i];
    }
}

// Two independent full projections reuse every activation digit load.
// Gating occurs only after both complete F32 dot products are available.
KERNEL void batch_q8_int8_swiglu(const u8 *gate, const u8 *up, const u8 *digits,
                                const float *activation_scales, const float *residuals,
                                const u32 *flags, float *out,
                                u32 columns, u32 rows, u32 count) {
    const u32 lane = thread_x() % 32;
    const u32 group = lane / 4;
    const u32 within = lane % 4;
    const u32 row_base = block_x() * 16;
    const u32 token_base = block_y() * (block_size() / 4) + thread_x() / 32 * 8;
    const u32 blocks = columns / 32;
    const Q8ScalePlane gate_scales = q8_scales(gate, columns, rows);
    const Q8ScalePlane up_scales = q8_scales(up, columns, rows);
    float g[4] = {}, u[4] = {};
    for (u32 block = 0; block < blocks; ++block) {
        Int8Activation activation;
        int8_activation_block(digits, activation_scales, flags,
                              token_base / 8 * blocks + block, lane, activation);
        const u32 tile = block_x() * blocks + block;
        int8_accumulate_block(gate, gate_scales, residuals, activation,
                             tile, columns, block, token_base, lane, g);
        int8_accumulate_block(up, up_scales, residuals, activation,
                             tile, columns, block, token_base, lane, u);
    }
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 row = row_base + group + (i >= 2 ? 8 : 0);
        const u32 index = token_base + within * 2 + i % 2;
        out[index * rows + row] = (g[i] / (1.0f + exponential(-g[i]))) * u[i];
    }
}
