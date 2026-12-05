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

DEVICE bool int8_group_any(bool predicate) {
    u32 value = predicate;
    value |= int8_shuffle_xor(value, 1);
    value |= int8_shuffle_xor(value, 2);
    return value != 0;
}

DEVICE bool int8_warp_any(bool predicate) {
    u32 ballot;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; "
                 "vote.ballot.sync.b32 %0, p, 0xffffffff; }"
                 : "=r"(ballot) : "r"(static_cast<u32>(predicate)));
    return ballot != 0;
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

// Launch with 128 or 256 threads and grid
// (ceil(ceil(count/8) * (columns/32) / (threads/32)), 1, 1).
// Each warp packs eight tokens' 32 F32 values into five MMA B fragments.
// Scales and flags remain token-major; residuals remain token-major F32.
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
    bool missing = !packed;
    #pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        const u32 k = within * 4 + i % 4 + (i >= 4 ? 16 : 0);
        const i64 value = packed ? fixed[i] : 0;
        const float residual = packed
            ? int8_sub(original[i], static_cast<float>(value) * scale)
            : original[i];
        bits[i] = static_cast<u64>(value);
        if (token < count) residuals[token * columns + block * 32 + k] = residual;
        missing |= residual != 0.0f;
    }
    #pragma unroll
    for (u32 plane = 0; plane < 5; ++plane) {
        u64 word = 0;
        #pragma unroll
        for (u32 i = 0; i < 8; ++i)
            word |= ((bits[i] >> (plane * 8)) & 255) << (i * 8);
        *reinterpret_cast<u64 *>(digits + (item * 5 + plane) * 256 + lane * 8) = word;
    }
    const bool correction = int8_group_any(missing);
    if (token < count && within == 0) {
        const u32 output = token * blocks + block;
        scales[output] = scale;
        flags[output] = correction;
    }
}

DEVICE void int8_mma_signed(const u32 a[4], const u32 b[2], i64 fixed[4]) {
    asm volatile(
        "{ .reg .s32 d<4>; .reg .s64 q; "
        "mov.s32 d0, 0; mov.s32 d1, 0; mov.s32 d2, 0; mov.s32 d3, 0; "
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{d0, d1, d2, d3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{d0, d1, d2, d3}; "
        "cvt.s64.s32 q, d0; shl.b64 %0, %0, 8; add.s64 %0, %0, q; "
        "cvt.s64.s32 q, d1; shl.b64 %1, %1, 8; add.s64 %1, %1, q; "
        "cvt.s64.s32 q, d2; shl.b64 %2, %2, 8; add.s64 %2, %2, q; "
        "cvt.s64.s32 q, d3; shl.b64 %3, %3, 8; add.s64 %3, %3, q; }"
        : "+l"(fixed[0]), "+l"(fixed[1]), "+l"(fixed[2]), "+l"(fixed[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

DEVICE void int8_mma_unsigned(const u32 a[4], const u32 b[2], i64 fixed[4]) {
    asm volatile(
        "{ .reg .s32 d<4>; .reg .s64 q; "
        "mov.s32 d0, 0; mov.s32 d1, 0; mov.s32 d2, 0; mov.s32 d3, 0; "
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{d0, d1, d2, d3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{d0, d1, d2, d3}; "
        "cvt.s64.s32 q, d0; shl.b64 %0, %0, 8; add.s64 %0, %0, q; "
        "cvt.s64.s32 q, d1; shl.b64 %1, %1, 8; add.s64 %1, %1, q; "
        "cvt.s64.s32 q, d2; shl.b64 %2, %2, 8; add.s64 %2, %2, q; "
        "cvt.s64.s32 q, d3; shl.b64 %3, %3, 8; add.s64 %3, %3, q; }"
        : "+l"(fixed[0]), "+l"(fixed[1]), "+l"(fixed[2]), "+l"(fixed[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

// Launch with 128 or 256 threads and grid
// (ceil(rows/16), ceil(count/(threads/4)), 1).
// Each warp computes 16 output rows x 8 tokens. Weights have padded rows;
// each row group and Q8 block stores 32 aligned A fragments of 16 bytes.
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
    const u32 token = token_base + group;
    const u32 blocks = columns / 32;
    const u32 padded_rows = ((rows + 15) / 16) * 16;
    const u16 *weight_scales = reinterpret_cast<const u16 *>(weights + padded_rows * columns);
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 block = 0; block < blocks; ++block) {
        u32 a[4];
        const u8 *weight_block = weights + (block_x() * blocks + block) * 512;
        int8_load4(weight_block + lane * 16, a);
        i64 fixed_dot[4] = {0, 0, 0, 0};
        for (int plane = 4; plane >= 0; --plane) {
            u32 b[2] = {0, 0};
            if (token_base < count) {
                const u8 *base = digits +
                    ((token_base / 8 * blocks + block) * 5 + plane) * 256;
                int8_load2(base + lane * 8, b);
            }
            if (plane == 4) int8_mma_signed(a, b, fixed_dot);
            else int8_mma_unsigned(a, b, fixed_dot);
        }
        const bool correction = int8_warp_any(
            token < count && flags[token * blocks + block] != 0);
        #pragma unroll
        for (u32 output = 0; output < 4; ++output) {
            const u32 row = row_base + group + (output >= 2 ? 8 : 0);
            const u32 index = token_base + within * 2 + output % 2;
            const u32 item = index * blocks + block;
            // The integer dot is exact; convert once at the F32 output boundary.
            float value = index < count
                ? static_cast<float>(fixed_dot[output]) * activation_scales[item]
                : 0.0f;
            if (correction && row < rows && index < count && flags[item] != 0) {
                float extra = 0.0f;
                for (u32 k = 0; k < 32; ++k) {
                    const u32 within_row = group + (output >= 2 ? 8 : 0);
                    const u32 weight_lane = (within_row % 8) * 4 + (k % 16) / 4;
                    const u32 word = (within_row >= 8 ? 1 : 0) + (k >= 16 ? 2 : 0);
                    const float weight = static_cast<float>(static_cast<i8>(
                        weight_block[weight_lane * 16 + word * 4 + k % 4]));
                    extra += weight * residuals[index * columns + block * 32 + k];
                }
                value += extra;
            }
            if (row < rows && index < count)
                sum[output] += half_value(weight_scales[
                    (block_x() * blocks + block) * 16 + group + (output >= 2 ? 8 : 0)]) * value;
        }
    }
    #pragma unroll
    for (u32 output = 0; output < 4; ++output) {
        const u32 row = row_base + group + (output >= 2 ? 8 : 0);
        const u32 index = token_base + within * 2 + output % 2;
        if (row < rows && index < count) out[index * rows + row] = sum[output];
    }
}
