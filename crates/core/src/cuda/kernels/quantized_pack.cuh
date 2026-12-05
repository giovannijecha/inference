// Explicit Q8x2 activation profile; F32 inputs remain available for fallback.
#pragma once
#include "common.cuh"

DEVICE u32 qpack_bits(float value) {
    u32 bits;
    asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
}

DEVICE float qpack_abs(float value) {
    float result;
    const u32 bits = qpack_bits(value) & 0x7fffffff;
    asm("mov.b32 %0, %1;" : "=f"(result) : "r"(bits));
    return result;
}

DEVICE u32 qpack_warp_or(u32 value) {
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        u32 other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
            : "=r"(other) : "r"(value), "r"(bit));
        value |= other;
    }
    return value;
}

DEVICE int qpack_round(float value) {
    int rounded;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(rounded) : "f"(value));
    return rounded < -127 ? -127 : rounded > 127 ? 127 : rounded;
}

DEVICE float qpack_sub(float left, float right) {
    float result;
    asm("sub.rn.f32 %0, %1, %2;"
        : "=f"(result) : "f"(left), "f"(right));
    return result;
}

DEVICE bool qpack_normal(float value) {
    const u32 exponent = (qpack_bits(value) >> 23) & 255;
    return exponent != 0 && exponent != 255;
}

// Launch 128 or 256 threads; grid.x = ceil(count*(columns/32)/(threads/32)).
// Digits: count*blocks*64 bytes, scales: count*blocks*2 F32,
// flags: count*blocks u32. A flag selects an exact GPU F32 block dot.
KERNEL void pack_quantized_activations(const float *input, u8 *digits,
                                       float *scales, u32 *flags,
                                       u32 columns, u32 count) {
    const u32 blocks = columns / 32;
    const u32 item = block_x() * (block_size() / 32) + thread_x() / 32;
    if (item >= count * blocks) return;
    const u32 lane = thread_x() % 32;
    const float original = input[(item / blocks) * columns + (item % blocks) * 32 + lane];
    const u32 exponent = (qpack_bits(original) >> 23) & 255;
    const bool nonfinite = qpack_warp_or(exponent == 255) != 0;
    const float maximum = warp_max(qpack_abs(original));
    const u32 max_exponent = (qpack_bits(maximum) >> 23) & 255;
    // Restrict both activation scales and reciprocals to normal F32.
    const bool range = !nonfinite && (maximum == 0.0f ||
        (max_exponent >= 1 && max_exponent <= 254
        && static_cast<int>(max_exponent) - 127 >= -90
        && static_cast<int>(max_exponent) - 127 <= 90));
    const float first = range && maximum != 0.0f ? maximum / 127.0f : 0.0f;
    const float first_inverse = first != 0.0f ? 1.0f / first : 0.0f;
    const bool first_safe = range && (maximum == 0.0f ||
        (qpack_normal(first) && qpack_normal(first_inverse)));
    const int q1 = first_safe && first != 0.0f
        ? qpack_round(original * first_inverse) : 0;
    const float remainder = first_safe
        ? qpack_sub(original, static_cast<float>(q1) * first) : original;
    const float second_maximum = warp_max(qpack_abs(remainder));
    const float second = first_safe && second_maximum != 0.0f
        ? second_maximum / 127.0f : 0.0f;
    const float second_inverse = second != 0.0f ? 1.0f / second : 0.0f;
    const bool second_safe = second_maximum == 0.0f ||
        (qpack_normal(second) && qpack_normal(second_inverse));
    const bool unsafe = qpack_warp_or(nonfinite || !first_safe || !second_safe) != 0;
    const int q2 = !unsafe && second != 0.0f
        ? qpack_round(remainder * second_inverse) : 0;
    digits[item * 64 + lane] = static_cast<u8>(unsafe ? 0 : q1);
    digits[item * 64 + 32 + lane] = static_cast<u8>(unsafe ? 0 : q2);
    if (lane == 0) {
        scales[item * 2] = unsafe ? 0.0f : first;
        scales[item * 2 + 1] = unsafe ? 0.0f : second;
        flags[item] = unsafe;
    }
}
