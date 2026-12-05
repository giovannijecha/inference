// Explicit Q16 activation profile; F32 inputs remain available for fallback.
#pragma once
#include "common.cuh"

DEVICE u32 qpack_bits(float value) {
    u32 bits;
    asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
}

DEVICE u32 qpack_warp_or(u32 value) {
    u32 result;
    asm("redux.sync.or.b32 %0, %1, -1;" : "=r"(result) : "r"(value));
    return result;
}

DEVICE int qpack_round(float value) {
    int rounded;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(rounded) : "f"(value));
    return rounded < -32639 ? -32639 : rounded > 32639 ? 32639 : rounded;
}

DEVICE bool qpack_normal(float value) {
    const u32 exponent = (qpack_bits(value) >> 23) & 255;
    return exponent != 0 && exponent != 255;
}

struct Q16Code {
    u8 low;
    u8 high;
    float scale;
    u32 unsafe;
};

// Every lane in the warp supplies one F32 value from the same 32-value block.
// This can be called by a future fused producer before storing activations.
DEVICE Q16Code qpack_vector_value(float original) {
    // Nonnegative IEEE F32 bit patterns are ordered by magnitude. Infinity
    // and NaNs are above all finite patterns, so this single native integer
    // reduction detects the original nonfinite condition as well.
    const u32 magnitude = qpack_bits(original) & 0x7fffffff;
    u32 maximum_bits;
    asm("redux.sync.max.u32 %0, %1, -1;"
        : "=r"(maximum_bits) : "r"(magnitude));
    float maximum;
    asm("mov.b32 %0, %1;" : "=f"(maximum) : "r"(maximum_bits));
    const u32 max_exponent = (maximum_bits >> 23) & 255;
    const bool nonfinite = max_exponent == 255;
    // Keep scale, reciprocal, and reconstructed products in normal finite F32.
    const bool range = !nonfinite && (maximum == 0.0f ||
        (max_exponent >= 1 && max_exponent <= 254
        && static_cast<int>(max_exponent) - 127 >= -90
        && static_cast<int>(max_exponent) - 127 <= 90));
    float scale = 0.0f, inverse = 0.0f;
    if (range && maximum != 0.0f) {
        scale = maximum / 32639.0f;
        inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
    }
    // The magnitude, scale and inverse are warp-uniform. No additional
    // lane reduction or broadcast is required.
    const bool unsafe = nonfinite || !range ||
        (maximum != 0.0f && (!qpack_normal(scale) || !qpack_normal(inverse)));
    const int fixed = !unsafe && scale != 0.0f
        ? qpack_round(original * inverse) : 0;
    const int low = static_cast<int>((static_cast<u32>(fixed + 128) & 255)) - 128;
    const int high = (fixed - low) / 256;
    return Q16Code{static_cast<u8>(low), static_cast<u8>(high),
                   unsafe ? 0.0f : scale, static_cast<u32>(unsafe)};
}

DEVICE void qpack_store_vector(float value, u32 index, u8 *digits, float *scales, u32 *flags) {
    const Q16Code code = qpack_vector_value(value);
    const u32 block = index / 32;
    const u32 lane = index % 32;
    digits[block * 64 + lane] = code.low;
    digits[block * 64 + 32 + lane] = code.high;
    if (lane == 0) {
        scales[block] = code.scale;
        flags[block] = code.unsafe;
    }
}

DEVICE void qpack_store_batch(const Q16Code &code, u32 token, u32 block,
                              u32 blocks, u32 lane, u8 *digits,
                              float *scales, u32 *flags) {
    const u32 tile = token / 8 * blocks + block;
    const u32 target_lane = token % 8 * 4 + lane % 16 / 4;
    const u32 byte = (lane >= 16 ? 4 : 0) + lane % 4;
    digits[tile * 512 + target_lane * 16 + byte] = code.low;
    digits[tile * 512 + target_lane * 16 + 8 + byte] = code.high;
    if (lane == 0) {
        scales[tile * 8 + token % 8] = code.scale;
        flags[tile * 8 + token % 8] = code.unsafe;
    }
}

DEVICE void qpack_finish_token_flags(u32 unsafe, u32 blocks, u32 padded,
                                     u32 token, u32 *flags, u32 *exceptional) {
    const u32 warp = thread_x() / 32;
    if (thread_x() % 32 == 0) exceptional[warp] = unsafe;
    barrier();
    if (warp == 0) {
        const u32 lane = thread_x() % 32;
        const u32 aggregate = qpack_warp_or(
            lane < block_size() / 32 ? exceptional[lane] : 0);
        if (lane == 0) flags[padded * blocks + token] = aggregate;
    }
}

// Launch 128 or 256 threads. For count=1, grid.x=ceil(blocks/warps), digits
// are row-major low32/high32 and scales/flags have blocks entries. Otherwise
// grid.x=ceil(count.next_multiple_of(8)*blocks/warps); digits are
// ceil(count/8)*blocks*512 bytes and scales/flags each ceil(count/8)*blocks*8.
// A flag selects an exact original-input GPU F32 block dot.
KERNEL void pack_quantized_activations(const float *input, u8 *digits,
                                       float *scales, u32 *flags,
                                       u32 columns, u32 count) {
    const u32 blocks = columns / 32;
    const u32 item = block_x() * (block_size() / 32) + thread_x() / 32;
    const u32 padded = count == 1 ? 1 : (count + 7) / 8 * 8;
    if (item >= padded * blocks) return;
    const u32 lane = thread_x() % 32;
    const u32 token = item / blocks;
    const u32 block = item % blocks;
    if (token >= count) {
        qpack_store_batch(Q16Code{}, token, block, blocks, lane, digits, scales, flags);
        return;
    }
    const Q16Code code = qpack_vector_value(input[token * columns + block * 32 + lane]);
    if (count == 1) {
        digits[block * 64 + lane] = code.low;
        digits[block * 64 + 32 + lane] = code.high;
        if (lane == 0) {
            scales[block] = code.scale;
            flags[block] = code.unsafe;
        }
    } else {
        qpack_store_batch(code, token, block, blocks, lane, digits, scales, flags);
    }
}

// One CTA encodes a token and publishes whether any of its blocks require
// the original-F32 correction. The flag tail follows all per-block flags.
// Aligned tiled consumers can select their branch once, before the K loop.
KERNEL void pack_quantized_tokens(const float *input, u8 *digits,
                                 float *scales, u32 *flags,
                                 u32 columns, u32 count) {
    SHARED u32 exceptional[32];
    const u32 padded = (count + 7) / 8 * 8;
    const u32 blocks = columns / 32;
    const u32 token = block_x();
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const u32 warps = block_size() / 32;
    u32 unsafe = 0;
    for (u32 block = warp; block < blocks; block += warps) {
        const Q16Code code = token < count
            ? qpack_vector_value(input[token * columns + block * 32 + lane])
            : Q16Code{};
        qpack_store_batch(code, token, block, blocks, lane, digits, scales, flags);
        unsafe |= code.unsafe;
    }
    qpack_finish_token_flags(unsafe, blocks, padded, token, flags, exceptional);
}
