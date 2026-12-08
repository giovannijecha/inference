// F32 activation transforms and rotary coefficients.
#pragma once
#include "common.cuh"
#include "quantized_pack.cuh"

DEVICE float parallel_rms(const float *input, u32 width, float epsilon, float *scratch) {
    float sum = 0.0f;
    for (u32 i = thread_x(); i < width; i += block_size())
        sum += input[i] * input[i];
    return 1.0f / root(reduce_sum(sum, scratch) / static_cast<float>(width) + epsilon);
}

KERNEL void norm(const float *input, const float *weights, float *out,
                 u32 width, u32 first, float epsilon) {
    SHARED float reduction[4096];
    const float *source = input + (block_x() + first) * width;
    float *dst = out + block_x() * width;
    const float scale = ordered_rms(source, width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size())
        dst[i] = source[i] * scale * weights[i];
}

KERNEL void residual(float *input, float *branch, const float *weights,
                     u32 width, float epsilon) {
    SHARED float reduction[32];
    float *src = branch + block_x() * width;
    float *dst = input + block_x() * width;
    const float scale = parallel_rms(src, width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float normalized = src[i] * scale * weights[i];
        src[i] = normalized;
        dst[i] += normalized;
    }
}

KERNEL void residual_norm(float *input, float *branch, const float *post,
                          const float *pre, float *normalized, u32 width, float epsilon) {
    SHARED float reduction[4096];
    float *src = branch + block_x() * width;
    float *dst = input + block_x() * width;
    float *next = normalized + block_x() * width;
    const float scale = parallel_rms(src, width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = src[i] * scale * post[i];
        src[i] = value;
        const float combined = dst[i] + value;
        dst[i] = combined;
        reduction[i] = combined * combined;
    }
    barrier();
    const float pre_scale = ordered_scale(width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size())
        next[i] = dst[i] * pre_scale * pre[i];
}

// A normalized single-token row is a projection input. Each full warp
// already owns 32 contiguous F32 output values, so encode those values
// before storing them instead of launching a separate packing kernel.
KERNEL void norm_q16(const float *input, const float *weights, float *out,
                     u8 *digits, float *scales, u32 *flags,
                     u32 width, u32 first, float epsilon) {
    SHARED float reduction[32];
    const float *source = input + (block_x() + first) * width;
    float *dst = out + block_x() * width;
    const float scale = parallel_rms(source, width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = source[i] * scale * weights[i];
        dst[i] = value;
        if (digits != nullptr) qpack_store_vector(value, i, digits, scales, flags);
    }
}

DEVICE float residual_pre_scale(float *src, float *dst, const float *post,
                                u32 width, float epsilon, float *reduction) {
    const float scale = parallel_rms(src, width, epsilon, reduction);
    float sum = 0.0f;
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = src[i] * scale * post[i];
        src[i] = value;
        const float combined = dst[i] + value;
        dst[i] = combined;
        sum += combined * combined;
    }
    return 1.0f / root(reduce_sum(sum, reduction) / static_cast<float>(width) + epsilon);
}

KERNEL void residual_norm_q16(float *input, float *branch, const float *post,
                              const float *pre, float *normalized,
                              u8 *digits, float *scales, u32 *flags,
                              u32 width, float epsilon) {
    SHARED float reduction[32];
    float *src = branch + block_x() * width;
    float *dst = input + block_x() * width;
    float *next = normalized + block_x() * width;
    const float pre_scale = residual_pre_scale(src, dst, post, width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = dst[i] * pre_scale * pre[i];
        next[i] = value;
        if (digits != nullptr) qpack_store_vector(value, i, digits, scales, flags);
    }
}

DEVICE u32 qpack_normalized_batch(float value, u32 i, u32 width,
                                   u8 *digits, float *scales, u32 *flags) {
    const Q16Code code = qpack_vector_value(value);
    qpack_store_batch(code, block_x(), i / 32, width / 32, i % 32,
                      digits, scales, flags);
    return code.unsafe;
}

// Complete, aligned token panels use the batch B layout directly. Each
// normalized row is produced and encoded by the same CTA; its aggregate
// flag is published after all of its per-block flags have been written.
KERNEL void norm_q16_batch(const float *input, const float *weights, float *out,
                           u8 *digits, float *scales, u32 *flags,
                           u32 width, u32 first, float epsilon) {
    SHARED float reduction[32];
    SHARED u32 exceptional[8];
    const float *source = input + (block_x() + first) * width;
    float *dst = out + block_x() * width;
    const float scale = parallel_rms(source, width, epsilon, reduction);
    u32 unsafe = 0;
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = source[i] * scale * weights[i];
        dst[i] = value;
        unsafe |= qpack_normalized_batch(value, i, width, digits, scales, flags);
    }
    qpack_finish_token_flags(unsafe, width / 32, grid_size(), block_x(), flags, exceptional);
}

KERNEL void residual_norm_q16_batch(float *input, float *branch, const float *post,
                                   const float *pre, float *normalized,
                                   u8 *digits, float *scales, u32 *flags,
                                   u32 width, float epsilon) {
    SHARED float reduction[32];
    SHARED u32 exceptional[8];
    float *src = branch + block_x() * width;
    float *dst = input + block_x() * width;
    float *next = normalized + block_x() * width;
    const float pre_scale = residual_pre_scale(src, dst, post, width, epsilon, reduction);
    u32 unsafe = 0;
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = dst[i] * pre_scale * pre[i];
        next[i] = value;
        unsafe |= qpack_normalized_batch(value, i, width, digits, scales, flags);
    }
    qpack_finish_token_flags(unsafe, width / 32, grid_size(), block_x(), flags, exceptional);
}

KERNEL void swiglu(float *gate, const float *up, u32 len) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i < len) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + exponential(-g))) * up[i];
    }
}

DEVICE void rotation_pair(float angle, float *out) {
    // A F64 range reduction avoids losing the low bits of the F32 input
    // angle at later positions. CUDA's native trig then acts on [-pi,pi].
    const double a = static_cast<double>(angle);
    const int turns = static_cast<int>(a * 0.15915494309189533577 + 0.5);
    const float reduced = static_cast<float>(a - static_cast<double>(turns) * 6.2831853071795864769);
    float s, c;
    asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(reduced));
    asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(reduced));
    out[0] = s;
    out[1] = c;
}

KERNEL void rotations(const float *frequencies, float *out, u32 pairs,
                      const u32 *cursor, u32 count) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= count * pairs) return;
    const float angle = static_cast<float>(cursor[0] + i / pairs) * frequencies[i % pairs];
    rotation_pair(angle, out + i * 2);
}

KERNEL void rotations_table(const float *table, float *out, u32 pairs,
                            const u32 *cursor, u32 count) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= count * pairs) return;
    const u32 position = cursor[0] + i / pairs;
    out[2 * i] = table[2 * (position * pairs + i % pairs)];
    out[2 * i + 1] = table[2 * (position * pairs + i % pairs) + 1];
}
