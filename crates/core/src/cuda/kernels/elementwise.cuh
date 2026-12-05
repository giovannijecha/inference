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
DEVICE void norm_q16_store(float value, u32 index, u8 *digits, float *scales, u32 *flags) {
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
        if (digits != nullptr) norm_q16_store(value, i, digits, scales, flags);
    }
}

KERNEL void residual_norm_q16(float *input, float *branch, const float *post,
                              const float *pre, float *normalized,
                              u8 *digits, float *scales, u32 *flags,
                              u32 width, float epsilon) {
    SHARED float reduction[32];
    float *src = branch + block_x() * width;
    float *dst = input + block_x() * width;
    float *next = normalized + block_x() * width;
    const float scale = parallel_rms(src, width, epsilon, reduction);
    float sum = 0.0f;
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = src[i] * scale * post[i];
        src[i] = value;
        const float combined = dst[i] + value;
        dst[i] = combined;
        sum += combined * combined;
    }
    const float pre_scale = 1.0f / root(reduce_sum(sum, reduction) / static_cast<float>(width) + epsilon);
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float value = dst[i] * pre_scale * pre[i];
        next[i] = value;
        if (digits != nullptr) norm_q16_store(value, i, digits, scales, flags);
    }
}

KERNEL void swiglu(float *gate, const float *up, u32 len) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i < len) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + exponential(-g))) * up[i];
    }
}

KERNEL void rotations(const float *frequencies, float *out, u32 pairs,
                      const u32 *cursor, u32 count) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= count * pairs) return;
    const float angle = static_cast<float>(cursor[0] + i / pairs) * frequencies[i % pairs];
    // A F64 range reduction avoids losing the low bits of the F32 input
    // angle at later positions. CUDA's native trig then acts on [-pi,pi].
    const double a = static_cast<double>(angle);
    const int turns = static_cast<int>(a * 0.15915494309189533577 + 0.5);
    const float reduced = static_cast<float>(a - static_cast<double>(turns) * 6.2831853071795864769);
    float s, c;
    asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(reduced));
    asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(reduced));
    out[i * 2] = s;
    out[i * 2 + 1] = c;
}
