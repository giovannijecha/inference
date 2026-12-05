// Original CUDA C++ device helpers; no host SDK or device library required.
#pragma once

#define DEVICE __attribute__((device)) __attribute__((always_inline)) inline
#define KERNEL extern "C" __attribute__((global))
#define SHARED __attribute__((shared))

using u32 = unsigned int;
using u16 = unsigned short;
using u8 = unsigned char;
using i8 = signed char;

DEVICE u32 thread_x() {
    u32 x;
    asm("mov.u32 %0, %%tid.x;" : "=r"(x));
    return x;
}

DEVICE u32 block_x() {
    u32 x;
    asm("mov.u32 %0, %%ctaid.x;" : "=r"(x));
    return x;
}

DEVICE u32 block_y() {
    u32 y;
    asm("mov.u32 %0, %%ctaid.y;" : "=r"(y));
    return y;
}

DEVICE u32 block_size() {
    u32 x;
    asm("mov.u32 %0, %%ntid.x;" : "=r"(x));
    return x;
}

DEVICE u32 grid_size() {
    u32 x;
    asm("mov.u32 %0, %%nctaid.x;" : "=r"(x));
    return x;
}

DEVICE void barrier() {
    asm volatile("bar.sync 0;" ::: "memory");
}

DEVICE float half_value(u16 bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

DEVICE float shuffle_xor(float value, u32 bit) {
    float out;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
        : "=f"(out) : "f"(value), "r"(bit));
    return out;
}

DEVICE float shuffle_index(float value, u32 lane) {
    float out;
    asm("shfl.sync.idx.b32 %0, %1, %2, 31, -1;"
        : "=f"(out) : "f"(value), "r"(lane));
    return out;
}

DEVICE float warp_sum(float value) {
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1)
        value += shuffle_xor(value, bit);
    return value;
}

DEVICE float warp_max(float value) {
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        const float other = shuffle_xor(value, bit);
        value = value > other ? value : other;
    }
    return value;
}

DEVICE float negative_infinity() {
    float out;
    asm("mov.b32 %0, 0xff800000;" : "=f"(out));
    return out;
}

DEVICE float reduce_sum(float value, float *scratch) {
    const u32 tid = thread_x();
    value = warp_sum(value);
    if ((tid & 31) == 0) scratch[tid / 32] = value;
    barrier();
    if (tid < 32) {
        value = tid < block_size() / 32 ? scratch[tid] : 0.0f;
        value = warp_sum(value);
        if (tid == 0) scratch[0] = value;
    }
    barrier();
    const float result = scratch[0];
    barrier();
    return result;
}

DEVICE float reduce_max(float value, float *scratch) {
    const u32 tid = thread_x();
    value = warp_max(value);
    if ((tid & 31) == 0) scratch[tid / 32] = value;
    barrier();
    if (tid < 32) {
        value = tid < block_size() / 32 ? scratch[tid] : negative_infinity();
        value = warp_max(value);
        if (tid == 0) scratch[0] = value;
    }
    barrier();
    const float result = scratch[0];
    barrier();
    return result;
}

DEVICE float root(float x) {
    float out;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

DEVICE float ordered_rms(const float *source, u32 width, float epsilon, float *scratch) {
    // Coalesced parallel loads and products leave only the dependent F32
    // addition chain serial. Shared storage preserves the original order.
    for (u32 i = thread_x(); i < width; i += block_size())
        scratch[i] = source[i] * source[i];
    barrier();
    if (thread_x() == 0) {
        float sum = 0.0f;
        // Retain the scalar oracle's F32 addition order in the scale.
        #pragma unroll 16
        for (u32 i = 0; i < width; ++i)
            sum += scratch[i];
        scratch[0] = 1.0f / root(sum / static_cast<float>(width) + epsilon);
    }
    barrier();
    return scratch[0];
}

DEVICE float exponential(float x) {
    float out;
    const float binary = x * 1.4426950408889634f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(out) : "f"(binary));
    return out;
}

DEVICE float sigmoid(float x) {
    return 1.0f / (1.0f + exponential(-x));
}

DEVICE const u16 *q8_scales(const u8 *weights, u32 columns, u32 rows) {
    return reinterpret_cast<const u16 *>(weights + rows * columns);
}

DEVICE float q8_weight(const u8 *weights, u32 columns, u32 rows, u32 row, u32 column) {
    const u16 *scales = q8_scales(weights, columns, rows);
    const float scale = half_value(scales[row * (columns / 32) + column / 32]);
    return scale * static_cast<float>(static_cast<i8>(weights[row * columns + column]));
}
