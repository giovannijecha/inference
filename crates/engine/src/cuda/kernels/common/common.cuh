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

DEVICE u32 block_z() {
    u32 z;
    asm("mov.u32 %0, %%ctaid.z;" : "=r"(z));
    return z;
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

DEVICE void warp_sync() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

DEVICE float half_value(u16 bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

DEVICE float f32_madd(float left, float right, float addend) {
    float value;
    asm("fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(value) : "f"(left), "f"(right), "f"(addend));
    return value;
}

DEVICE float shuffle_xor(float value, u32 bit) {
    float out;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
        : "=f"(out) : "f"(value), "r"(bit));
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

DEVICE float quiet_nan() {
    float out;
    asm("mov.b32 %0, 0x7fc00000;" : "=f"(out));
    return out;
}

DEVICE u32 float_bits(float value) {
    u32 out;
    asm("mov.b32 %0, %1;" : "=r"(out) : "f"(value));
    return out;
}

DEVICE u32 warp_or_u32(u32 value) {
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        u32 other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
            : "=r"(other) : "r"(value), "r"(bit));
        value |= other;
    }
    return value;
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

#include "common/ordered_sum.cuh"

DEVICE float ordered_scale(u32 width, float epsilon, float *scratch) {
    if (width >= 1024 && block_size() >= 32) {
        if (thread_x() < 32) {
            const float sum = ordered_positive_sum(scratch, width);
            if (thread_x() == 0) scratch[0] = 1.0f / root(sum / static_cast<float>(width) + epsilon);
        }
    } else if (thread_x() == 0) {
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

DEVICE float ordered_rms(const float *source, u32 width, float epsilon, float *scratch) {
    // Coalesced parallel loads and products leave only the dependent F32
    // addition chain serial. Shared storage preserves the original order.
    for (u32 i = thread_x(); i < width; i += block_size())
        scratch[i] = source[i] * source[i];
    barrier();
    return ordered_scale(width, epsilon, scratch);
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

using Q8ScalePlane = const u16 *;

DEVICE Q8ScalePlane q8_scales(const u8 *weights, u32 columns, u32 rows) {
    const u32 padded_rows = (rows + 15) / 16 * 16;
    return reinterpret_cast<const u16 *>(weights + padded_rows * columns);
}

DEVICE float q8_scale_at(Q8ScalePlane plane, u32 tile, u32 row) {
    return half_value(plane[tile * 16 + (row % 8) * 2 + row / 8]);
}

// A fragment lane consumes rows group and group+8 together. Keep their
// original half bits adjacent so one aligned word supplies both scales.
DEVICE void q8_scale_pair(Q8ScalePlane plane, u32 tile, u32 group, float scale[2]) {
    const u32 bits = *reinterpret_cast<const u32 *>(plane + tile * 16 + group * 2);
    scale[0] = half_value(static_cast<u16>(bits));
    scale[1] = half_value(static_cast<u16>(bits >> 16));
}

// One 512-byte fragment contains all 16 rows of a 32-column Q8 block.
// Its four words per lane follow the m16n8k32 A-fragment mapping.
DEVICE i8 q8_coefficient(const u8 *weights, u32 columns, u32 row, u32 column) {
    const u32 tile = (row / 16) * (columns / 32) + column / 32;
    const u32 k = column % 32;
    const u32 lane = (row % 8) * 4 + (k % 16) / 4;
    const u32 word = (row % 16 >= 8 ? 1 : 0) + (k / 16) * 2;
    return static_cast<i8>(weights[tile * 512 + lane * 16 + word * 4 + k % 4]);
}

DEVICE float q8_scale(const u8 *weights, u32 columns, u32 rows, u32 row, u32 block) {
    const u32 tile = (row / 16) * (columns / 32) + block;
    return q8_scale_at(q8_scales(weights, columns, rows), tile, row % 16);
}

DEVICE float q8_weight(const u8 *weights, u32 columns, u32 rows, u32 row, u32 column) {
    return q8_scale(weights, columns, rows, row, column / 32)
        * static_cast<float>(q8_coefficient(weights, columns, row, column));
}

DEVICE u16 f32_to_f16(float value) {
    u16 bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

DEVICE float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exponential(x);
    float lg2_val;
    const float arg = 1.0f + exponential(x);
    asm("lg2.approx.f32 %0, %1;" : "=f"(lg2_val) : "f"(arg));
    return lg2_val * 0.6931471805599453f;
}

DEVICE void mma_f16_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

DEVICE float warp_max_f32(float v) {
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        const float o = shuffle_xor(v, bit);
        v = o > v ? o : v;
    }
    return v;
}
