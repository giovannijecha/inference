// F32 activation transforms and rotary coefficients.
#pragma once
#include "common/common.cuh"
#include "projection/balanced_mmq.cuh"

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

KERNEL void swiglu(float *gate, const float *up, u32 len) {
    const u32 idx = block_x() * block_size() + thread_x();
    if ((len & 3u) == 0) {
        if (idx < (len >> 2)) {
            F32x4 g = reinterpret_cast<const F32x4 *>(gate)[idx];
            const F32x4 u = reinterpret_cast<const F32x4 *>(up)[idx];
            F32x4 out;
            #pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                out[j] = (g[j] / (1.0f + exponential(-g[j]))) * u[j];
            }
            reinterpret_cast<F32x4 *>(gate)[idx] = out;
        }
    } else if (idx < len) {
        const float g = gate[idx];
        gate[idx] = (g / (1.0f + exponential(-g))) * up[idx];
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

KERNEL void add_inplace(float *dst, const float *src, u32 len) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i < len) dst[i] += src[i];
}

KERNEL void weighted_accumulate(float *dst, const float *src, float weight,
                                u32 length, u32 first) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= length) return;
    const float value = src[i] * weight;
    if (first != 0) dst[i] = value;
    else dst[i] += value;
}

KERNEL void concat_hidden(const float *embedding, const float *hidden,
                          float *out, u32 width, u32 count) {
    const u32 idx = block_x() * block_size() + thread_x();
    const u32 stride = 2u * width;
    if (idx >= count * stride) return;
    const u32 t = idx / stride;
    const u32 c = idx - t * stride;
    out[idx] = c < width ? embedding[static_cast<u64>(t) * width + c]
                         : hidden[static_cast<u64>(t) * width + (c - width)];
}

// Fused hidden += branch; normed = rms_norm(hidden, weight) in one F32x4 pass.
// Grid: [count, 1, 1], Block: 256.
KERNEL void add_residual_norm(float *hidden, const float *branch,
                              const float *weight, float *normed,
                              u32 width, float eps) {
    SHARED float reduction[32];
    const u32 t = block_x();
    const u32 tid = thread_x();
    const unsigned long long base = static_cast<unsigned long long>(t) * width;
    float *h = hidden + base;
    const float *b = branch + base;
    float *y = normed + base;

    float sq = 0.0f;
    if ((width & 3u) == 0) {
        const u32 vec4 = width >> 2;
        for (u32 i = tid; i < vec4; i += 256) {
            const F32x4 hv = reinterpret_cast<const F32x4 *>(h)[i];
            const F32x4 bv = reinterpret_cast<const F32x4 *>(b)[i];
            const F32x4 v = hv + bv;
            reinterpret_cast<F32x4 *>(h)[i] = v;
            sq += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        }
        const float inv = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(width) + eps);
        for (u32 i = tid; i < vec4; i += 256) {
            const F32x4 hv = reinterpret_cast<const F32x4 *>(h)[i];
            const F32x4 wv = reinterpret_cast<const F32x4 *>(weight)[i];
            reinterpret_cast<F32x4 *>(y)[i] = hv * wv * inv;
        }
    } else {
        for (u32 i = tid; i < width; i += 256) {
            const float v = h[i] + b[i];
            h[i] = v;
            sq += v * v;
        }
        const float inv = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(width) + eps);
        for (u32 i = tid; i < width; i += 256) {
            y[i] = h[i] * inv * weight[i];
        }
    }
}

DEVICE void pack_q8_1_warp_val(float v, u32 idx, u8 *digits, float *scales, float *sums) {
    float amax = v < 0.0f ? -v : v;
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        const float oa = shuffle_xor(amax, bit);
        amax = oa > amax ? oa : amax;
    }
    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int r = int8_round_small(v * inv);
    if (r > 127) r = 127;
    if (r < -127) r = -127;
    digits[idx] = static_cast<u8>(static_cast<i8>(r));
    int q_sum = r;
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        q_sum += static_cast<int>(int8_shuffle_xor(static_cast<u32>(q_sum), bit));
    }
    if ((thread_x() & 31) == 0) {
        const u32 block = idx >> 5;
        scales[block] = scale;
        sums[block] = scale * static_cast<float>(q_sum);
    }
}

// Fused hidden += branch; normed = rms_norm(hidden, weight) + single-row Q8_1 pack.
// Grid: [1, 1, 1], Block: 256 or 1024. Requires width % 32 == 0.
KERNEL void add_residual_norm_pack(float *hidden, const float *branch,
                                   const float *weight, float *normed,
                                   u8 *digits, float *scales, float *sums,
                                   u32 width, float eps) {
    SHARED float reduction[32];
    const u32 tid = thread_x();
    const u32 stride = block_size();
    float sq = 0.0f;
    for (u32 i = tid; i < width; i += stride) {
        const float v = hidden[i] + branch[i];
        hidden[i] = v;
        sq += v * v;
    }
    const float inv = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(width) + eps);
    for (u32 i = tid; i < width; i += stride) {
        const float y = hidden[i] * inv * weight[i];
        normed[i] = y;
        pack_q8_1_warp_val(y, i, digits, scales, sums);
    }
}

// Parallel RMSNorm with optional single-row Q8_1 pack (when digits != nullptr).
// Grid: [count, 1, 1], Block: 256.
KERNEL void norm_balanced(const float *input, const float *weights, float *out,
                          u8 *digits, float *scales, float *sums,
                          u32 width, u32 first, float epsilon) {
    SHARED float reduction[32];
    const float *source = input + static_cast<u64>(block_x() + first) * width;
    float *dst = out + static_cast<u64>(block_x()) * width;
    const float scale = parallel_rms(source, width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float y = source[i] * scale * weights[i];
        dst[i] = y;
        if (digits != nullptr) pack_q8_1_warp_val(y, i, digits, scales, sums);
    }
}

// Parallel fused post-norm residual + pre-norm with optional single-row Q8_1 pack.
// Grid: [count, 1, 1], Block: 256.
KERNEL void residual_norm_balanced(float *input, float *branch, const float *post,
                                   const float *pre, float *normalized,
                                   u8 *digits, float *scales, float *sums,
                                   u32 width, float epsilon) {
    SHARED float reduction[32];
    float *src = branch + static_cast<u64>(block_x()) * width;
    float *dst = input + static_cast<u64>(block_x()) * width;
    float *next = normalized + static_cast<u64>(block_x()) * width;
    const float pre_scale = residual_pre_scale(src, dst, post, width, epsilon, reduction);
    for (u32 i = thread_x(); i < width; i += block_size()) {
        const float y = dst[i] * pre_scale * pre[i];
        next[i] = y;
        if (digits != nullptr) pack_q8_1_warp_val(y, i, digits, scales, sums);
    }
}
