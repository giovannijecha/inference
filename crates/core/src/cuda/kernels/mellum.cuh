// Mellum-specific preparation, deterministic top-eight routing and residuals.
#pragma once
#include "common.cuh"

KERNEL void mellum_prepare(float *q, float *k, const float *v,
                           const float *q_norm, const float *k_norm,
                           const float *rotary, float *keys, float *values,
                           u32 query, u32 kv, u32 width, float epsilon,
                           float amplitude, const u32 *cursor, u32 capacity, u32 commit) {
    SHARED float reduction[512];
    const u32 head = block_x();
    const u32 token = block_y();
    const u32 position = cursor[0] + token;
    const bool key = head >= query;
    const u32 index = key ? head - query : head;
    float *row = (key ? k : q) + (token * (key ? kv : query) + index) * width;
    rotary += token * width;
    const float *weights = key ? k_norm : q_norm;
    const float scale = ordered_rms(row, width, epsilon, reduction);
    for (u32 j = thread_x(); j < width / 2; j += block_size()) {
        const u32 other = j + width / 2;
        const float left = row[j] * scale * weights[j];
        const float right = row[other] * scale * weights[other];
        const float sine = rotary[2 * j] * amplitude;
        const float cosine = rotary[2 * j + 1] * amplitude;
        const float a = left * cosine - right * sine;
        const float b = right * cosine + left * sine;
        row[j] = a;
        row[other] = b;
        if (key && commit) {
            const u32 offset = ((position % capacity) * kv + index) * width;
            keys[offset + j] = a;
            keys[offset + other] = b;
            values[offset + j] = v[(token * kv + index) * width + j];
            values[offset + other] = v[(token * kv + index) * width + other];
        }
    }
}

// The public route contract returns eight host-visible pairs. Keep all
// selection and normalized mass arithmetic on-device; download only 16 F32s.
KERNEL void mellum_routes(float *scores) {
    if (thread_x() != 0) return;
    scores += 64 * block_x();
    float probability[64];
    float maximum = negative_infinity();
    for (u32 i = 0; i < 64; ++i) {
        const float value = scores[i];
        u32 bits;
        asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(value));
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            for (u32 slot = 0; slot < 8; ++slot) scores[slot] = -1.0f;
            return;
        }
        maximum = maximum > value ? maximum : value;
    }
    float total = 0.0f;
    for (u32 i = 0; i < 64; ++i) {
        probability[i] = exponential(scores[i] - maximum);
        total += probability[i];
    }
    u32 ranked_id[8];
    float ranked_probability[8];
    for (u32 i = 0; i < 8; ++i) {
        ranked_id[i] = 0xffffffffu;
        ranked_probability[i] = negative_infinity();
    }
    for (u32 id = 0; id < 64; ++id) {
        const float value = probability[id] / total;
        for (u32 slot = 0; slot < 8; ++slot) {
            if (value > ranked_probability[slot]) {
                for (u32 tail = 7; tail > slot; --tail) {
                    ranked_id[tail] = ranked_id[tail - 1];
                    ranked_probability[tail] = ranked_probability[tail - 1];
                }
                ranked_id[slot] = id;
                ranked_probability[slot] = value;
                break;
            }
        }
    }
    float mass = 0.0f;
    for (u32 i = 0; i < 8; ++i) mass += ranked_probability[i];
    for (u32 i = 0; i < 8; ++i) {
        scores[i] = static_cast<float>(ranked_id[i]);
        scores[i + 8] = ranked_probability[i] / mass;
    }
}

KERNEL void mellum_accumulate(float *dst, const float *src, float weight,
                              u32 length, u32 first) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= length) return;
    const float value = src[i] * weight;
    if (first != 0) dst[i] = value;
    else dst[i] += value;
}

KERNEL void mellum_concat(const float *embedding, const float *hidden,
                          float *out, u32 width) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= 2 * width) return;
    out[i] = i < width ? embedding[i] : hidden[i - width];
}
