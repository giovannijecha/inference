// Causal F32 history and grouped-query attention. Tiles never read future state.
#pragma once
#include "common.cuh"

KERNEL void short_conv(float *history, const float *filter, float *packed,
                       float *out, u32 width, u32 taps, const u32 *cursor, u32 count) {
    const u32 channel = block_x() * block_size() + thread_x();
    if (channel >= width) return;
    for (u32 i = 0; i < count; ++i) {
        const u32 position = cursor[0] + i;
        const u32 base = i * 3 * width + channel;
        const float input = packed[base] * packed[base + 2 * width];
        packed[base] = input;
        history[(position % taps) * width + channel] = input;
        float sum = 0.0f;
        for (u32 tap = 0; tap < taps; ++tap) {
            const u32 time = (position + 1 + tap) % taps;
            sum += filter[channel * taps + tap] * history[time * width + channel];
        }
        out[i * width + channel] = sum * packed[base + width];
    }
}

KERNEL void prepare_attention(float *q, float *k, const float *v,
                               const float *q_norm, const float *k_norm,
                               const float *rotary, float *keys, float *values,
                               const u32 *cursor, u32 query, u32 kv, u32 width, float epsilon) {
    SHARED float reduction[512];
    const u32 i = block_x();
    const u32 token = i / (query + kv);
    const u32 head = i % (query + kv);
    const bool key = head >= query;
    const u32 offset = key
        ? (token * kv + head - query) * width
        : (token * query + head) * width;
    float *row = (key ? k : q) + offset;
    const float *weights = key ? k_norm : q_norm;
    const float scale = ordered_rms(row, width, epsilon, reduction);
    for (u32 j = thread_x(); j < width / 2; j += block_size()) {
        const u32 other = j + width / 2;
        const float a = row[j] * scale * weights[j];
        const float b = row[other] * scale * weights[other];
        const float s = rotary[token * width + 2 * j];
        const float c = rotary[token * width + 2 * j + 1];
        const float left = a * c - b * s;
        const float right = b * c + a * s;
        row[j] = left;
        row[other] = right;
        if (key) {
            const u32 cache = cursor[0] * kv * width + offset;
            keys[cache + j] = left;
            keys[cache + other] = right;
            values[cache + j] = v[offset + j];
            values[cache + other] = v[offset + other];
        }
    }
}

KERNEL void attention(const float *q, const float *keys, const float *values,
                      const float *gates, float *out, const u32 *cursor,
                      u32 query, u32 kv, u32 width, u32 window) {
    SHARED float scores[1024];
    SHARED float reduction[32];
    const u32 i = block_x();
    const u32 token = i / query;
    const u32 head = i % query;
    const u32 kv_head = head / (query / kv);
    const u32 position = cursor[0] + token;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 length = position + 1 - first;
    const u32 stride = kv * width;
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const float *row = q + i * width;
    const float scale = 1.0f / root(static_cast<float>(width));
    for (u32 t = warp; t < length; t += block_size() / 32) {
        const float *key = keys + (first + t) * stride + kv_head * width;
        float dot = 0.0f;
        for (u32 d = lane; d < width; d += 32)
            dot += row[d] * key[d];
        dot = warp_sum(dot);
        if (lane == 0) scores[t] = dot * scale;
    }
    barrier();
    float maximum = negative_infinity();
    for (u32 t = thread_x(); t < length; t += block_size())
        maximum = maximum > scores[t] ? maximum : scores[t];
    maximum = reduce_max(maximum, reduction);
    float total = 0.0f;
    for (u32 t = thread_x(); t < length; t += block_size()) {
        const float probability = exponential(scores[t] - maximum);
        scores[t] = probability;
        total += probability;
    }
    total = reduce_sum(total, reduction);
    for (u32 t = thread_x(); t < length; t += block_size())
        scores[t] /= total;
    barrier();
    const float gate = sigmoid(gates[i]);
    for (u32 d = thread_x(); d < width; d += block_size()) {
        float sum = 0.0f;
        for (u32 t = 0; t < length; ++t)
            sum += scores[t] * values[(first + t) * stride + kv_head * width + d];
        out[i * width + d] = sum * gate;
    }
}
