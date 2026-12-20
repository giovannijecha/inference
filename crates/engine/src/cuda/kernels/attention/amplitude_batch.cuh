// Batched 1-token amplitude-scaled GQA decode kernels for continuous batching
// batching (`C = 2..=16`) in one launch per layer instead of C serial launches.
#pragma once
#include "attention/sequence.cuh"

// Batched Q/K RMSNorm + amplitude-scaled RoPE + KV cache commit across `count`
// independent lanes, each with its own device KV buffers via pointer tables.
// Grid: [query + kv, count, 1], Block: 128.
KERNEL void amplitude_prepare_batch(float *q, float *k, const float *v,
                                    const float *q_norm, const float *k_norm,
                                    const float *rotary,
                                    const unsigned long long *k_ptrs,
                                    const unsigned long long *v_ptrs,
                                    const u32 *positions,
                                    u32 query, u32 kv, u32 width, float epsilon,
                                    float amplitude, u32 capacity) {
    SHARED float reduction[512];
    const u32 head = block_x();
    const u32 lane = block_y();
    const u32 position = positions[lane];
    const bool key = head >= query;
    const u32 index = key ? head - query : head;
    float *row = (key ? k : q) + (lane * (key ? kv : query) + index) * width;
    rotary += lane * width;
    const float *weights = key ? k_norm : q_norm;
    const float scale = ordered_rms(row, width, epsilon, reduction);
    float *keys = key ? reinterpret_cast<float *>(k_ptrs[lane]) : nullptr;
    float *values = key ? reinterpret_cast<float *>(v_ptrs[lane]) : nullptr;
    const u32 offset = key ? ((position % capacity) * kv + index) * width : 0u;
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
        if (key) {
            keys[offset + j] = a;
            keys[offset + other] = b;
            values[offset + j] = v[(lane * kv + index) * width + j];
            values[offset + other] = v[(lane * kv + index) * width + other];
        }
    }
}

// Batched width-128 partial attention across `count` independent lanes.
// Grid: [query * chunks, count, 1], Block: 256.
KERNEL void amplitude_partial128_batch(const float *q,
                                       const unsigned long long *k_ptrs,
                                       const unsigned long long *v_ptrs,
                                       float *partials,
                                       const u32 *positions,
                                       u32 query, u32 kv, u32 width, u32 window,
                                       u32 capacity, u32 ring_mask, u32 chunks) {
    const u32 lane = block_y();
    const float *q_lane = q + static_cast<u64>(lane) * query * width;
    const float *keys = reinterpret_cast<const float *>(k_ptrs[lane]);
    const float *values = reinterpret_cast<const float *>(v_ptrs[lane]);
    float *p_lane = partials + static_cast<u64>(lane) * query * chunks * (width + 2);
    attention_partial_impl<true>(q_lane, keys, values, p_lane,
                                 block_x() / chunks, block_x() % chunks, positions[lane],
                                 query, kv, width, window, capacity, ring_mask, chunks);
}

// Batched attention chunk merge across `count` independent lanes (chunks <= 128).
// Grid: [query, count, 1], Block: 128.
KERNEL void amplitude_merge_batch(const float *partials, float *out,
                                  u32 query, u32 width, u32 chunks) {
    SHARED float weights[128];
    SHARED float reduction[32];
    const u32 head = block_x();
    const u32 lane = block_y();
    const u32 c = thread_x();
    const float *base = partials
        + (static_cast<u64>(lane) * query + head) * chunks * (width + 2);
    const float *p = base + (c < chunks ? c : 0) * (width + 2);
    const float maximum = reduce_max(c < chunks ? p[0] : negative_infinity(), reduction);
    const float total = c < chunks ? p[1] : 0.0f;
    const float factor = total == 0.0f ? 0.0f : exponential(p[0] - maximum);
    if (c < chunks) weights[c] = factor;
    const float denominator = reduce_sum(factor * total, reduction);
    float *out_lane = out + static_cast<u64>(lane) * query * width;
    merge_attention_values(base, weights, nullptr, out_lane, denominator, head, width, chunks);
}

// Split-K width-128 partial attention for small multi-token tiles (`count = 2..=4`),
// e.g. speculative verification. Handles both already-committed global KV and
// uncommitted sliding-window tiles (`window != 0`, where positions >= cursor[0]
// are read directly from `k`/`v`). Grid: [query * chunks, count, 1], Block: 256.
KERNEL void attention_partial128_multi(const float *q, const float *k, const float *v,
                                       const float *keys, const float *values,
                                       float *partials, const u32 *cursor,
                                       u32 query, u32 kv, u32 width, u32 window,
                                       u32 capacity, u32 ring_mask, u32 chunks) {
    SHARED float scores[64];
    SHARED float reduction[32];
    SHARED float value_partial[256];
    const u32 head = block_x() / chunks;
    const u32 chunk = block_x() % chunks;
    const u32 token = block_y();
    const u32 base_pos = cursor[0];
    const u32 position = base_pos + token;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 start = first + chunk * 64;
    float *partial = partials
        + (static_cast<u64>(token * query + head) * chunks + chunk) * (width + 2);
    if (start > position) {
        if (thread_x() == 0) {
            partial[0] = negative_infinity();
            partial[1] = 0.0f;
        }
        for (u32 d = thread_x(); d < width; d += block_size())
            partial[2 + d] = 0.0f;
        return;
    }
    const u32 length = position + 1 - start < 64 ? position + 1 - start : 64;
    const u32 kv_head = head / (query / kv);
    const u32 stride = kv * width;
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const float *row = q + (token * query + head) * width;
    const float scale = 1.0f / root(static_cast<float>(width));
    float qv[4];
    #pragma unroll
    for (u32 part = 0; part < 4; ++part)
        qv[part] = row[lane + part * 32];
    for (u32 t = warp; t < length; t += block_size() / 32) {
        const u32 time = start + t;
        const float *key = (window != 0 && time >= base_pos)
            ? k + ((time - base_pos) * kv + kv_head) * width
            : keys + (window == 0 ? time : attention_slot(time, capacity, ring_mask)) * stride
                + kv_head * width;
        float dot = 0.0f;
        #pragma unroll
        for (u32 part = 0; part < 4; ++part)
            dot += qv[part] * key[lane + part * 32];
        dot = warp_sum(dot);
        if (lane == 0) scores[t] = dot * scale;
    }
    barrier();
    float maximum = thread_x() < length ? scores[thread_x()] : negative_infinity();
    maximum = reduce_max(maximum, reduction);
    float probability = 0.0f;
    if (thread_x() < length) {
        probability = exponential(scores[thread_x()] - maximum);
        scores[thread_x()] = probability;
    }
    const float total = reduce_sum(probability, reduction);
    if (thread_x() == 0) {
        partial[0] = maximum;
        partial[1] = total;
    }
    const u32 d = thread_x() % 128;
    const u32 split = thread_x() / 128;
    float sum = 0.0f;
    for (u32 t = split; t < length; t += 2) {
        const u32 time = start + t;
        const float val = (window != 0 && time >= base_pos)
            ? v[((time - base_pos) * kv + kv_head) * width + d]
            : values[(window == 0 ? time : attention_slot(time, capacity, ring_mask)) * stride
                + kv_head * width + d];
        sum += scores[t] * val;
    }
    value_partial[thread_x()] = sum;
    barrier();
    if (thread_x() < 128)
        partial[2 + d] = value_partial[d] + value_partial[128 + d];
}

// Split-K merge for multi-token tiles (`count = 2..=4`). Grid: [query, count, 1], Block: 128.
KERNEL void attention_merge_multi(const float *partials, const float *gates, float *out,
                                  u32 query, u32 width, u32 chunks) {
    const u32 token = block_y();
    const float *p_tok = partials + static_cast<u64>(token) * query * chunks * (width + 2);
    const float *g_tok = gates == nullptr ? nullptr : gates + token * query;
    float *o_tok = out + static_cast<u64>(token) * query * width;
    attention_merge_long_impl(p_tok, g_tok, o_tok, block_x(), width, chunks);
}
