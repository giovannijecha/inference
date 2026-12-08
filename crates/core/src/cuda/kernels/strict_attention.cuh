// Test-only serial-order global or sliding attention over a bounded query tile.
#pragma once
#include "attention_batch.cuh"

template<bool Fast>
DEVICE void strict_attention_scores_impl(const float *q, const float *k,
                                         const float *keys,
                                         float *scratch, const u32 *cursor,
                                         u32 query, u32 kv, u32 width, u32 window,
                                         u32 capacity, u32 ring_mask, u32 token_base, u32 subcount) {
    const u32 local = block_x();
    if (local >= subcount * query) return;
    const u32 token = token_base + local / query;
    const u32 head = local % query;
    const u32 kv_head = head / (query / kv);
    const u32 begin = cursor[0];
    const u32 position = begin + token;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 lane = thread_x();
    const float *row = q + token * query * width + head * width;
    const u32 stride = kv * width;
    float *scores = scratch + local * (capacity + 2);
    const float scale = 1.0f / root(static_cast<float>(width));
    const float q0 = row[lane * 4];
    const float q1 = row[lane * 4 + 1];
    const float q2 = row[lane * 4 + 2];
    const float q3 = row[lane * 4 + 3];
    float maximum = negative_infinity();
    for (u32 time = first; time <= position; ++time) {
        const float *key = attention_row(k, keys, time, begin, stride,
                                         kv_head, width, window, capacity, ring_mask);
        const float p0 = q0 * key[lane * 4];
        const float p1 = q1 * key[lane * 4 + 1];
        const float p2 = q2 * key[lane * 4 + 2];
        const float p3 = q3 * key[lane * 4 + 3];
        float dot;
        if (Fast) {
            dot = warp_sum(((p0 + p1) + p2) + p3);
        } else {
            dot = 0.0f;
            for (u32 source = 0; source < 32; ++source) {
                const float a = attention_shuffle(p0, source);
                const float b = attention_shuffle(p1, source);
                const float c = attention_shuffle(p2, source);
                const float d = attention_shuffle(p3, source);
                if (lane == 0) {
                    dot += a;
                    dot += b;
                    dot += c;
                    dot += d;
                }
            }
        }
        if (lane == 0) {
            const float score = dot * scale;
            scores[time - first] = score;
            maximum = maximum > score ? maximum : score;
        }
    }
    if (lane == 0) scores[capacity] = maximum;
}

KERNEL void strict_attention_scores(const float *q, const float *k,
                                    const float *keys,
                                    float *scratch, const u32 *cursor,
                                    u32 query, u32 kv, u32 width, u32 window,
                                    u32 capacity, u32 ring_mask, u32 token_base, u32 subcount) {
    strict_attention_scores_impl<false>(q, k, keys, scratch, cursor, query, kv,
                                        width, window, capacity, ring_mask, token_base, subcount);
}

KERNEL void strict_attention_scores_fast(const float *q, const float *k,
                                         const float *keys,
                                         float *scratch, const u32 *cursor,
                                         u32 query, u32 kv, u32 width, u32 window,
                                         u32 capacity, u32 ring_mask, u32 token_base, u32 subcount) {
    strict_attention_scores_impl<true>(q, k, keys, scratch, cursor, query, kv,
                                       width, window, capacity, ring_mask, token_base, subcount);
}

KERNEL void strict_attention_softmax(float *scratch, const u32 *cursor,
                                     u32 query, u32 window, u32 capacity, u32 token_base,
                                     u32 subcount) {
    const u32 local = block_x();
    if (local >= subcount * query || thread_x() != 0) return;
    const u32 position = cursor[0] + token_base + local / query;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 length = position + 1 - first;
    float *scores = scratch + local * (capacity + 2);
    const float maximum = scores[capacity];
    float total = 0.0f;
    for (u32 time = 0; time < length; ++time) {
        const float value = exponential(scores[time] - maximum);
        scores[time] = value;
        total += value;
    }
    scores[capacity + 1] = total;
    for (u32 time = 0; time < length; ++time)
        scores[time] /= total;
}

// Exponentials and divisions are independent; only the F32 denominator
// retains the CPU-order dependent chain in lane zero.
template<bool Certified>
DEVICE void strict_parallel_softmax(float *scratch, const u32 *cursor,
                                    u32 query, u32 window, u32 capacity,
                                    u32 token_base, u32 subcount) {
    const u32 local = block_x();
    if (local >= subcount * query) return;
    const u32 position = cursor[0] + token_base + local / query;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 length = position + 1 - first;
    float *scores = scratch + local * (capacity + 2);
    const float maximum = scores[capacity];
    for (u32 time = thread_x(); time < length; time += block_size())
        scores[time] = exponential(scores[time] - maximum);
    barrier();
    if (Certified && thread_x() < 32) {
        const float total = ordered_positive_sum(scores,length);
        if (thread_x() == 0) scores[capacity + 1] = total;
    } else if (!Certified && thread_x() == 0) {
        float total = 0.0f;
        for (u32 time = 0; time < length; ++time) total += scores[time];
        scores[capacity + 1] = total;
    }
    barrier();
    const float total = scores[capacity + 1];
    for (u32 time = thread_x(); time < length; time += block_size())
        scores[time] /= total;
}

KERNEL void strict_attention_softmax_parallel_exp(float *scratch, const u32 *cursor,
                                                  u32 query, u32 window, u32 capacity,
                                                  u32 token_base, u32 subcount) {
    strict_parallel_softmax<false>(scratch,cursor,query,window,capacity,token_base,subcount);
}

KERNEL void strict_attention_softmax_certified(float *scratch, const u32 *cursor,
                                               u32 query, u32 window, u32 capacity,
                                               u32 token_base, u32 subcount) {
    strict_parallel_softmax<true>(scratch,cursor,query,window,capacity,token_base,subcount);
}

KERNEL void strict_attention_values(const float *scratch, const float *v,
                                    const float *values,
                                    const float *gates, float *out,
                                    const u32 *cursor, u32 query, u32 kv,
                                    u32 width, u32 window, u32 capacity, u32 ring_mask, u32 token_base,
                                    u32 subcount) {
    const u32 local = block_x();
    if (local >= subcount * query) return;
    const u32 token = token_base + local / query;
    const u32 head = local % query;
    const u32 kv_head = head / (query / kv);
    const u32 begin = cursor[0];
    const u32 position = begin + token;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 d = thread_x();
    const float *scores = scratch + local * (capacity + 2);
    const u32 stride = kv * width;
    float sum = 0.0f;
    for (u32 time = first; time <= position; ++time)
        sum += scores[time - first] * attention_row(v, values, time, begin, stride,
                                                    kv_head, width, window, capacity, ring_mask)[d];
    const float gate = gates == nullptr ? 1.0f : sigmoid(gates[token * query + head]);
    out[token * query * width + head * width + d] = sum * gate;
}
