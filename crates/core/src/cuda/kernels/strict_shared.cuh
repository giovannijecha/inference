// Test-only K/V reuse across four query heads and adjacent tokens.
#pragma once
#include "strict_attention.cuh"

template<u32 Tokens>
DEVICE void strict_shared_coordinates(u32 query, u32 kv,
                                      u32 &head, u32 &kv_head, u32 &token_local) {
    const u32 group = query / kv;
    const u32 subgroups = group / 4;
    kv_head = block_x() / subgroups;
    head = kv_head * group + (block_x() % subgroups) * 4 + (thread_x() / 32) % 4;
    token_local = block_y() * Tokens + thread_x() / 128;
}

template<u32 Tokens>
DEVICE void strict_attention_scores_shared_impl(const float *q, const float *k,
                                           const float *keys, float *scratch,
                                           const u32 *cursor, u32 query, u32 kv,
                                           u32 width, u32 window, u32 capacity,
                                           u32 ring_mask, u32 token_base, u32 subcount) {
    constexpr u32 Panel = Tokens == 4 ? 32 : 16;
    SHARED float key_tile[Panel][128];
    u32 head, kv_head, token_local;
    strict_shared_coordinates<Tokens>(query, kv, head, kv_head, token_local);
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const bool active = token_local < subcount;
    const u32 begin = cursor[0];
    const u32 token = token_base + (active ? token_local : subcount - 1);
    const u32 position = begin + token;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 first_token = token_base + block_y() * Tokens;
    const u32 earliest = begin + first_token;
    const u32 union_first = window != 0 && earliest + 1 > window
        ? earliest + 1 - window : 0;
    const u32 last_local = block_y() * Tokens + Tokens - 1;
    const u32 last_token = token_base + (last_local < subcount ? last_local : subcount - 1);
    const u32 union_last = begin + last_token;
    const u32 stride = kv * width;
    const float *row = q + token * query * width + head * width;
    const float q0 = active ? row[lane * 4] : 0.0f;
    const float q1 = active ? row[lane * 4 + 1] : 0.0f;
    const float q2 = active ? row[lane * 4 + 2] : 0.0f;
    const float q3 = active ? row[lane * 4 + 3] : 0.0f;
    const float scale = 1.0f / root(static_cast<float>(width));
    float *scores = scratch + (token_local * query + head) * (capacity + 2);
    float maximum = negative_infinity();
    for (u32 start = union_first; start <= union_last; start += Panel) {
        for (u32 item = tid; item < Panel * 128; item += block_size()) {
            const u32 t = item / 128;
            const u32 d = item % 128;
            const u32 time = start + t;
            key_tile[t][d] = time <= union_last
                ? attention_row(k, keys, time, begin, stride, kv_head,
                                width, window, capacity, ring_mask)[d]
                : 0.0f;
        }
        barrier();
        for (u32 t = 0; t < Panel; ++t) {
            const u32 time = start + t;
            const float p0 = q0 * key_tile[t][lane * 4];
            const float p1 = q1 * key_tile[t][lane * 4 + 1];
            const float p2 = q2 * key_tile[t][lane * 4 + 2];
            const float p3 = q3 * key_tile[t][lane * 4 + 3];
            const float dot = warp_sum(((p0 + p1) + p2) + p3);
            if (lane == 0 && active && time >= first && time <= position) {
                const float score = dot * scale;
                scores[time - first] = score;
                maximum = maximum > score ? maximum : score;
            }
        }
        barrier();
    }
    if (lane == 0 && active) scores[capacity] = maximum;
}

KERNEL void strict_attention_scores_shared(const float *q, const float *k,
                                           const float *keys, float *scratch,
                                           const u32 *cursor, u32 query, u32 kv,
                                           u32 width, u32 window, u32 capacity,
                                           u32 ring_mask, u32 token_base, u32 subcount) {
    strict_attention_scores_shared_impl<2>(q, k, keys, scratch, cursor, query, kv,
                                            width, window, capacity, ring_mask, token_base, subcount);
}

KERNEL void strict_attention_scores_shared4(const float *q, const float *k,
                                            const float *keys, float *scratch,
                                            const u32 *cursor, u32 query, u32 kv,
                                            u32 width, u32 window, u32 capacity,
                                            u32 ring_mask, u32 token_base, u32 subcount) {
    strict_attention_scores_shared_impl<4>(q, k, keys, scratch, cursor, query, kv,
                                            width, window, capacity, ring_mask, token_base, subcount);
}

template<u32 Tokens>
DEVICE void strict_attention_values_shared_impl(const float *scratch, const float *v,
                                           const float *values, const float *gates,
                                           float *out, const u32 *cursor,
                                           u32 query, u32 kv, u32 width, u32 window,
                                           u32 capacity, u32 ring_mask,
                                           u32 token_base, u32 subcount) {
    constexpr u32 Panel = Tokens == 4 ? 32 : 16;
    SHARED float value_tile[Panel][128];
    u32 head, kv_head, token_local;
    strict_shared_coordinates<Tokens>(query, kv, head, kv_head, token_local);
    const u32 tid = thread_x();
    const u32 lane = tid % 32;
    const bool active = token_local < subcount;
    const u32 begin = cursor[0];
    const u32 token = token_base + (active ? token_local : subcount - 1);
    const u32 position = begin + token;
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 first_token = token_base + block_y() * Tokens;
    const u32 earliest = begin + first_token;
    const u32 union_first = window != 0 && earliest + 1 > window
        ? earliest + 1 - window : 0;
    const u32 last_local = block_y() * Tokens + Tokens - 1;
    const u32 last_token = token_base + (last_local < subcount ? last_local : subcount - 1);
    const u32 union_last = begin + last_token;
    const u32 stride = kv * width;
    const float *scores = scratch + (token_local * query + head) * (capacity + 2);
    float result[4] = {};
    for (u32 start = union_first; start <= union_last; start += Panel) {
        for (u32 item = tid; item < Panel * 128; item += block_size()) {
            const u32 t = item / 128;
            const u32 d = item % 128;
            const u32 time = start + t;
            value_tile[t][d] = time <= union_last
                ? attention_row(v, values, time, begin, stride, kv_head,
                                width, window, capacity, ring_mask)[d]
                : 0.0f;
        }
        barrier();
        for (u32 t = 0; t < Panel; ++t) {
            const u32 time = start + t;
            if (active && time >= first && time <= position) {
                const float probability = scores[time - first];
                for (u32 part = 0; part < 4; ++part)
                    result[part] += probability * value_tile[t][lane * 4 + part];
            }
        }
        barrier();
    }
    if (active) {
        const float gate = gates == nullptr ? 1.0f : sigmoid(gates[token * query + head]);
        for (u32 part = 0; part < 4; ++part)
            out[token * query * width + head * width + lane * 4 + part] = result[part] * gate;
    }
}

KERNEL void strict_attention_values_shared(const float *scratch, const float *v,
                                           const float *values, const float *gates,
                                           float *out, const u32 *cursor,
                                           u32 query, u32 kv, u32 width, u32 window,
                                           u32 capacity, u32 ring_mask,
                                           u32 token_base, u32 subcount) {
    strict_attention_values_shared_impl<2>(scratch, v, values, gates, out, cursor,
                                            query, kv, width, window, capacity, ring_mask,
                                            token_base, subcount);
}

KERNEL void strict_attention_values_shared4(const float *scratch, const float *v,
                                            const float *values, const float *gates,
                                            float *out, const u32 *cursor,
                                            u32 query, u32 kv, u32 width, u32 window,
                                            u32 capacity, u32 ring_mask,
                                            u32 token_base, u32 subcount) {
    strict_attention_values_shared_impl<4>(scratch, v, values, gates, out, cursor,
                                            query, kv, width, window, capacity, ring_mask,
                                            token_base, subcount);
}
