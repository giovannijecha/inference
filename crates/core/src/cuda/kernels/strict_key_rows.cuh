// Parallelize over key positions, not the dot's K dimension. Every lane
// sums all 128 rounded products in the original CPU order.
#pragma once
#include "strict_shared.cuh"

KERNEL void strict_attention_scores_key_rows(const float *q, const float *k,
    const float *keys, float *scratch, const u32 *cursor, u32 query, u32 kv,
    u32 width, u32 window, u32 capacity, u32 ring_mask, u32 token_base, u32 subcount) {
    constexpr u32 Tokens = 4, Panel = 32;
    // The extra column avoids bank conflicts when transposing row-major
    // global K into a panel with one independent key position per lane.
    SHARED float key_tile[128][Panel+1];
    SHARED float query_tile[Tokens*4][128];
    u32 head, kv_head, token_local;
    strict_shared_coordinates<Tokens>(query,kv,head,kv_head,token_local);
    const u32 tid = thread_x(), warp = tid / 32, lane = tid % 32;
    const bool active = token_local < subcount;
    const u32 begin = cursor[0];
    const u32 token = token_base + (active ? token_local : subcount-1);
    const u32 position = begin + token;
    const u32 first = window && position+1 > window ? position+1-window : 0;
    const u32 earliest = begin + token_base + block_y()*Tokens;
    const u32 union_first = window && earliest+1 > window ? earliest+1-window : 0;
    const u32 last_local = block_y()*Tokens + Tokens-1;
    const u32 union_last = begin + token_base + (last_local < subcount ? last_local : subcount-1);
    const u32 stride = kv * width;
    const float *row = q + (token*query+head)*width;
    for (u32 d = lane; d < 128; d += 32)
        query_tile[warp][d] = active ? row[d] : 0.0f;
    barrier();

    float *scores = scratch + (token_local*query+head)*(capacity+2);
    const float scale = 1.0f / root(static_cast<float>(width));
    float maximum = negative_infinity();
    for (u32 start = union_first; start <= union_last; start += Panel) {
        for (u32 item = tid; item < Panel*128; item += block_size()) {
            const u32 t = item / 128, d = item % 128, time = start+t;
            key_tile[d][t] = time <= union_last
                ? attention_row(k,keys,time,begin,stride,kv_head,width,window,capacity,ring_mask)[d]
                : 0.0f;
        }
        barrier();
        const u32 time = start+lane;
        if (active && time >= first && time <= position) {
            float dot = 0.0f;
            #pragma unroll 16
            for (u32 d = 0; d < 128; ++d)
                dot += query_tile[warp][d] * key_tile[d][lane];
            const float score = dot * scale;
            scores[time-first] = score;
            maximum = maximum > score ? maximum : score;
        }
        barrier();
    }
    maximum = warp_max(maximum);
    if (active && !lane) scores[capacity] = maximum;
}
