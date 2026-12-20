// Share each panel across all eight query heads of one KV head and two rows
// per warp. Keep the original four-token panel boundaries and F32 operations.
#pragma once
#include "attention/attention_batch.cuh"

KERNEL void attention_pair_width128(
    const float *q, const float *k, const float *v,
    const float *keys, const float *values, const float *gates, float *out,
    const u32 *cursor, u32 query, u32 kv, u32 width, u32 window,
    u32 capacity, u32 ring_mask, u32 count, u32 head_shift) {
    alignas(16) SHARED float key_tile[16][136];
    alignas(16) SHARED float value_tile[16][128];
    const u32 tid = thread_x(), lane = tid % 32, warp = tid / 32;
    const u32 head_group = 1 << head_shift;
    const u32 base_tokens = (block_size() / 32) >> head_shift;
    const u32 token_group = base_tokens * 2;
    const u32 group = block_y() * token_group;
    const u32 head = block_x() * head_group + (warp & (head_group - 1));
    const u32 token[2] = {group + (warp >> head_shift), group + base_tokens + (warp >> head_shift)};
    const u32 begin = cursor[0];
    const u32 position[2] = {begin + token[0], begin + token[1]};
    const bool active[2] = {token[0] < count, token[1] < count};
    u32 first[2];
    #pragma unroll
    for (u32 j = 0; j < 2; ++j)
        first[j] = window && position[j] + 1 > window ? position[j] + 1 - window : 0;
    const u32 earliest = begin + group;
    const u32 union_first = window && earliest + 1 > window ? earliest + 1 - window : 0;
    const u32 last_token = group + token_group <= count ? group + token_group - 1 : count - 1;
    const u32 last = begin + last_token;
    const u32 kv_head = head / (query / kv), stride = kv * width;
    const float score_scale = 1.0f / root(static_cast<float>(width));
    float qv[2][16];
    #pragma unroll
    for (u32 j = 0; j < 2; ++j) {
        #pragma unroll
        for (u32 part = 0; part < 16; ++part)
            qv[j][part] = active[j] ? q[(token[j] * query + head) * width + lane % 8 + part * 8] : 0.0f;
    }
    float maximum[2] = {negative_infinity(),negative_infinity()};
    float denominator[2] = {};
    float result[2][4] = {};
    u32 bad[2] = {};
    for (u32 start = union_first; start <= last; start += 16) {
        for (u32 item = tid; item < 16 * 32; item += block_size()) {
            const u32 t = item / 32, d = (item % 32) * 4, time = start + t;
            AttentionVector key = {}, value = {};
            if (time <= last) {
                key = *reinterpret_cast<const AttentionVector *>(attention_row(k,keys,time,begin,stride,kv_head,width,window,capacity,ring_mask) + d);
                value = *reinterpret_cast<const AttentionVector *>(attention_row(v,values,time,begin,stride,kv_head,width,window,capacity,ring_mask) + d);
            }
            *reinterpret_cast<AttentionVector *>(key_tile[t] + d) = key;
            *reinterpret_cast<AttentionVector *>(value_tile[t] + d) = value;
        }
        barrier();

        float lane_score[2] = {negative_infinity(),negative_infinity()};
        #pragma unroll
        for (u32 base = 0; base < 16; base += 4) {
            const u32 t = base + lane / 8;
            float dot[2] = {};
            #pragma unroll
            for (u32 part = 0; part < 16; ++part) {
                const float key = key_tile[t][lane % 8 + part * 8];
                dot[0] = f32_madd(qv[0][part],key,dot[0]);
                dot[1] = f32_madd(qv[1][part],key,dot[1]);
            }
            #pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                dot[j] += shuffle_xor(dot[j],4);
                dot[j] += shuffle_xor(dot[j],2);
                dot[j] += shuffle_xor(dot[j],1);
                const u32 time = start + t;
                const float score = active[j] && time >= first[j] && time <= position[j]
                    ? dot[j] * score_scale : negative_infinity();
                const float moved = attention_shuffle(score,(lane % 4) * 8);
                if (lane / 4 == base / 4) lane_score[j] = moved;
            }
        }

        float p[2];
        #pragma unroll
        for (u32 j = 0; j < 2; ++j) {
            const bool invalid = ((float_bits(lane_score[j]) >> 23) & 255) == 255 && lane_score[j] != negative_infinity();
            bad[j] |= warp_or_u32(static_cast<u32>(invalid));
            if (invalid) lane_score[j] = negative_infinity();
            const float tile_maximum = warp_max(lane_score[j]);
            const float next_maximum = maximum[j] > tile_maximum ? maximum[j] : tile_maximum;
            const bool have_maximum = next_maximum != negative_infinity();
            const float old_weight = maximum[j] != negative_infinity()
                ? exponential(maximum[j] - next_maximum) : (have_maximum ? 0.0f : 1.0f);
            const bool live = active[j] && lane < 16 && start + lane >= first[j] && start + lane <= position[j];
            p[j] = live && have_maximum ? exponential(lane_score[j] - next_maximum) : 0.0f;
            denominator[j] = denominator[j] * old_weight + warp_sum(p[j]);
            maximum[j] = next_maximum;
            #pragma unroll
            for (u32 part = 0; part < 4; ++part) result[j][part] *= old_weight;
        }
        #pragma unroll
        for (u32 t = 0; t < 16; ++t) {
            const u32 time = start + t;
            const bool live[2] = {active[0] && time >= first[0] && time <= position[0],
                                  active[1] && time >= first[1] && time <= position[1]};
            if (live[0] || live[1]) {
                const AttentionVector panel = *reinterpret_cast<const AttentionVector *>(value_tile[t] + lane * 4);
                #pragma unroll
                for (u32 j = 0; j < 2; ++j) {
                    if (live[j]) {
                        const float probability = attention_shuffle(p[j],t);
                        #pragma unroll
                        for (u32 part = 0; part < 4; ++part)
                            result[j][part] = f32_madd(probability,panel[part],result[j][part]);
                    }
                }
            }
        }
        barrier();
    }
    #pragma unroll
    for (u32 j = 0; j < 2; ++j) {
        if (active[j]) {
            const float gate = gates == nullptr ? 1.0f : sigmoid(gates[token[j] * query + head]);
            AttentionVector vector;
            #pragma unroll
            for (u32 part = 0; part < 4; ++part)
                vector[part] = bad[j] ? attention_nan() : (result[j][part] / denominator[j]) * gate;
            *reinterpret_cast<AttentionVector *>(out + (token[j] * query + head) * width + lane * 4) = vector;
        }
    }
}
