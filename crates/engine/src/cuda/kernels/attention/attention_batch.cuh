// F32 causal attention with shared K/V panels for adjacent query positions.
#pragma once
#include "attention/sequence.cuh"

using AttentionVector = float __attribute__((ext_vector_type(4)));

DEVICE float attention_shuffle(float value, u32 source) {
    float result;
    asm("shfl.sync.idx.b32 %0, %1, %2, 31, -1;"
        : "=f"(result) : "f"(value), "r"(source));
    return result;
}

DEVICE float attention_nan() {
    float value;
    asm("mov.b32 %0, 0x7fc00000;" : "=f"(value));
    return value;
}

// A CTA shares K/V panels across adjacent queries of the same KV head.
// Use eight tokens of one head, or four tokens of four grouped heads.
// Each warp owns one query. Four 8-lane groups score four positions in
// parallel; the padded key stride avoids bank conflicts between groups.
// No global score matrix or downcast is needed. Only live positions from
// the historical ring and current prepared batch are staged.
KERNEL void attention_batch_width128(
    const float *q, const float *k, const float *v,
    const float *keys, const float *values,
    const float *gates, float *out, const u32 *cursor,
    u32 query, u32 kv, u32 width, u32 window,
    u32 capacity, u32 ring_mask, u32 count, u32 head_shift) {
    alignas(16) SHARED float key_tile[16][136];
    alignas(16) SHARED float value_tile[16][128];
    const u32 tid = thread_x();
    const u32 warp = tid / 32;
    const u32 lane = tid % 32;
    const u32 head_group = 1 << head_shift;
    const u32 token_group = (block_size() / 32) >> head_shift;
    const u32 head = block_x() * head_group + (warp & (head_group - 1));
    const u32 group = block_y() * token_group;
    const u32 token = group + (warp >> head_shift);
    const bool active = token < count;
    const u32 begin = cursor[0];
    const u32 position = begin + token;
    const u32 first = window != 0 && position + 1 > window
        ? position + 1 - window : 0;
    const u32 last_token = group + token_group <= count ? group + token_group - 1 : count - 1;
    const u32 last = begin + last_token;
    const u32 earliest = begin + group;
    const u32 union_first = window != 0 && earliest + 1 > window
        ? earliest + 1 - window : 0;
    const u32 kv_head = head / (query / kv);
    const u32 stride = kv * width;
    const float score_scale = 1.0f / root(static_cast<float>(width));

    float query_values[16];
    #pragma unroll
    for (u32 part = 0; part < 16; ++part) {
        const u32 d = lane % 8 + part * 8;
        query_values[part] = active ? q[(token * query + head) * width + d] : 0.0f;
    }
    float maximum = negative_infinity();
    float denominator = 0.0f;
    float output[4] = {};
    u32 bad = 0;
    for (u32 start = union_first; start <= last; start += 16) {
        for (u32 item = tid; item < 16 * 32; item += block_size()) {
            const u32 t = item / 32;
            const u32 d = (item % 32) * 4;
            const u32 time = start + t;
            AttentionVector key = {}, value = {};
            if (time <= last) {
                key = *reinterpret_cast<const AttentionVector *>(
                    attention_row(k, keys, time, begin, stride, kv_head,
                        width, window, capacity, ring_mask) + d);
                value = *reinterpret_cast<const AttentionVector *>(
                    attention_row(v, values, time, begin, stride, kv_head,
                        width, window, capacity, ring_mask) + d);
            }
            *reinterpret_cast<AttentionVector *>(key_tile[t] + d) = key;
            *reinterpret_cast<AttentionVector *>(value_tile[t] + d) = value;
        }
        barrier();

        float lane_score = negative_infinity();
        #pragma unroll
        for (u32 base = 0; base < 16; base += 4) {
            const u32 t = base + lane / 8;
            float dot = 0.0f;
            #pragma unroll
            for (u32 part = 0; part < 16; ++part)
                dot = f32_madd(query_values[part], key_tile[t][lane % 8 + part * 8], dot);
            dot += shuffle_xor(dot, 4);
            dot += shuffle_xor(dot, 2);
            dot += shuffle_xor(dot, 1);
            const u32 time = start + t;
            const float score = active && time >= first && time <= position
                ? dot * score_scale : negative_infinity();
            const float moved = attention_shuffle(score, (lane % 4) * 8);
            if (lane / 4 == base / 4) lane_score = moved;
        }

        // A negative infinite score can have zero probability. Other
        // non-finite valid scores cannot define a finite softmax result.
        const bool invalid = ((float_bits(lane_score) >> 23) & 255) == 255
            && lane_score != negative_infinity();
        bad |= warp_or_u32(static_cast<u32>(invalid));
        if (invalid) lane_score = negative_infinity();
        const float tile_maximum = warp_max(lane_score);
        const float next_maximum = maximum > tile_maximum ? maximum : tile_maximum;
        const bool have_maximum = next_maximum != negative_infinity();
        const float old_weight = maximum != negative_infinity()
            ? exponential(maximum - next_maximum) : (have_maximum ? 0.0f : 1.0f);
        const bool live = active && lane < 16 && start + lane >= first
            && start + lane <= position;
        const float p = live && have_maximum ? exponential(lane_score - next_maximum) : 0.0f;
        denominator = denominator * old_weight + warp_sum(p);
        maximum = next_maximum;
        #pragma unroll
        for (u32 part = 0; part < 4; ++part) output[part] *= old_weight;
        #pragma unroll
        for (u32 t = 0; t < 16; ++t) {
            // Do not multiply a masked value by zero: a future NaN must
            // not contaminate an earlier query.
            const u32 time = start + t;
            if (active && time >= first && time <= position) {
                const float probability = attention_shuffle(p, t);
                const AttentionVector panel = *reinterpret_cast<const AttentionVector *>(
                    value_tile[t] + lane * 4);
                #pragma unroll
                for (u32 part = 0; part < 4; ++part)
                    output[part] = f32_madd(probability, panel[part], output[part]);
            }
        }
        barrier();
    }
    if (active) {
        const float gate = gates == nullptr ? 1.0f : sigmoid(gates[token * query + head]);
        AttentionVector result;
        #pragma unroll
        for (u32 part = 0; part < 4; ++part) {
            result[part] = bad != 0
                ? attention_nan() : (output[part] / denominator) * gate;
        }
        *reinterpret_cast<AttentionVector *>(
            out + (token * query + head) * width + lane * 4) = result;
    }
}
