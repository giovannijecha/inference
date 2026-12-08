// Independent decode lanes. Control is uploaded before every launch or graph replay.
#pragma once
#include "elementwise.cuh"
#include "sequence.cuh"
#include "greedy.cuh"

DEVICE u32 cohort_position(const u32 *control, u32 count, u32 lane) {
    return control[1 + count + lane];
}

DEVICE const u32 *cohort_state(const u32 *control, u32 count, u32 layer, u32 lane) {
    return control + 1 + 2 * count + 6 * (layer * count + lane);
}

DEVICE float *cohort_pointer(const u32 *words) {
    const unsigned long long address = static_cast<unsigned long long>(words[0])
        | (static_cast<unsigned long long>(words[1]) << 32);
    return reinterpret_cast<float *>(address);
}

DEVICE u32 cohort_mask(u32 capacity) {
    return (capacity & (capacity - 1)) == 0 ? capacity - 1 : 0xffffffffu;
}

KERNEL void cohort_rotations(const float *frequencies, float *out,
                             u32 pairs, const u32 *control, u32 count) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= count * pairs) return;
    const float angle = static_cast<float>(cohort_position(control, count, i / pairs))
        * frequencies[i % pairs];
    rotation_pair(angle, out + 2 * i);
}

KERNEL void cohort_rotations_table(const float *table, float *out,
                                   u32 pairs, const u32 *control, u32 count) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= count * pairs) return;
    const u32 position = cohort_position(control, count, i / pairs);
    out[2 * i] = table[2 * (position * pairs + i % pairs)];
    out[2 * i + 1] = table[2 * (position * pairs + i % pairs) + 1];
}

KERNEL void cohort_short_conv(const u32 *control, u32 count, u32 layer,
                              const float *filter, float *packed, float *out,
                              u32 width, u32 taps) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= count * width) return;
    const u32 lane = i / width;
    const u32 channel = i % width;
    float *history = cohort_pointer(cohort_state(control, count, layer, lane));
    const u32 position = cohort_position(control, count, lane);
    out[i] = short_conv_step(history, filter, packed + lane * 3 * width,
                             width, taps, position, channel);
}

KERNEL void cohort_prepare_attention(float *q, float *k, const float *v,
                                     const float *q_norm, const float *k_norm,
                                     const float *rotary, const u32 *control,
                                     u32 count, u32 layer, u32 query, u32 kv,
                                     u32 width, float epsilon, u32 window) {
    SHARED float reduction[512];
    const u32 index = block_x();
    const u32 lane = index / (query + kv);
    const u32 head = index % (query + kv);
    const bool key = head >= query;
    const u32 offset = key ? (lane * kv + head - query) * width
                           : (lane * query + head) * width;
    float *row = (key ? k : q) + offset;
    const float *weights = key ? k_norm : q_norm;
    const float scale = ordered_rms(row, width, epsilon, reduction);
    const u32 *state = cohort_state(control, count, layer, lane);
    const u32 position = cohort_position(control, count, lane);
    const u32 capacity = state[4];
    const u32 slot = window == 0 ? position
        : attention_slot(position, capacity, cohort_mask(capacity));
    float *keys = cohort_pointer(state);
    float *values = cohort_pointer(state + 2);
    for (u32 j = thread_x(); j < width / 2; j += block_size()) {
        const u32 other = j + width / 2;
        const float a = row[j] * scale * weights[j];
        const float b = row[other] * scale * weights[other];
        const float s = rotary[lane * width + 2 * j];
        const float c = rotary[lane * width + 2 * j + 1];
        const float left = a * c - b * s;
        const float right = b * c + a * s;
        row[j] = left;
        row[other] = right;
        if (key) {
            const u32 target = (slot * kv + head - query) * width;
            keys[target + j] = left;
            keys[target + other] = right;
            values[target + j] = v[offset + j];
            values[target + other] = v[offset + other];
        }
    }
}

template<u32 ScoreCapacity>
DEVICE void cohort_attention_impl(const float *q, const float *k, const float *v,
                                  const float *gates, float *out, const u32 *control,
                                  u32 count, u32 layer, u32 query, u32 kv,
                                  u32 width, u32 window) {
    const u32 lane = block_x() / query;
    const u32 head = block_x() % query;
    const u32 *state = cohort_state(control, count, layer, lane);
    const u32 capacity = state[4];
    attention_impl<ScoreCapacity>(q + lane * query * width,
        k + lane * kv * width, v + lane * kv * width,
        cohort_pointer(state), cohort_pointer(state + 2),
        gates + lane * query, out + lane * query * width,
        head, cohort_position(control, count, lane),
        cohort_position(control, count, lane), query, kv, width, window,
        capacity, cohort_mask(capacity), nullptr, nullptr, nullptr);
}

KERNEL void cohort_attention(const float *q, const float *k, const float *v,
                             const float *gates, float *out, const u32 *control,
                             u32 count, u32 layer, u32 query, u32 kv, u32 width, u32 window) {
    cohort_attention_impl<1024>(q, k, v, gates, out, control,
                                count, layer, query, kv, width, window);
}

template<bool Wide>
DEVICE void cohort_partial_impl(const float *q, float *partials,
                                const u32 *control, u32 count, u32 layer,
                                u32 query, u32 kv, u32 width, u32 window, u32 chunks) {
    const u32 lane = block_x() / (query * chunks);
    const u32 head = block_x() / chunks % query;
    const u32 chunk = block_x() % chunks;
    const u32 *state = cohort_state(control, count, layer, lane);
    const u32 capacity = state[4];
    attention_partial_impl<Wide>(q + lane * query * width,
        cohort_pointer(state), cohort_pointer(state + 2),
        partials + lane * query * chunks * (width + 2),
        head, chunk, cohort_position(control, count, lane),
        query, kv, width, window, capacity, cohort_mask(capacity), chunks);
}

KERNEL void cohort_attention_partial(const float *q, float *partials,
                                     const u32 *control, u32 count, u32 layer,
                                     u32 query, u32 kv, u32 width, u32 window, u32 chunks) {
    cohort_partial_impl<false>(q, partials, control, count, layer,
                               query, kv, width, window, chunks);
}

KERNEL void cohort_attention_partial128(const float *q, float *partials,
                                        const u32 *control, u32 count, u32 layer,
                                        u32 query, u32 kv, u32 width, u32 window, u32 chunks) {
    cohort_partial_impl<true>(q, partials, control, count, layer,
                              query, kv, width, window, chunks);
}

KERNEL void cohort_attention_merge(const float *partials, const float *gates,
                                   float *out, u32 query, u32 width, u32 chunks) {
    const u32 row = block_x();
    const u32 lane = row / query;
    attention_merge_long_impl(partials + lane * query * chunks * (width + 2),
        gates + lane * query, out + lane * query * width,
        row % query, width, chunks, nullptr, nullptr, nullptr);
}

KERNEL void cohort_select_partial(const float *logits, u32 vocab, u32 blocks,
                                  u32 *partials) {
    SHARED Candidate scratch[32];
    const u32 lane = block_x() / blocks;
    const u32 block = block_x() % blocks;
    Candidate best = neutral();
    for (u32 i = block * block_size() + thread_x(); i < vocab;
         i += blocks * block_size()) {
        const float score = logits[lane * vocab + i];
        if ((greedy_bits(score) & 0x7f800000u) == 0x7f800000u)
            best.invalid = 1;
        else
            best = choose(best, Candidate{score, i, 0});
    }
    best = block_best(best, scratch);
    if (thread_x() == 0) {
        const u32 offset = (lane * blocks + block) * 3;
        partials[offset] = greedy_bits(best.value);
        partials[offset + 1] = best.id;
        partials[offset + 2] = best.invalid;
    }
}

KERNEL void cohort_select_final(const u32 *partials, u32 blocks, u32 *output) {
    SHARED Candidate scratch[32];
    const u32 lane = block_x();
    Candidate best = neutral();
    for (u32 i = thread_x(); i < blocks; i += block_size()) {
        const u32 offset = (lane * blocks + i) * 3;
        best = choose(best, Candidate{greedy_float(partials[offset]),
                                     partials[offset + 1], partials[offset + 2]});
    }
    best = block_best(best, scratch);
    if (thread_x() == 0) {
        output[2 * lane] = best.id;
        output[2 * lane + 1] = best.invalid;
    }
}
