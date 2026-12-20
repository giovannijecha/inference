// Causal F32 history and grouped-query attention. Tiles never read future state.
#pragma once
#include "common/common.cuh"

DEVICE float short_conv_step(float *history, const float *filter, float *packed,
                             u32 width, u32 taps, u32 position, u32 channel) {
    const float input = packed[channel] * packed[channel + 2 * width];
    packed[channel] = input;
    history[(position % taps) * width + channel] = input;
    float sum = 0.0f;
    for (u32 tap = 0; tap < taps; ++tap) {
        const u32 time = (position + 1 + tap) % taps;
        sum += filter[channel * taps + tap] * history[time * width + channel];
    }
    return sum * packed[channel + width];
}

KERNEL void short_conv(float *history, const float *filter, float *packed,
                       float *out, u32 width, u32 taps, const u32 *cursor, u32 count) {
    const u32 channel = block_x() * block_size() + thread_x();
    if (channel >= width) return;
    for (u32 i = 0; i < count; ++i) {
        const u32 position = cursor[0] + i;
        out[i * width + channel] = short_conv_step(history, filter, packed + i * 3 * width,
                                                   width, taps, position, channel);
    }
}

// In a prefill tile, a causal tap can read the projected row directly.
// History is committed only after all output rows have consumed the old
// ring; this removes the per-channel serial walk without changing taps.
KERNEL void short_conv_batch(const float *history, const float *filter,
                             const float *packed, float *out,
                             u32 width, u32 taps, const u32 *cursor, u32 count) {
    const u32 index = block_x() * block_size() + thread_x();
    if (index >= width * count) return;
    const u32 i = index / width;
    const u32 channel = index % width;
    const u32 start = cursor[0];
    const u32 position = start + i;
    float sum = 0.0f;
    for (u32 tap = 0; tap < taps; ++tap) {
        const u32 end = position + 1 + tap;
        float value = 0.0f;
        if (end >= taps) {
            const u32 time = end - taps;
            if (time >= start) {
                const u32 offset = (time - start) * 3 * width + channel;
                value = packed[offset] * packed[offset + 2 * width];
            } else {
                value = history[(time % taps) * width + channel];
            }
        }
        sum += filter[channel * taps + tap] * value;
    }
    out[index] = sum * packed[i * 3 * width + channel + width];
}

KERNEL void short_conv_commit(float *history, float *packed, u32 width,
                              u32 taps, const u32 *cursor, u32 count) {
    const u32 index = block_x() * block_size() + thread_x();
    if (index >= width * count) return;
    const u32 i = index / width;
    const u32 channel = index % width;
    const u32 base = i * 3 * width + channel;
    const float value = packed[base] * packed[base + 2 * width];
    packed[base] = value;
    if (i + taps >= count) {
        const u32 position = cursor[0] + i;
        history[(position % taps) * width + channel] = value;
    }
}

DEVICE u32 attention_slot(u32 time, u32 capacity, u32 ring_mask) {
    return ring_mask != 0xffffffffu ? time & ring_mask : time % capacity;
}

KERNEL void prepare_attention(float *q, float *k, const float *v,
                               const float *q_norm, const float *k_norm,
                               const float *rotary, float *keys, float *values,
                               const u32 *cursor, u32 query, u32 kv, u32 width, float epsilon,
                               u32 capacity, u32 count, u32 window, u32 ring_mask) {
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
        // A multi-token sliding tile must retain historical slots until all
        // its queries finish. Its normalized K rows remain in batch scratch.
        // A single decode token may overwrite the one position just evicted.
        if (key && (window == 0 || count == 1)) {
            const u32 position = cursor[0] + token;
            const u32 slot = window == 0 ? position
                                         : attention_slot(position, capacity, ring_mask);
            const u32 cache = (slot * kv + head - query) * width;
            keys[cache + j] = left;
            keys[cache + other] = right;
            values[cache + j] = v[offset + j];
            values[cache + other] = v[offset + other];
        }
    }
}

DEVICE const float *attention_row(const float *batch, const float *history,
                                  u32 time, u32 begin, u32 stride, u32 kv_head,
                                  u32 width, u32 window, u32 capacity, u32 ring_mask) {
    if (window != 0 && time >= begin)
        return batch + (time - begin) * stride + kv_head * width;
    const u32 slot = window == 0 ? time : attention_slot(time, capacity, ring_mask);
    return history + slot * stride + kv_head * width;
}

template<u32 ScoreCapacity>
DEVICE void attention_impl(const float *q, const float *k, const float *v,
                      const float *keys, const float *values,
                      const float *gates, float *out, u32 row_index, u32 position, u32 begin,
                      u32 query, u32 kv, u32 width, u32 window,
                      u32 capacity, u32 ring_mask) {
    SHARED float scores[ScoreCapacity];
    SHARED float reduction[32];
    const u32 i = row_index;
    const u32 head = i % query;
    const u32 kv_head = head / (query / kv);
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 length = position + 1 - first;
    const u32 stride = kv * width;
    const u32 lane = thread_x() % 32;
    const u32 warp = thread_x() / 32;
    const float *row = q + i * width;
    const float scale = 1.0f / root(static_cast<float>(width));
    for (u32 t = warp; t < length; t += block_size() / 32) {
        const float *key = attention_row(k, keys, first + t, begin,
                                         stride, kv_head, width, window, capacity, ring_mask);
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
    const float gate = gates == nullptr ? 1.0f : sigmoid(gates[i]);
    for (u32 d = thread_x(); d < width; d += block_size()) {
        float sum = 0.0f;
        for (u32 t = 0; t < length; ++t)
            sum += scores[t] * attention_row(v, values, first + t, begin,
                                              stride, kv_head, width, window,
                                              capacity, ring_mask)[d];
        out[i * width + d] = sum * gate;
    }
}

// Keep the short-context kernel's scratch and launch shape unchanged. Both
// variants execute identical arithmetic, bounded by the checked KV capacity.
KERNEL void attention(const float *q, const float *k, const float *v,
                      const float *keys, const float *values,
                      const float *gates, float *out, const u32 *cursor,
                      u32 query, u32 kv, u32 width, u32 window,
                      u32 capacity, u32 ring_mask) {
    attention_impl<1024>(q, k, v, keys, values, gates, out, block_x(),
                         cursor[0] + block_x() / query, cursor[0], query, kv,
                         width, window, capacity, ring_mask);
}

KERNEL void attention_long(const float *q, const float *k, const float *v,
                           const float *keys, const float *values,
                           const float *gates, float *out, const u32 *cursor,
                           u32 query, u32 kv, u32 width, u32 window,
                           u32 capacity, u32 ring_mask) {
    attention_impl<4096>(q, k, v, keys, values, gates, out,
                         block_x(), cursor[0] + block_x() / query, cursor[0],
                         query, kv, width, window, capacity, ring_mask);
}

// Decode at a populated position can distribute each query over independent
// causal chunks. The merge uses their log-sum-exp statistics; no future KV
// is read, and the chunk grid is stable across captured decode positions.
template<bool Wide>
DEVICE void attention_partial_impl(const float *q, const float *keys, const float *values,
                              float *partials, u32 head, u32 chunk, u32 position,
                              u32 query, u32 kv, u32 width, u32 window,
                              u32 capacity, u32 ring_mask, u32 chunks) {
    SHARED float scores[64];
    SHARED float reduction[32];
    SHARED float value_partial[Wide ? 256 : 1];
    const u32 first = window != 0 && position + 1 > window ? position + 1 - window : 0;
    const u32 start = first + chunk * 64;
    float *partial = partials + (head * chunks + chunk) * (width + 2);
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
    const float *row = q + head * width;
    const float scale = 1.0f / root(static_cast<float>(width));
    float query_values[4];
    if (Wide) {
        #pragma unroll
        for (u32 part = 0; part < 4; ++part)
            query_values[part] = row[lane + part * 32];
    }
    for (u32 t = warp; t < length; t += block_size() / 32) {
        const u32 time = start + t;
        const u32 slot = window == 0 ? time
                                     : attention_slot(time, capacity, ring_mask);
        const float *key = keys + slot * stride + kv_head * width;
        float dot = 0.0f;
        if (Wide) {
            #pragma unroll
            for (u32 part = 0; part < 4; ++part)
                dot += query_values[part] * key[lane + part * 32];
        } else {
            for (u32 d = lane; d < width; d += 32)
                dot += row[d] * key[d];
        }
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
    if (Wide) {
        // Two groups of 128 threads accumulate alternating positions.
        // Increment the live ring slot rather than dividing for each value.
        const u32 d = thread_x() % 128;
        const u32 split = thread_x() / 128;
        u32 slot = window == 0 ? start + split
            : attention_slot(start + split, capacity, ring_mask);
        float sum = 0.0f;
        for (u32 t = split; t < length; t += 2) {
            sum += scores[t] * values[slot * stride + kv_head * width + d];
            slot += 2;
            if (window != 0 && slot >= capacity) slot -= capacity;
        }
        value_partial[thread_x()] = sum;
        barrier();
        if (thread_x() < 128)
            partial[2 + d] = value_partial[d] + value_partial[128 + d];
    } else {
        for (u32 d = thread_x(); d < width; d += block_size()) {
            float sum = 0.0f;
            for (u32 t = 0; t < length; ++t)
                sum += scores[t] * values[(window == 0 ? start + t
                    : attention_slot(start + t, capacity, ring_mask)) * stride
                    + kv_head * width + d];
            partial[2 + d] = sum;
        }
    }
}

KERNEL void attention_partial(const float *q, const float *keys, const float *values,
                              float *partials, const u32 *cursor,
                              u32 query, u32 kv, u32 width, u32 window,
                              u32 capacity, u32 ring_mask, u32 chunks) {
    attention_partial_impl<false>(q, keys, values, partials,
                                  block_x() / chunks, block_x() % chunks, cursor[0],
                                  query, kv, width, window, capacity, ring_mask, chunks);
}

// Width 128, 256 threads; same chunk and scratch layout as the generic path.
KERNEL void attention_partial128(const float *q, const float *keys, const float *values,
                                float *partials, const u32 *cursor,
                                u32 query, u32 kv, u32 width, u32 window,
                                u32 capacity, u32 ring_mask, u32 chunks) {
    attention_partial_impl<true>(q, keys, values, partials,
                                 block_x() / chunks, block_x() % chunks, cursor[0],
                                 query, kv, width, window, capacity, ring_mask, chunks);
}

// Only the final live positions of a sliding tile are committed. This keeps
// every slot unique even when the tile contains more tokens than the window.
KERNEL void commit_attention(const float *k, const float *v,
                             float *keys, float *values, const u32 *cursor,
                             u32 kv, u32 width, u32 capacity, u32 count, u32 ring_mask) {
    const u32 retained = count < capacity ? count : capacity;
    const u32 token = count - retained + block_x() / kv;
    const u32 head = block_x() % kv;
    const u32 source = (token * kv + head) * width;
    const u32 slot = attention_slot(cursor[0] + token, capacity, ring_mask);
    const u32 target = (slot * kv + head) * width;
    for (u32 d = thread_x(); d < width; d += block_size()) {
        keys[target + d] = k[source + d];
        values[target + d] = v[source + d];
    }
}

DEVICE void merge_attention_values(const float *base, const float *weights,
                           const float *gates, float *out, float denominator,
                           u32 head, u32 width, u32 chunks) {
    const float gate = gates == nullptr ? 1.0f : sigmoid(gates[head]);
    for (u32 d = thread_x(); d < width; d += block_size()) {
        float sum = 0.0f;
        for (u32 c = 0; c < chunks; ++c)
            sum += weights[c] * base[c * (width + 2) + 2 + d];
        out[head * width + d] = (sum / denominator) * gate;
    }
}

KERNEL void attention_merge(const float *partials, const float *gates, float *out,
                            u32 width, u32 chunks) {
    SHARED float weights[16];
    SHARED float denominator;
    const u32 head = block_x();
    const float *base = partials + head * chunks * (width + 2);
    if (thread_x() < 32) {
        const u32 c = thread_x();
        const float *p = base + (c < chunks ? c : 0) * (width + 2);
        const float maximum = warp_max(c < chunks ? p[0] : negative_infinity());
        const float total = c < chunks ? p[1] : 0.0f;
        const float factor = total == 0.0f ? 0.0f : exponential(p[0] - maximum);
        if (c < chunks) weights[c] = factor;
        const float combined = warp_sum(factor * total);
        if (c == 0) denominator = combined;
    }
    barrier();
    merge_attention_values(base, weights, gates, out, denominator, head, width, chunks);
}

// Keep the original ordered merge through 128 chunks. Larger contexts use
// bounded scratch and re-read chunk weights in causal order for each value.
DEVICE void attention_merge_long_impl(const float *partials, const float *gates, float *out,
                            u32 head, u32 width, u32 chunks) {
    SHARED float weights[128];
    SHARED float reduction[32];
    const u32 c = thread_x();
    const float *base = partials + head * chunks * (width + 2);
    if (chunks > 128) {
        float local_maximum = negative_infinity();
        for (u32 chunk = c; chunk < chunks; chunk += block_size()) {
            const float value = base[chunk * (width + 2)];
            local_maximum = local_maximum > value ? local_maximum : value;
        }
        const float maximum = reduce_max(local_maximum, reduction);
        float local_total = 0.0f;
        for (u32 chunk = c; chunk < chunks; chunk += block_size()) {
            const float *p = base + chunk * (width + 2);
            if (p[1] != 0.0f) local_total += exponential(p[0] - maximum) * p[1];
        }
        const float denominator = reduce_sum(local_total, reduction);
        const float gate = gates == nullptr ? 1.0f : sigmoid(gates[head]);
        for (u32 d = c; d < width; d += block_size()) {
            float sum = 0.0f;
            for (u32 chunk = 0; chunk < chunks; ++chunk) {
                const float *p = base + chunk * (width + 2);
                if (p[1] != 0.0f)
                    sum += exponential(p[0] - maximum) * p[2 + d];
            }
            out[head * width + d] = (sum / denominator) * gate;
        }
        return;
    }
    const float *p = base + (c < chunks ? c : 0) * (width + 2);
    const float maximum = reduce_max(c < chunks ? p[0] : negative_infinity(), reduction);
    const float total = c < chunks ? p[1] : 0.0f;
    const float factor = total == 0.0f ? 0.0f : exponential(p[0] - maximum);
    if (c < chunks) weights[c] = factor;
    const float denominator = reduce_sum(factor * total, reduction);
    merge_attention_values(base, weights, gates, out, denominator, head, width, chunks);
}

KERNEL void attention_merge_long(const float *partials, const float *gates, float *out,
                            u32 width, u32 chunks) {
    attention_merge_long_impl(partials, gates, out, block_x(), width, chunks);
}

// Per-head RMSNorm + amplitude-scaled RoPE preparation and optional KV commit.
KERNEL void amplitude_prepare(float *q, float *k, const float *v,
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
