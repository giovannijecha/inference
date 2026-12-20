// Generic block-compressed sparse attention indexer (compress K, score Q,
// exact O(N) radix top-K block selection).
#pragma once
#include "attention/kv_q4.cuh"
#include "elementwise/elementwise.cuh"

// Compress newly completed `compress_ratio`-token blocks into `comp_k`:
// mean-pool raw keys -> RMSNorm(k_norm) -> partial RoPE at `block_idx * compress_ratio`.
// Grid: [num_new_blocks, 1, 1], Block: [256, 1, 1].
KERNEL void sparse_index_compress_k(const float *k_in, const float *tail_k,
                                    const float *k_norm, const float *freqs,
                                    float *comp_k, u32 prev_len, u32 head_dim,
                                    u32 rotary_dim, u32 compress_ratio, float eps) {
    SHARED float vec[256];
    SHARED float reduction[32];
    const u32 tid = thread_x();
    const u32 first_block = prev_len / compress_ratio;
    const u32 g = first_block + block_x();
    const u32 group_start = g * compress_ratio;
    const float inv_cr = 1.0f / static_cast<float>(compress_ratio);

    float sq = 0.0f;
    for (u32 d = tid; d < head_dim; d += block_size()) {
        float acc = 0.0f;
        for (u32 s = 0; s < compress_ratio; ++s) {
            const u32 p = group_start + s;
            if (p < prev_len) {
                acc += tail_k[static_cast<unsigned long long>(p % compress_ratio) * head_dim + d];
            } else {
                acc += k_in[static_cast<unsigned long long>(p - prev_len) * head_dim + d];
            }
        }
        const float v = acc * inv_cr;
        vec[d] = v;
        sq += v * v;
    }
    const float rms = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(head_dim) + eps);
    for (u32 d = tid; d < head_dim; d += block_size()) {
        vec[d] = vec[d] * rms * k_norm[d];
    }
    barrier();

    float *dst = comp_k + static_cast<unsigned long long>(g) * head_dim;
    const u32 half = rotary_dim >> 1;
    for (u32 d = tid; d < half; d += block_size()) {
        float sc[2];
        const float angle = static_cast<float>(static_cast<double>(group_start)
                                               * static_cast<double>(freqs[d]));
        rotation_pair(angle, sc);
        const float a = vec[d];
        const float b = vec[d + half];
        dst[d] = a * sc[1] - b * sc[0];
        dst[d + half] = b * sc[1] + a * sc[0];
    }
    for (u32 d = rotary_dim + tid; d < head_dim; d += block_size()) {
        dst[d] = vec[d];
    }
}

// Update trailing uncompressed raw keys after appending `count` keys to `prev_len`.
// Grid: [ceil(tail_len * head_dim / 256), 1, 1], Block: [256, 1, 1].
KERNEL void sparse_index_update_tail(const float *k_in, float *tail_k,
                                     u32 prev_len, u32 count, u32 head_dim, u32 compress_ratio) {
    const u32 new_len = prev_len + count;
    const u32 tail_len = new_len % compress_ratio;
    const u32 idx = block_x() * block_size() + thread_x();
    if (idx >= tail_len * head_dim) return;
    const u32 slot = idx / head_dim;
    const u32 d = idx % head_dim;
    const u32 p = (new_len - tail_len) + slot;
    if (p >= prev_len) {
        tail_k[static_cast<unsigned long long>(slot) * head_dim + d] =
            k_in[static_cast<unsigned long long>(p - prev_len) * head_dim + d];
    }
}

// Prepare indexer queries: per-head RMSNorm(q_norm) + partial RoPE at `start_pos + t`.
// Grid: [count * num_q_heads, 1, 1], Block: [256, 1, 1].
KERNEL void sparse_index_prep_q(const float *q_raw, const float *q_norm, const float *freqs,
                                float *q_out, u32 start_pos, u32 num_q_heads,
                                u32 head_dim, u32 rotary_dim, float eps) {
    SHARED float vec[256];
    SHARED float reduction[32];
    const u32 tid = thread_x();
    const u32 blk = block_x();
    const u32 t = blk / num_q_heads;
    const u32 h = blk % num_q_heads;
    const unsigned long long off = static_cast<unsigned long long>(t * num_q_heads + h) * head_dim;
    const float *src = q_raw + off;
    float *dst = q_out + off;

    float sq = 0.0f;
    for (u32 d = tid; d < head_dim; d += block_size()) {
        const float v = src[d];
        vec[d] = v;
        sq += v * v;
    }
    const float rms = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(head_dim) + eps);
    for (u32 d = tid; d < head_dim; d += block_size()) {
        vec[d] = vec[d] * rms * q_norm[d];
    }
    barrier();

    const u32 pos = start_pos + t;
    const u32 half = rotary_dim >> 1;
    for (u32 d = tid; d < half; d += block_size()) {
        float sc[2];
        const float angle = static_cast<float>(static_cast<double>(pos)
                                               * static_cast<double>(freqs[d]));
        rotation_pair(angle, sc);
        const float a = vec[d];
        const float b = vec[d + half];
        dst[d] = a * sc[1] - b * sc[0];
        dst[d + half] = b * sc[1] + a * sc[0];
    }
    for (u32 d = rotary_dim + tid; d < head_dim; d += block_size()) {
        dst[d] = vec[d];
    }
}

// Compute block relevance scores: scores[t, g] = sum_h relu(dot(q[t, h], comp_k[g])) / sqrt(head_dim).
// Grid: [ceil(max_blocks / 8), count, 1], Block: [256, 1, 1] (1 warp per compressed block).
KERNEL void sparse_index_score_q(const float *q_prepped, const float *comp_k, float *scores,
                                 u32 start_pos, u32 score_stride, u32 num_q_heads,
                                 u32 head_dim, u32 compress_ratio) {
    const u32 t = block_y();
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 g = block_x() * 8u + warp;
    const u32 complete_blocks = (start_pos + t + 1u) / compress_ratio;
    if (g >= complete_blocks) return;

    const float *k = comp_k + static_cast<unsigned long long>(g) * head_dim;
    const float *qt = q_prepped + static_cast<unsigned long long>(t * num_q_heads) * head_dim;
    float total = 0.0f;
    for (u32 h = 0; h < num_q_heads; ++h) {
        const float *qh = qt + static_cast<unsigned long long>(h) * head_dim;
        float dot = 0.0f;
        for (u32 d = lane; d < head_dim; d += 32u) {
            dot += qh[d] * k[d];
        }
        dot = warp_sum(dot);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0) {
        scores[static_cast<unsigned long long>(t) * score_stride + g] =
            total / root(static_cast<float>(head_dim));
    }
}

DEVICE u32 float_to_sortable_u32(float v) {
    const u32 bits = float_bits(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

DEVICE u32 warp_ballot(bool pred) {
    u32 mask;
    asm("{ .reg .pred p; setp.ne.u32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }"
        : "=r"(mask) : "r"(pred ? 1u : 0u));
    return mask;
}

DEVICE u32 popcnt32(u32 v) {
    u32 out;
    asm("popc.b32 %0, %1;" : "=r"(out) : "r"(v));
    return out;
}

// Exact O(N) 4-pass 8-bit radix top-K block selector.
// Tie-break: smaller block index wins. Output indices are strictly ascending.
// Grid: [count, 1, 1], Block: [256, 1, 1].
KERNEL void sparse_index_topk_blocks(const float *scores, u32 *out_blocks, u32 *out_counts,
                                     u32 start_pos, u32 score_stride,
                                     u32 compress_ratio, u32 top_blocks) {
    SHARED u32 hist[256];
    SHARED u32 s_only_key[256];
    SHARED u32 s_prefix;
    SHARED u32 s_rem;
    SHARED u32 s_done;
    SHARED u32 s_eq_warp[8];
    SHARED u32 s_gt_warp[8];
    SHARED u32 s_sel_warp[8];
    SHARED u32 s_any_hit;
    SHARED u32 s_eq_taken;
    SHARED u32 s_out_written;

    const u32 t = block_x();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 n_blocks = (start_pos + t + 1u) / compress_ratio;
    u32 *dst = out_blocks + static_cast<unsigned long long>(t) * top_blocks;

    if (n_blocks <= top_blocks) {
        for (u32 g = tid; g < n_blocks; g += 256u) {
            dst[g] = g;
        }
        if (tid == 0) out_counts[t] = n_blocks;
        return;
    }

    const float *row = scores + static_cast<unsigned long long>(t) * score_stride;
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = top_blocks;
        s_done = 0u;
    }
    barrier();

    for (u32 pass = 0; pass < 4u; ++pass) {
        const u32 shift = 24u - pass * 8u;
        const u32 mask = pass == 0u ? 0u : ~((1u << (shift + 8u)) - 1u);
        const u32 cur_prefix = s_prefix;
        hist[tid] = 0u;
        barrier();

        for (u32 g = tid; g < n_blocks; g += 256u) {
            const u32 key = float_to_sortable_u32(row[g]);
            if ((key & mask) == cur_prefix) {
                const u32 bin = (key >> shift) & 0xffu;
                u32 old;
                asm volatile("atom.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(hist + bin) : "memory");
                if (old == 0u) s_only_key[bin] = key;
            }
        }
        barrier();

        if (tid == 0) {
            u32 rem = s_rem;
            u32 chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const u32 c = hist[b];
                if (c < rem) {
                    rem -= c;
                } else {
                    chosen = static_cast<u32>(b);
                    break;
                }
            }
            if (hist[chosen] == 1u && rem == 1u) {
                s_prefix = s_only_key[chosen];
                s_rem = 1u;
                s_done = 1u;
            } else {
                s_prefix = cur_prefix | (chosen << shift);
                s_rem = rem;
            }
        }
        barrier();
        if (s_done != 0u) break;
    }

    const u32 threshold = s_prefix;
    const u32 eq_needed = s_rem;
    if (tid == 0) {
        s_eq_taken = 0u;
        s_out_written = 0u;
        out_counts[t] = top_blocks;
    }
    barrier();

    const u32 lane_mask = (1u << lane) - 1u;
    for (u32 base = 0; base < n_blocks; base += 256u) {
        const u32 g = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (g < n_blocks) {
            const u32 key = float_to_sortable_u32(row[g]);
            is_gt = key > threshold;
            is_eq = key == threshold;
        }
        const u32 eq_ballot = warp_ballot(is_eq);
        const u32 gt_ballot = warp_ballot(is_gt);
        if (lane == 0) {
            s_eq_warp[warp] = popcnt32(eq_ballot);
            s_gt_warp[warp] = popcnt32(gt_ballot);
        }
        barrier();
        if (tid == 0) {
            u32 total_hits = 0u;
            for (u32 w = 0; w < 8u; ++w) {
                total_hits += s_eq_warp[w] + s_gt_warp[w];
            }
            s_any_hit = total_hits;
            if (total_hits != 0u) {
                u32 run = s_eq_taken;
                for (u32 w = 0; w < 8u; ++w) {
                    const u32 c = s_eq_warp[w];
                    s_eq_warp[w] = run;
                    run += c;
                }
                s_eq_taken = run;
            }
        }
        barrier();
        if (s_any_hit == 0u) continue;

        const u32 eq_rank = s_eq_warp[warp] + popcnt32(eq_ballot & lane_mask);
        const bool is_sel = is_gt || (is_eq && eq_rank < eq_needed);
        const u32 sel_ballot = warp_ballot(is_sel);
        if (lane == 0) s_sel_warp[warp] = popcnt32(sel_ballot);
        barrier();
        if (tid == 0) {
            u32 run = s_out_written;
            for (u32 w = 0; w < 8u; ++w) {
                const u32 c = s_sel_warp[w];
                s_sel_warp[w] = run;
                run += c;
            }
            s_out_written = run;
        }
        barrier();

        if (is_sel) {
            const u32 out_idx = s_sel_warp[warp] + popcnt32(sel_ballot & lane_mask);
            dst[out_idx] = g;
        }
        barrier();
    }
    (void)s_gt_warp;
}
