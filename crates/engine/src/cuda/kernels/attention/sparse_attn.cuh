// Selected-row causal gated GQA over paged F32, F16, and Q4_0 KV caches.
#pragma once
#include "attention/kv_q4.cuh"

// Helper: map sparse token ordinal `idx` in `[0 .. n_sel*cr + tail_len)` to logical KV position.
DEVICE u32 sparse_logical_pos(const u32 *sel_blocks, u32 n_sel, u32 compress_ratio,
                              u32 tail_start, u32 idx) {
    const u32 sel_tokens = n_sel * compress_ratio;
    if (idx < sel_tokens) {
        return sel_blocks[idx / compress_ratio] * compress_ratio + (idx % compress_ratio);
    }
    return tail_start + (idx - sel_tokens);
}

// Helper: merge 8 warp online-softmax accumulators in shared memory and write gated output.
DEVICE void sparse_merge_and_store(float m, float l, const float acc[8],
                                   float *s_m, float *s_l, float s_acc[8][256],
                                   const float *gate, float *out,
                                   unsigned long long q_off, u32 head_dim, u32 has_gate) {
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32u + lane;
        if (d < head_dim) s_acc[warp][d] = acc[r];
    }
    barrier();
    if (tid < head_dim) {
        float gm = negative_infinity();
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        float y = gl > 0.0f ? (gacc / gl) : 0.0f;
        if (has_gate) y *= sigmoid(gate[q_off + tid]);
        out[q_off + tid] = y;
    }
}

// Selected-row causal gated GQA over paged F32 KV (strict).
// Grid: [num_q, count, 1], Block: [256, 1, 1].
KERNEL void paged_sparse_attn_f32(const float *q, const float *gate,
                                  const float *k_arena, const float *v_arena,
                                  float *out, const u32 *block_table,
                                  const u32 *selected_blocks, const u32 *selected_counts,
                                  u32 start_pos, u32 top_blocks, u32 compress_ratio,
                                  u32 num_q, u32 num_kv, u32 head_dim, u32 has_gate) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 h = block_x();
    const u32 t = block_y();
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    const u32 q_pos = start_pos + t;
    const u32 complete_blocks = (q_pos + 1u) / compress_ratio;
    const u32 tail_start = complete_blocks * compress_ratio;
    const u32 tail_len = (q_pos + 1u) - tail_start;
    const u32 n_sel = selected_counts[t];
    const u32 total_tokens = n_sel * compress_ratio + tail_len;
    const u32 *sel = selected_blocks + static_cast<unsigned long long>(t) * top_blocks;

    float q_reg[8], acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32u + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;
    for (u32 idx = warp; idx < total_tokens; idx += 8u) {
        const u32 pos = sparse_logical_pos(sel, n_sel, compress_ratio, tail_start, idx);
        const unsigned long long slot =
            static_cast<unsigned long long>(block_table[pos >> 4]) * KV_BLOCK_TOKENS + (pos & 15u);
        const unsigned long long kv_off = (slot * num_kv + kv_h) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) dot += q_reg[r] * k_arena[kv_off + d];
        }
        dot = warp_sum(dot) * scale;
        const float m_new = dot > m ? dot : m;
        const float alpha = l == 0.0f ? 0.0f : exponential(m - m_new);
        const float p = exponential(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) acc[r] = acc[r] * alpha + p * v_arena[kv_off + d];
        }
    }
    sparse_merge_and_store(m, l, acc, s_m, s_l, s_acc, gate, out, q_off, head_dim, has_gate);
}

// Selected-row causal gated GQA over paged F16 KV.
// Grid: [num_q, count, 1], Block: [256, 1, 1].
KERNEL void paged_sparse_attn_f16(const float *q, const float *gate,
                                  const u16 *k_arena, const u16 *v_arena,
                                  float *out, const u32 *block_table,
                                  const u32 *selected_blocks, const u32 *selected_counts,
                                  u32 start_pos, u32 top_blocks, u32 compress_ratio,
                                  u32 num_q, u32 num_kv, u32 head_dim, u32 has_gate) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 h = block_x();
    const u32 t = block_y();
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    const u32 q_pos = start_pos + t;
    const u32 complete_blocks = (q_pos + 1u) / compress_ratio;
    const u32 tail_start = complete_blocks * compress_ratio;
    const u32 tail_len = (q_pos + 1u) - tail_start;
    const u32 n_sel = selected_counts[t];
    const u32 total_tokens = n_sel * compress_ratio + tail_len;
    const u32 *sel = selected_blocks + static_cast<unsigned long long>(t) * top_blocks;

    float q_reg[8], acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32u + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;
    for (u32 idx = warp; idx < total_tokens; idx += 8u) {
        const u32 pos = sparse_logical_pos(sel, n_sel, compress_ratio, tail_start, idx);
        const unsigned long long slot =
            static_cast<unsigned long long>(block_table[pos >> 4]) * KV_BLOCK_TOKENS + (pos & 15u);
        const unsigned long long kv_off = (slot * num_kv + kv_h) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) dot += q_reg[r] * half_value(k_arena[kv_off + d]);
        }
        dot = warp_sum(dot) * scale;
        const float m_new = dot > m ? dot : m;
        const float alpha = l == 0.0f ? 0.0f : exponential(m - m_new);
        const float p = exponential(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) acc[r] = acc[r] * alpha + p * half_value(v_arena[kv_off + d]);
        }
    }
    sparse_merge_and_store(m, l, acc, s_m, s_l, s_acc, gate, out, q_off, head_dim, has_gate);
}

// Selected-row causal gated GQA over paged Q4_0 KV.
// Grid: [num_q, count, 1], Block: [256, 1, 1].
KERNEL void paged_sparse_attn_q4(const float *q, const float *gate,
                                 const u8 *k_q, const u16 *k_s,
                                 const u8 *v_q, const u16 *v_s,
                                 float *out, const u32 *block_table,
                                 const u32 *selected_blocks, const u32 *selected_counts,
                                 u32 start_pos, u32 top_blocks, u32 compress_ratio,
                                 u32 num_q, u32 num_kv, u32 head_dim, u32 has_gate) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 h = block_x();
    const u32 t = block_y();
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 kv_h = h / (num_q / num_kv);
    const u32 groups = head_dim >> 5;
    const u32 half_hd = head_dim >> 1;
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    const u32 q_pos = start_pos + t;
    const u32 complete_blocks = (q_pos + 1u) / compress_ratio;
    const u32 tail_start = complete_blocks * compress_ratio;
    const u32 tail_len = (q_pos + 1u) - tail_start;
    const u32 n_sel = selected_counts[t];
    const u32 total_tokens = n_sel * compress_ratio + tail_len;
    const u32 *sel = selected_blocks + static_cast<unsigned long long>(t) * top_blocks;

    float q_reg[8], acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32u + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;
    for (u32 idx = warp; idx < total_tokens; idx += 8u) {
        const u32 pos = sparse_logical_pos(sel, n_sel, compress_ratio, tail_start, idx);
        const unsigned long long slot =
            static_cast<unsigned long long>(block_table[pos >> 4]) * KV_BLOCK_TOKENS + (pos & 15u);
        const unsigned long long q_base = (slot * num_kv + kv_h) * half_hd;
        const unsigned long long s_base = (slot * num_kv + kv_h) * groups;
        float dot = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            if (r < groups) {
                dot += q_reg[r] * dequant_q4_lane(k_q + q_base + r * 16u, k_s[s_base + r], lane);
            }
        }
        dot = warp_sum(dot) * scale;
        const float m_new = dot > m ? dot : m;
        const float alpha = l == 0.0f ? 0.0f : exponential(m - m_new);
        const float p = exponential(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            if (r < groups) {
                acc[r] = acc[r] * alpha
                    + p * dequant_q4_lane(v_q + q_base + r * 16u, v_s[s_base + r], lane);
            }
        }
    }
    sparse_merge_and_store(m, l, acc, s_m, s_l, s_acc, gate, out, q_off, head_dim, has_gate);
}

// Split-K partial pass for single-token Q4_0 sparse attention (`count == 1`, long context).
// Grid: [num_q, splits, 1], Block: [256, 1, 1].
// Writes `partials[(h * splits + s) * (head_dim + 2)]` = `{ m, l, acc[0..head_dim] }`.
KERNEL void paged_sparse_attn_q4_partial(const float *q,
                                         const u8 *k_q, const u16 *k_s,
                                         const u8 *v_q, const u16 *v_s,
                                         float *partials, const u32 *block_table,
                                         const u32 *selected_blocks, const u32 *selected_counts,
                                         u32 start_pos, u32 top_blocks, u32 compress_ratio,
                                         u32 num_q, u32 num_kv, u32 head_dim, u32 splits) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 h = block_x();
    const u32 split = block_y();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 kv_h = h / (num_q / num_kv);
    const u32 groups = head_dim >> 5;
    const u32 half_hd = head_dim >> 1;
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    const u32 complete_blocks = (start_pos + 1u) / compress_ratio;
    const u32 tail_start = complete_blocks * compress_ratio;
    const u32 tail_len = (start_pos + 1u) - tail_start;
    const u32 n_sel = selected_counts[0];
    const u32 total_tokens = n_sel * compress_ratio + tail_len;
    const u32 chunk = (total_tokens + splits - 1u) / splits;
    const u32 idx_start = split * chunk;
    const u32 idx_end = idx_start + chunk < total_tokens ? idx_start + chunk : total_tokens;

    const u32 stride = head_dim + 2u;
    float *dst = partials + static_cast<unsigned long long>(h * splits + split) * stride;
    if (idx_start >= idx_end) {
        if (tid == 0) {
            dst[0] = negative_infinity();
            dst[1] = 0.0f;
        }
        return;
    }

    float q_reg[8], acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32u + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;
    for (u32 idx = idx_start + warp; idx < idx_end; idx += 8u) {
        const u32 pos = sparse_logical_pos(selected_blocks, n_sel, compress_ratio, tail_start, idx);
        const unsigned long long slot =
            static_cast<unsigned long long>(block_table[pos >> 4]) * KV_BLOCK_TOKENS + (pos & 15u);
        const unsigned long long q_base = (slot * num_kv + kv_h) * half_hd;
        const unsigned long long s_base = (slot * num_kv + kv_h) * groups;
        float dot = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            if (r < groups) {
                dot += q_reg[r] * dequant_q4_lane(k_q + q_base + r * 16u, k_s[s_base + r], lane);
            }
        }
        dot = warp_sum(dot) * scale;
        const float m_new = dot > m ? dot : m;
        const float alpha = l == 0.0f ? 0.0f : exponential(m - m_new);
        const float p = exponential(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            if (r < groups) {
                acc[r] = acc[r] * alpha
                    + p * dequant_q4_lane(v_q + q_base + r * 16u, v_s[s_base + r], lane);
            }
        }
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32u + lane;
        if (d < head_dim) s_acc[warp][d] = acc[r];
    }
    barrier();
    if (tid < head_dim) {
        float gm = negative_infinity();
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        for (u32 w = 0; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        if (tid == 0) {
            dst[0] = gm;
            dst[1] = gl;
        }
        dst[2u + tid] = gacc;
    }
}

// Merge `splits` partial online-softmax accumulators and apply optional sigmoid gate.
// Grid: [num_q, count, 1], Block: [256, 1, 1].
KERNEL void paged_sparse_attn_q4_merge(const float *partials, const float *gate,
                                       float *out, u32 num_q, u32 head_dim,
                                       u32 splits, u32 has_gate) {
    const u32 h = block_x();
    const u32 t = block_y();
    const u32 tid = thread_x();
    if (tid >= head_dim) return;
    const unsigned long long row_h = static_cast<unsigned long long>(t) * num_q + h;
    const u32 stride = head_dim + 2u;
    const float *base = partials + (row_h * splits) * stride;
    float gm = negative_infinity();
    for (u32 s = 0; s < splits; ++s) {
        const float sl = base[s * stride + 1u];
        const float sm = base[s * stride];
        if (sl > 0.0f && sm > gm) gm = sm;
    }
    float gl = 0.0f;
    float gacc = 0.0f;
    for (u32 s = 0; s < splits; ++s) {
        const float sl = base[s * stride + 1u];
        if (sl > 0.0f) {
            const float fac = exponential(base[s * stride] - gm);
            gl += sl * fac;
            gacc += base[s * stride + 2u + tid] * fac;
        }
    }
    const unsigned long long q_off = row_h * head_dim;
    float y = gl > 0.0f ? (gacc / gl) : 0.0f;
    if (has_gate) y *= sigmoid(gate[q_off + tid]);
    out[q_off + tid] = y;
}

// Split interleaved [Q, Gate] + per-head RMSNorm(q_norm/k_norm) + partial RoPE
// into separate F32 buffers `q_out`, `gate_out`, `k_out` ready for any KV tier write.
// Grid: [count * (num_q + num_kv), 1, 1], Block: [256, 1, 1].
KERNEL void gated_prep_qk_only(const float *q_gate, float *q_out, float *gate_out,
                               const float *k_in, float *k_out,
                               const float *q_norm, const float *k_norm,
                               const float *rot, u32 count, u32 num_q, u32 num_kv,
                               u32 head_dim, u32 rotary_dim, float eps) {
    SHARED float vec[512];
    SHARED float reduction[32];
    const u32 tid = thread_x();
    const u32 blk = block_x();
    const u32 q_blocks = count * num_q;
    const u32 half = rotary_dim >> 1;

    if (blk < q_blocks) {
        const u32 t = blk / num_q;
        const u32 h = blk % num_q;
        const float *src_q = q_gate + static_cast<unsigned long long>(t * num_q + h) * (2u * head_dim);
        const float *src_g = src_q + head_dim;
        float *dst_q = q_out + static_cast<unsigned long long>(t * num_q + h) * head_dim;
        float *dst_g = gate_out + static_cast<unsigned long long>(t * num_q + h) * head_dim;

        float sq = 0.0f;
        for (u32 d = tid; d < head_dim; d += block_size()) {
            const float v = src_q[d];
            vec[d] = v;
            sq += v * v;
            dst_g[d] = src_g[d];
        }
        const float rms = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(head_dim) + eps);
        for (u32 d = tid; d < head_dim; d += block_size())
            vec[d] = vec[d] * rms * q_norm[d];
        barrier();

        const float *r = rot + static_cast<unsigned long long>(t) * rotary_dim;
        for (u32 d = tid; d < half; d += block_size()) {
            const float s = r[d * 2u], c = r[d * 2u + 1u];
            const float a = vec[d], b = vec[d + half];
            dst_q[d] = a * c - b * s;
            dst_q[d + half] = b * c + a * s;
        }
        for (u32 d = rotary_dim + tid; d < head_dim; d += block_size())
            dst_q[d] = vec[d];
    } else {
        const u32 kv_blk = blk - q_blocks;
        const u32 t = kv_blk / num_kv;
        const u32 h = kv_blk % num_kv;
        const unsigned long long off = static_cast<unsigned long long>(t * num_kv + h) * head_dim;
        const float *src_k = k_in + off;
        float *dst_k = k_out + off;

        float sq = 0.0f;
        for (u32 d = tid; d < head_dim; d += block_size()) {
            const float v = src_k[d];
            vec[d] = v;
            sq += v * v;
        }
        const float rms = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(head_dim) + eps);
        for (u32 d = tid; d < head_dim; d += block_size())
            vec[d] = vec[d] * rms * k_norm[d];
        barrier();

        const float *r = rot + static_cast<unsigned long long>(t) * rotary_dim;
        for (u32 d = tid; d < half; d += block_size()) {
            const float s = r[d * 2u], c = r[d * 2u + 1u];
            const float a = vec[d], b = vec[d + half];
            dst_k[d] = a * c - b * s;
            dst_k[d + half] = b * c + a * s;
        }
        for (u32 d = rotary_dim + tid; d < head_dim; d += block_size())
            dst_k[d] = vec[d];
    }
}
