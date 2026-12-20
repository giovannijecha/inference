// Generic paged relative-position + attention-sink GQA kernels supporting
// sliding-window ring wrap (`ring_len > 0`) or linear global KV (`ring_len == 0`)
// across F32 (kv_mode=0), F16 (kv_mode=1), Q8_0 (kv_mode=2), and Q4_0 (kv_mode=3).
#pragma once
#include "attention/kv_q4.cuh"

DEVICE unsigned long long rel_paged_slot(const u32 *block_tables, u32 max_blocks,
                                         u32 seq_id, u32 pos, u32 ring_len) {
    const u32 p = ring_len > 0u ? (pos % ring_len) : pos;
    const u32 phys = block_tables[static_cast<unsigned long long>(seq_id) * max_blocks
                                  + (p >> 4)];
    return static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS + (p & 15u);
}

// Ring-aware KV write into PagedKvArena (F32/F16/Q8_0/Q4_0).
// Grid: [count * num_kv, 1, 1], Block: [256, 1, 1].
KERNEL void rel_paged_kv_write(const float *k_in, const float *v_in,
                               void *k_arena, void *k_scales,
                               void *v_arena, void *v_scales,
                               const u32 *seq_ids, const u32 *positions,
                               const u32 *block_tables, u32 max_blocks,
                               u32 count, u32 num_kv, u32 head_dim,
                               u32 ring_len, u32 kv_mode) {
    const u32 blk = block_x();
    const u32 t = blk / num_kv;
    const u32 h = blk % num_kv;
    if (t >= count) return;
    const u32 tid = thread_x();
    const unsigned long long src = static_cast<unsigned long long>(t * num_kv + h) * head_dim;
    const unsigned long long slot = rel_paged_slot(
        block_tables, max_blocks, seq_ids[t], positions[t], ring_len);

    if (kv_mode == 0u) {
        float *ka = reinterpret_cast<float *>(k_arena);
        float *va = reinterpret_cast<float *>(v_arena);
        const unsigned long long dst = (slot * num_kv + h) * head_dim;
        for (u32 d = tid; d < head_dim; d += block_size()) {
            ka[dst + d] = k_in[src + d];
            va[dst + d] = v_in[src + d];
        }
    } else if (kv_mode == 1u) {
        u16 *ka = reinterpret_cast<u16 *>(k_arena);
        u16 *va = reinterpret_cast<u16 *>(v_arena);
        const unsigned long long dst = (slot * num_kv + h) * head_dim;
        for (u32 d = tid; d < head_dim; d += block_size()) {
            ka[dst + d] = f32_to_f16(k_in[src + d]);
            va[dst + d] = f32_to_f16(v_in[src + d]);
        }
    } else if (kv_mode == 2u) {
        const u32 groups = head_dim >> 5;
        const u32 warp = tid >> 5;
        const u32 lane = tid & 31u;
        if (warp >= groups) return;
        signed char *kq = reinterpret_cast<signed char *>(k_arena);
        signed char *vq = reinterpret_cast<signed char *>(v_arena);
        u16 *ks = reinterpret_cast<u16 *>(k_scales);
        u16 *vs = reinterpret_cast<u16 *>(v_scales);
        const unsigned long long q_dst = (slot * num_kv + h) * head_dim
                                       + static_cast<unsigned long long>(warp) * 32u;
        const unsigned long long s_dst = (slot * num_kv + h) * groups + warp;
        quantize_q8_group(k_in + src + warp * 32u, kq + q_dst, ks + s_dst, lane);
        quantize_q8_group(v_in + src + warp * 32u, vq + q_dst, vs + s_dst, lane);
    } else {
        const u32 groups = head_dim >> 5;
        const u32 warp = tid >> 5;
        const u32 lane = tid & 31u;
        if (warp >= groups) return;
        u8 *kq = reinterpret_cast<u8 *>(k_arena);
        u8 *vq = reinterpret_cast<u8 *>(v_arena);
        u16 *ks = reinterpret_cast<u16 *>(k_scales);
        u16 *vs = reinterpret_cast<u16 *>(v_scales);
        const unsigned long long q_dst = (slot * num_kv + h) * (head_dim >> 1)
                                       + static_cast<unsigned long long>(warp) * 16u;
        const unsigned long long s_dst = (slot * num_kv + h) * groups + warp;
        quantize_q4_group(k_in + src + warp * 32u, kq + q_dst, ks + s_dst, lane);
        quantize_q4_group(v_in + src + warp * 32u, vq + q_dst, vs + s_dst, lane);
    }
}

DEVICE float rel_load_kv_elem(const void *arena, const void *scales,
                              unsigned long long slot, u32 num_kv, u32 kv_h,
                              u32 head_dim, u32 d, u32 kv_mode) {
    const unsigned long long base = slot * num_kv + kv_h;
    if (kv_mode == 0u) {
        return reinterpret_cast<const float *>(arena)[base * head_dim + d];
    }
    if (kv_mode == 1u) {
        return half_value(reinterpret_cast<const u16 *>(arena)[base * head_dim + d]);
    }
    if (kv_mode == 2u) {
        const u32 groups = head_dim >> 5;
        const u32 g = d >> 5;
        const signed char q = reinterpret_cast<const signed char *>(arena)[base * head_dim + d];
        const float sc = half_value(reinterpret_cast<const u16 *>(scales)[base * groups + g]);
        return static_cast<float>(q) * sc;
    }
    const u32 groups = head_dim >> 5;
    const u32 g = d >> 5;
    const u32 local = d & 31u;
    const u8 packed = reinterpret_cast<const u8 *>(arena)[
        base * (head_dim >> 1) + g * 16u + (local & 15u)];
    const int nib = static_cast<int>((local < 16u) ? (packed & 0x0fu) : (packed >> 4)) - 8;
    const float sc = half_value(reinterpret_cast<const u16 *>(scales)[base * groups + g]);
    return static_cast<float>(nib) * sc;
}

// Dynamic split-KV relative-bias + sink paged decode across `batch` sequences.
// `partials` layout: `[(b * num_q + h) * num_splits + split]` of `(head_dim + 2)` floats.
// Grid: [num_q, batch, num_splits], Block: [256, 1, 1] (8 warps, head_dim <= 128).
KERNEL void rel_paged_attn_decode(const float *q, const float *rel_q, const float *rel_bias,
                                  const void *k_arena, const void *k_scales,
                                  const void *v_arena, const void *v_scales,
                                  float *partials, const u32 *seq_lens,
                                  const u32 *block_tables, u32 max_blocks,
                                  u32 num_q, u32 num_kv, u32 head_dim, u32 d_rel,
                                  u32 rel_extent, u32 window, u32 ring_len,
                                  u32 num_splits, u32 kv_mode) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][128];
    SHARED float s_rq[32];

    const u32 h = block_x();
    const u32 b = block_y();
    const u32 split = block_z();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;

    const u32 total_len = seq_lens[b];
    const u32 q_pos = total_len - 1u;
    const u32 first = (window > 0u && total_len > window) ? (total_len - window) : 0u;
    const u32 span = total_len - first;
    const u32 chunk = (span + num_splits - 1u) / num_splits;
    const u32 s_beg = first + split * chunk;
    const u32 s_end = (s_beg + chunk < total_len) ? (s_beg + chunk) : total_len;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));
    const u32 *bt = block_tables + static_cast<unsigned long long>(b) * max_blocks;

    if (tid < d_rel) {
        s_rq[tid] = rel_q[static_cast<unsigned long long>(b * num_q + h) * d_rel + tid];
    }
    barrier();

    float q_reg[4];
    float acc[4];
    const unsigned long long q_off = static_cast<unsigned long long>(b * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        const u32 d = r * 32u + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_w = negative_infinity();
    float l_w = 0.0f;

    for (u32 pos = s_beg + warp; pos < s_end; pos += 8u) {
        const u32 p = ring_len > 0u ? (pos % ring_len) : pos;
        const unsigned long long slot =
            static_cast<unsigned long long>(bt[p >> 4]) * KV_BLOCK_TOKENS + (p & 15u);
        float dot_qk = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) {
                dot_qk += q_reg[r] * rel_load_kv_elem(k_arena, k_scales, slot, num_kv, kv_h, head_dim, d, kv_mode);
            }
        }
        float score = warp_sum(dot_qk) * scale;
        const u32 dist = q_pos - pos;
        if (dist < rel_extent) {
            float rdot = 0.0f;
            if (lane < d_rel) {
                rdot = s_rq[lane] * rel_bias[static_cast<unsigned long long>(dist) * d_rel + lane];
            }
            score += warp_sum(rdot);
        }

        const float new_m = score > m_w ? score : m_w;
        const float fac = l_w > 0.0f ? exponential(m_w - new_m) : 0.0f;
        const float p_w = exponential(score - new_m);
        l_w = l_w * fac + p_w;
        m_w = new_m;
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) {
                const float vv = rel_load_kv_elem(v_arena, v_scales, slot, num_kv, kv_h, head_dim, d, kv_mode);
                acc[r] = acc[r] * fac + p_w * vv;
            }
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        const u32 d = r * 32u + lane;
        if (d < head_dim) s_acc[warp][d] = acc[r];
    }
    barrier();

    const u32 p_stride = head_dim + 2u;
    float *dst = partials + static_cast<unsigned long long>((b * num_q + h) * num_splits + split) * p_stride;
    if (tid < head_dim) {
        float gm = negative_infinity();
        for (u32 w = 0u; w < 8u; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        for (u32 w = 0u; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        dst[tid] = gacc;
        if (tid == 0u) {
            dst[head_dim] = gm;
            dst[head_dim + 1u] = gl;
        }
    }
}

// Merge `num_splits` decode partials + add per-head attention sink `exp(sinks[b * num_q + h])`.
// Grid: [num_q, batch, 1], Block: [128, 1, 1].
KERNEL void rel_paged_attn_decode_merge(const float *partials, const float *sinks, float *out,
                                        u32 num_q, u32 head_dim, u32 num_splits) {
    const u32 h = block_x();
    const u32 b = block_y();
    const u32 tid = thread_x();
    if (tid >= head_dim) return;

    const u32 p_stride = head_dim + 2u;
    const float *base = partials + static_cast<unsigned long long>(b * num_q + h) * num_splits * p_stride;
    float gm = sinks[static_cast<unsigned long long>(b) * num_q + h];
    for (u32 s = 0u; s < num_splits; ++s) {
        const float l = base[static_cast<unsigned long long>(s) * p_stride + head_dim + 1u];
        const float m = base[static_cast<unsigned long long>(s) * p_stride + head_dim];
        if (l > 0.0f && m > gm) gm = m;
    }
    float gl = exponential(sinks[static_cast<unsigned long long>(b) * num_q + h] - gm);
    float gacc = 0.0f;
    for (u32 s = 0u; s < num_splits; ++s) {
        const float *sp = base + static_cast<unsigned long long>(s) * p_stride;
        const float l = sp[head_dim + 1u];
        if (l > 0.0f) {
            const float fac = exponential(sp[head_dim] - gm);
            gl += l * fac;
            gacc += sp[tid] * fac;
        }
    }
    out[static_cast<unsigned long long>(b * num_q + h) * head_dim + tid] = gl > 0.0f ? (gacc / gl) : 0.0f;
}

// Causal paged prefill with relative-position bias + attention sink + ring-aware window.
// Grid: [num_q, count, 1], Block: [256, 1, 1] (8 warps parallelize across key positions).
KERNEL void rel_paged_attn_prefill(const float *q, const float *rel_q, const float *rel_bias,
                                   const float *sinks,
                                   const void *k_arena, const void *k_scales,
                                   const void *v_arena, const void *v_scales,
                                   float *out, const u32 *seq_ids, const u32 *positions,
                                   const u32 *block_tables, u32 max_blocks,
                                   u32 count, u32 num_q, u32 num_kv, u32 head_dim,
                                   u32 d_rel, u32 rel_extent, u32 window, u32 ring_len,
                                   u32 kv_mode) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][128];
    SHARED float s_rq[32];

    const u32 h = block_x();
    const u32 t = block_y();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    if (t >= count) return;

    const u32 q_pos = positions[t];
    const u32 total_len = q_pos + 1u;
    const u32 first = (window > 0u && total_len > window) ? (total_len - window) : 0u;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));
    const u32 *bt = block_tables + static_cast<unsigned long long>(seq_ids[t]) * max_blocks;

    if (tid < d_rel) {
        s_rq[tid] = rel_q[static_cast<unsigned long long>(t * num_q + h) * d_rel + tid];
    }
    barrier();

    float q_reg[4];
    float acc[4];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        const u32 d = r * 32u + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_w = negative_infinity();
    float l_w = 0.0f;
    for (u32 pos = first + warp; pos <= q_pos; pos += 8u) {
        const u32 p = ring_len > 0u ? (pos % ring_len) : pos;
        const unsigned long long slot =
            static_cast<unsigned long long>(bt[p >> 4]) * KV_BLOCK_TOKENS + (p & 15u);
        float dot_qk = 0.0f;
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) {
                dot_qk += q_reg[r] * rel_load_kv_elem(k_arena, k_scales, slot, num_kv, kv_h, head_dim, d, kv_mode);
            }
        }
        float score = warp_sum(dot_qk) * scale;
        const u32 dist = q_pos - pos;
        if (dist < rel_extent) {
            float rdot = 0.0f;
            if (lane < d_rel) {
                rdot = s_rq[lane] * rel_bias[static_cast<unsigned long long>(dist) * d_rel + lane];
            }
            score += warp_sum(rdot);
        }
        const float new_m = score > m_w ? score : m_w;
        const float fac = l_w > 0.0f ? exponential(m_w - new_m) : 0.0f;
        const float p_w = exponential(score - new_m);
        l_w = l_w * fac + p_w;
        m_w = new_m;
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            const u32 d = r * 32u + lane;
            if (d < head_dim) {
                const float vv = rel_load_kv_elem(v_arena, v_scales, slot, num_kv, kv_h, head_dim, d, kv_mode);
                acc[r] = acc[r] * fac + p_w * vv;
            }
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        const u32 d = r * 32u + lane;
        if (d < head_dim) s_acc[warp][d] = acc[r];
    }
    barrier();

    if (tid < head_dim) {
        const float sink_s = sinks[static_cast<unsigned long long>(t) * num_q + h];
        float gm = sink_s;
        for (u32 w = 0u; w < 8u; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = exponential(sink_s - gm);
        float gacc = 0.0f;
        for (u32 w = 0u; w < 8u; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        out[q_off + tid] = gl > 0.0f ? (gacc / gl) : 0.0f;
    }
}
