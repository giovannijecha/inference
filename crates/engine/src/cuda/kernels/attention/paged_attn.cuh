// Block-paged KV (B = 16) kernels for F16 and Q8_0 KV caches:
// ragged KV writes, 4-CTA split-KV batched decode across C independent
// sequences, and in-place paged prefill with zero-copy prefix reuse.
#pragma once
#include "common/common.cuh"

static constexpr u32 KV_BLOCK_TOKENS = 16;

// Helper: linear token slot in [num_blocks, 16] for (seq_id, logical_pos).
DEVICE unsigned long long paged_slot(const u32 *block_tables, u32 max_blocks,
                                     u32 seq_id, u32 pos) {
    const u32 phys = block_tables[static_cast<unsigned long long>(seq_id) * max_blocks
                                  + (pos >> 4)];
    return static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS + (pos & 15);
}

// Write `count` normalized/rotated K and raw V rows into the F16 paged KV arena.
// Grid: [count * num_kv, 1, 1], Block: [256, 1, 1].
KERNEL void paged_kv_write_f16(const float *k_in, const float *v_in,
                               u16 *k_arena, u16 *v_arena,
                               const u32 *seq_ids, const u32 *positions,
                               const u32 *block_tables, u32 max_blocks,
                               u32 count, u32 num_kv, u32 head_dim) {
    const u32 blk = block_x();
    const u32 t = blk / num_kv;
    const u32 h = blk % num_kv;
    if (t >= count) return;
    const u32 tid = thread_x();
    const unsigned long long src = static_cast<unsigned long long>(t * num_kv + h) * head_dim;
    const unsigned long long slot = paged_slot(block_tables, max_blocks, seq_ids[t], positions[t]);
    const unsigned long long dst = (slot * num_kv + h) * head_dim;
    for (u32 d = tid; d < head_dim; d += block_size()) {
        k_arena[dst + d] = f32_to_f16(k_in[src + d]);
        v_arena[dst + d] = f32_to_f16(v_in[src + d]);
    }
}

// Quantize one 32-element group into symmetric Q8_0 (i8 + F16 scale).
DEVICE void quantize_q8_group(const float *src, signed char *dst_q, u16 *dst_s, u32 lane) {
    const float v = src[lane];
    float amax = v < 0.0f ? -v : v;
    #pragma unroll
    for (u32 off = 16; off > 0; off >>= 1) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=f"(other) : "f"(amax), "r"(off));
        if (other > amax) amax = other;
    }
    const float scale = amax / 127.0f;
    const float inv = scale > 0.0f ? (127.0f / amax) : 0.0f;
    int q;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(v * inv));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst_q[lane] = static_cast<signed char>(q);
    if (lane == 0) *dst_s = f32_to_f16(scale);
}

// Write `count` K and V rows into the Q8_0 paged KV arena (head_dim % 32 == 0).
// Grid: [count * num_kv, 1, 1], Block: [256, 1, 1] (up to 8 warps = 256 dims).
KERNEL void paged_kv_write_q8(const float *k_in, const float *v_in,
                              signed char *k_q, u16 *k_s,
                              signed char *v_q, u16 *v_s,
                              const u32 *seq_ids, const u32 *positions,
                              const u32 *block_tables, u32 max_blocks,
                              u32 count, u32 num_kv, u32 head_dim) {
    const u32 blk = block_x();
    const u32 t = blk / num_kv;
    const u32 h = blk % num_kv;
    if (t >= count) return;
    const u32 groups = head_dim >> 5;
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    if (warp >= groups) return;
    const unsigned long long src = static_cast<unsigned long long>(t * num_kv + h) * head_dim
                                   + static_cast<unsigned long long>(warp) * 32;
    const unsigned long long slot = paged_slot(block_tables, max_blocks, seq_ids[t], positions[t]);
    const unsigned long long q_dst = (slot * num_kv + h) * head_dim
                                     + static_cast<unsigned long long>(warp) * 32;
    const unsigned long long s_dst = (slot * num_kv + h) * groups + warp;
    quantize_q8_group(k_in + src, k_q + q_dst, k_s + s_dst, lane);
    quantize_q8_group(v_in + src, v_q + q_dst, v_s + s_dst, lane);
}

// Fused gated Q/gate split + per-head RMSNorm + partial RoPE + ragged F16 paged KV write.
// Grid: [count * (num_q + num_kv), 1, 1], Block: [256, 1, 1].
KERNEL void paged_gated_prep_qk_f16(const float *q_gate, float *q_out, float *gate_out,
                                    const float *k_in, const float *v_in,
                                    const float *q_norm, const float *k_norm,
                                    const float *rot, u16 *k_arena, u16 *v_arena,
                                    const u32 *seq_ids, const u32 *positions,
                                    const u32 *block_tables, u32 max_blocks,
                                    u32 count, u32 num_q, u32 num_kv,
                                    u32 head_dim, u32 rotary_dim, float eps) {
    SHARED float vec[512];
    SHARED float reduction[32];
    const u32 tid = thread_x();
    const u32 block = block_x();
    const u32 q_blocks = count * num_q;
    const u32 half = rotary_dim / 2;

    if (block < q_blocks) {
        const u32 t = block / num_q;
        const u32 h = block % num_q;
        const float *src_q = q_gate + static_cast<unsigned long long>(t * num_q + h) * (2 * head_dim);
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
            const float s = r[d * 2], c = r[d * 2 + 1];
            const float a = vec[d], b = vec[d + half];
            dst_q[d] = a * c - b * s;
            dst_q[d + half] = b * c + a * s;
        }
        for (u32 d = rotary_dim + tid; d < head_dim; d += block_size())
            dst_q[d] = vec[d];
    } else {
        const u32 kv_block = block - q_blocks;
        const u32 t = kv_block / num_kv;
        const u32 h = kv_block % num_kv;
        const unsigned long long src_off = static_cast<unsigned long long>(t * num_kv + h) * head_dim;
        const unsigned long long slot = paged_slot(block_tables, max_blocks, seq_ids[t], positions[t]);
        const unsigned long long dst_off = (slot * num_kv + h) * head_dim;
        const float *src_k = k_in + src_off;
        const float *src_v = v_in + src_off;
        u16 *dst_k = k_arena + dst_off;
        u16 *dst_v = v_arena + dst_off;

        float sq = 0.0f;
        for (u32 d = tid; d < head_dim; d += block_size()) {
            const float v = src_k[d];
            vec[d] = v;
            sq += v * v;
            dst_v[d] = f32_to_f16(src_v[d]);
        }
        const float rms = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(head_dim) + eps);
        for (u32 d = tid; d < head_dim; d += block_size())
            vec[d] = vec[d] * rms * k_norm[d];
        barrier();

        const float *r = rot + static_cast<unsigned long long>(t) * rotary_dim;
        for (u32 d = tid; d < half; d += block_size()) {
            const float s = r[d * 2], c = r[d * 2 + 1];
            const float a = vec[d], b = vec[d + half];
            dst_k[d] = f32_to_f16(a * c - b * s);
            dst_k[d + half] = f32_to_f16(b * c + a * s);
        }
        for (u32 d = rotary_dim + tid; d < head_dim; d += block_size())
            dst_k[d] = f32_to_f16(vec[d]);
    }
}

// 4-CTA split-KV FlashDecoding across `batch` independent sequences on F16 paged KV.
// Grid: [num_q, batch, 4], Block: [256, 1, 1].
// Partials layout: [batch, num_q, 4, head_dim + 2] (acc[0..head_dim], m, l).
KERNEL void paged_attn_decode_f16(const float *q, const u16 *k_arena, const u16 *v_arena,
                                  float *partials, const u32 *seq_lens,
                                  const u32 *block_tables, u32 max_blocks,
                                  u32 num_q, u32 num_kv, u32 head_dim, u32 window) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 h = block_x();
    const u32 b = block_y();
    const u32 split = block_z();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;

    const u32 total_len = seq_lens[b];
    const u32 first = (window > 0 && total_len > window) ? (total_len - window) : 0;
    const u32 span = total_len - first;
    const u32 chunk = (span + 3) >> 2;
    const u32 s_beg = first + split * chunk;
    const u32 s_end = (s_beg + chunk < total_len) ? (s_beg + chunk) : total_len;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));
    const u32 *bt = block_tables + static_cast<unsigned long long>(b) * max_blocks;

    float q_reg[8];
    float acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(b * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;

    for (u32 s = s_beg + warp; s < s_end; s += 8) {
        const unsigned long long slot =
            static_cast<unsigned long long>(bt[s >> 4]) * KV_BLOCK_TOKENS + (s & 15);
        const unsigned long long kv_off = (slot * num_kv + kv_h) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32 + lane;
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
            const u32 d = r * 32 + lane;
            if (d < head_dim) acc[r] = acc[r] * alpha + p * half_value(v_arena[kv_off + d]);
        }
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        if (d < head_dim) s_acc[warp][d] = acc[r];
    }
    barrier();

    const u32 p_stride = head_dim + 2;
    float *dst = partials + static_cast<unsigned long long>((b * num_q + h) * 4 + split) * p_stride;
    if (tid < head_dim) {
        float gm = negative_infinity();
        for (u32 w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        for (u32 w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        dst[tid] = gacc;
        if (tid == 0) {
            dst[head_dim] = gm;
            dst[head_dim + 1] = gl;
        }
    }
}

// 4-CTA split-KV FlashDecoding across `batch` independent sequences on Q8_0 paged KV.
// Grid: [num_q, batch, 4], Block: [256, 1, 1].
KERNEL void paged_attn_decode_q8(const float *q, const signed char *k_q, const u16 *k_s,
                                 const signed char *v_q, const u16 *v_s,
                                 float *partials, const u32 *seq_lens,
                                 const u32 *block_tables, u32 max_blocks,
                                 u32 num_q, u32 num_kv, u32 head_dim, u32 window) {
    SHARED float s_m[8];
    SHARED float s_l[8];
    SHARED float s_acc[8][256];

    const u32 h = block_x();
    const u32 b = block_y();
    const u32 split = block_z();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;

    const u32 total_len = seq_lens[b];
    const u32 first = (window > 0 && total_len > window) ? (total_len - window) : 0;
    const u32 span = total_len - first;
    const u32 chunk = (span + 3) >> 2;
    const u32 s_beg = first + split * chunk;
    const u32 s_end = (s_beg + chunk < total_len) ? (s_beg + chunk) : total_len;
    const u32 kv_h = h / (num_q / num_kv);
    const u32 groups = head_dim >> 5;
    const float scale = 1.0f / root(static_cast<float>(head_dim));
    const u32 *bt = block_tables + static_cast<unsigned long long>(b) * max_blocks;

    float q_reg[8];
    float acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(b * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        q_reg[r] = d < head_dim ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;

    for (u32 s = s_beg + warp; s < s_end; s += 8) {
        const unsigned long long slot =
            static_cast<unsigned long long>(bt[s >> 4]) * KV_BLOCK_TOKENS + (s & 15);
        const unsigned long long q_base = (slot * num_kv + kv_h) * head_dim;
        const unsigned long long s_base = (slot * num_kv + kv_h) * groups;
        float dot = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            if (r < groups) {
                const float ks = half_value(k_s[s_base + r]);
                const float kv = static_cast<float>(k_q[q_base + r * 32 + lane]) * ks;
                dot += q_reg[r] * kv;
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
                const float vs = half_value(v_s[s_base + r]);
                const float vv = static_cast<float>(v_q[q_base + r * 32 + lane]) * vs;
                acc[r] = acc[r] * alpha + p * vv;
            }
        }
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        if (d < head_dim) s_acc[warp][d] = acc[r];
    }
    barrier();

    const u32 p_stride = head_dim + 2;
    float *dst = partials + static_cast<unsigned long long>((b * num_q + h) * 4 + split) * p_stride;
    if (tid < head_dim) {
        float gm = negative_infinity();
        for (u32 w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > gm) gm = s_m[w];
        }
        float gl = 0.0f;
        float gacc = 0.0f;
        for (u32 w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = exponential(s_m[w] - gm);
                gl += s_l[w] * fac;
                gacc += s_acc[w][tid] * fac;
            }
        }
        dst[tid] = gacc;
        if (tid == 0) {
            dst[head_dim] = gm;
            dst[head_dim + 1] = gl;
        }
    }
}

// Merge 4 split-KV partitions per (head, seq) with optional output sigmoid gate:
// gate_mode: 0 = ungated, 1 = per-head scalar gate [batch, num_q], 2 = per-elem gate [batch, num_q, head_dim].
// Grid: [num_q, batch, 1], Block: [256, 1, 1].
KERNEL void paged_attn_decode_merge(const float *partials, const float *gate,
                                    float *out, u32 num_q, u32 head_dim, u32 gate_mode) {
    const u32 h = block_x();
    const u32 b = block_y();
    const u32 d = thread_x();
    if (d >= head_dim) return;
    const u32 p_stride = head_dim + 2;
    const float *base = partials + static_cast<unsigned long long>((b * num_q + h) * 4) * p_stride;
    float gm = negative_infinity();
    for (u32 s = 0; s < 4; ++s) {
        const float ls = base[s * p_stride + head_dim + 1];
        const float ms = base[s * p_stride + head_dim];
        if (ls > 0.0f && ms > gm) gm = ms;
    }
    float gl = 0.0f;
    float gacc = 0.0f;
    for (u32 s = 0; s < 4; ++s) {
        const float ls = base[s * p_stride + head_dim + 1];
        if (ls > 0.0f) {
            const float ms = base[s * p_stride + head_dim];
            const float fac = exponential(ms - gm);
            gl += ls * fac;
            gacc += base[s * p_stride + d] * fac;
        }
    }
    float y = gl > 0.0f ? (gacc / gl) : 0.0f;
    const unsigned long long out_off = static_cast<unsigned long long>(b * num_q + h) * head_dim;
    if (gate_mode == 1) {
        y *= sigmoid(gate[static_cast<unsigned long long>(b) * num_q + h]);
    } else if (gate_mode == 2) {
        y *= sigmoid(gate[out_off + d]);
    }
    out[out_off + d] = y;
}

// In-place NeoX (interleaved == 0) or Llama (interleaved == 1) RoPE on Q and K.
// Grid: [count * (num_q + num_kv), 1, 1], Block: [128, 1, 1].
KERNEL void rope_qk_inplace(float *q, float *k, const float *rot,
                            u32 count, u32 num_q, u32 num_kv,
                            u32 head_dim, u32 rotary_dim, u32 interleaved) {
    const u32 block = block_x();
    const u32 q_blocks = count * num_q;
    const u32 half = rotary_dim >> 1;
    u32 t;
    float *row;
    if (block < q_blocks) {
        t = block / num_q;
        const u32 h = block % num_q;
        row = q + static_cast<unsigned long long>(t * num_q + h) * head_dim;
    } else {
        const u32 b = block - q_blocks;
        t = b / num_kv;
        if (t >= count) return;
        const u32 h = b % num_kv;
        row = k + static_cast<unsigned long long>(t * num_kv + h) * head_dim;
    }
    const float *r = rot + static_cast<unsigned long long>(t) * rotary_dim;
    for (u32 d = thread_x(); d < half; d += block_size()) {
        const float s = r[2 * d];
        const float c = r[2 * d + 1];
        const u32 i0 = interleaved ? (2 * d) : d;
        const u32 i1 = interleaved ? (2 * d + 1) : (d + half);
        const float a = row[i0];
        const float b = row[i1];
        row[i0] = a * c - b * s;
        row[i1] = b * c + a * s;
    }
}
