// Block-paged KV (B = 16) kernels for F32 (strict) and Q4_0 (ultra-long context).
#pragma once
#include "attention/paged_attn.cuh"

// Write `count` K and V rows into the F32 paged KV arena.
// Grid: [count * num_kv, 1, 1], Block: [256, 1, 1].
KERNEL void paged_kv_write_f32(const float *k_in, const float *v_in,
                               float *k_arena, float *v_arena,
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
        k_arena[dst + d] = k_in[src + d];
        v_arena[dst + d] = v_in[src + d];
    }
}

// 4-CTA split-KV FlashDecoding across `batch` independent sequences on F32 paged KV.
// Grid: [num_q, batch, 4], Block: [256, 1, 1].
KERNEL void paged_attn_decode_f32(const float *q, const float *k_arena, const float *v_arena,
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
            const u32 d = r * 32 + lane;
            if (d < head_dim) acc[r] = acc[r] * alpha + p * v_arena[kv_off + d];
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

// Quantize one 32-element group into GGML-compatible Q4_0:
// 16 packed nibble bytes (lo = lane, hi = lane + 16) + 1 f16 scale.
DEVICE void quantize_q4_group(const float *src, u8 *dst_q, u16 *dst_s, u32 lane) {
    const float v = src[lane];
    float max_val = v;
    float max_abs = v < 0.0f ? -v : v;
    #pragma unroll
    for (u32 off = 16; off > 0; off >>= 1) {
        const float o_val = shuffle_xor(max_val, off);
        const float o_abs = o_val < 0.0f ? -o_val : o_val;
        if (o_abs > max_abs || (o_abs == max_abs && o_val > max_val)) {
            max_abs = o_abs;
            max_val = o_val;
        }
    }
    const float d = max_val * (-0.125f);
    const float id = d != 0.0f ? (1.0f / d) : 0.0f;
    float qf = v * id + 8.5f;
    if (qf < 0.0f) qf = 0.0f;
    if (qf > 15.0f) qf = 15.0f;
    const u32 q = static_cast<u32>(static_cast<int>(qf));
    u32 hi_q;
    asm("shfl.sync.bfly.b32 %0, %1, 16, 31, -1;" : "=r"(hi_q) : "r"(q));
    if (lane < 16) {
        dst_q[lane] = static_cast<u8>((q & 0x0fu) | ((hi_q & 0x0fu) << 4));
    }
    if (lane == 0) {
        *dst_s = f32_to_f16(d);
    }
}

// Write `count` K and V rows into the Q4_0 paged KV arena (head_dim % 32 == 0).
// Grid: [count * num_kv, 1, 1], Block: [256, 1, 1] (up to 8 warps = 256 dims).
KERNEL void paged_kv_write_q4(const float *k_in, const float *v_in,
                              u8 *k_q, u16 *k_s, u8 *v_q, u16 *v_s,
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
    const unsigned long long q_dst = (slot * num_kv + h) * (head_dim >> 1)
                                     + static_cast<unsigned long long>(warp) * 16;
    const unsigned long long s_dst = (slot * num_kv + h) * groups + warp;
    quantize_q4_group(k_in + src, k_q + q_dst, k_s + s_dst, lane);
    quantize_q4_group(v_in + src, v_q + q_dst, v_s + s_dst, lane);
}

// Dequantize element `lane` (0..31) of one 32-element Q4_0 group (16 packed bytes + f16 scale).
DEVICE float dequant_q4_lane(const u8 *q_ptr, u16 scale_bits, u32 lane) {
    const u8 byte = q_ptr[lane & 15u];
    const int nib = static_cast<int>((lane < 16u) ? (byte & 0x0fu) : (byte >> 4));
    return static_cast<float>(nib - 8) * half_value(scale_bits);
}

// 4-CTA split-KV FlashDecoding across `batch` independent sequences on Q4_0 paged KV.
// Grid: [num_q, batch, 4], Block: [256, 1, 1].
KERNEL void paged_attn_decode_q4(const float *q, const u8 *k_q, const u16 *k_s,
                                 const u8 *v_q, const u16 *v_s,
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
    const u32 half_hd = head_dim >> 1;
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
        const unsigned long long q_base = (slot * num_kv + kv_h) * half_hd;
        const unsigned long long s_base = (slot * num_kv + kv_h) * groups;
        float dot = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            if (r < groups) {
                dot += q_reg[r] * dequant_q4_lane(k_q + q_base + r * 16, k_s[s_base + r], lane);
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
                    + p * dequant_q4_lane(v_q + q_base + r * 16, v_s[s_base + r], lane);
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
