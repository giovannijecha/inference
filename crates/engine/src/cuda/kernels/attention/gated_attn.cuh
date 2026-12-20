// Gated full attention with per-head RMSNorm, partial RoPE, and output sigmoid gate.
#pragma once
#include "common/common.cuh"

// Split q_gate ([count, num_q * 2 * head_dim]) into (q_out, gate_out), apply
// per-head RMSNorm and partial RoPE (first rotary_dim elements) to Q and K,
// and commit normalized/rotated K plus raw V into the F32 layer KV cache.
KERNEL void gated_attn_prepare_qk(const float *q_gate, float *q_out, float *gate_out,
                                  const float *k_in, const float *v_in,
                                  const float *q_norm, const float *k_norm,
                                  const float *rot, float *k_cache, float *v_cache,
                                  const u32 *cursor, u32 count, u32 num_q, u32 num_kv,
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
            const float s = r[d * 2];
            const float c = r[d * 2 + 1];
            const float a = vec[d];
            const float b = vec[d + half];
            dst_q[d] = a * c - b * s;
            dst_q[d + half] = b * c + a * s;
        }
        for (u32 d = rotary_dim + tid; d < head_dim; d += block_size())
            dst_q[d] = vec[d];
    } else {
        const u32 kv_block = block - q_blocks;
        const u32 t = kv_block / num_kv;
        const u32 h = kv_block % num_kv;
        const u32 pos = cursor[0] + t;
        const unsigned long long src_off = static_cast<unsigned long long>(t * num_kv + h) * head_dim;
        const unsigned long long dst_off = static_cast<unsigned long long>(pos * num_kv + h) * head_dim;
        const float *src_k = k_in + src_off;
        const float *src_v = v_in + src_off;
        float *dst_k = k_cache + dst_off;
        float *dst_v = v_cache + dst_off;

        float sq = 0.0f;
        for (u32 d = tid; d < head_dim; d += block_size()) {
            const float v = src_k[d];
            vec[d] = v;
            sq += v * v;
            dst_v[d] = src_v[d];
        }
        const float rms = 1.0f / root(reduce_sum(sq, reduction) / static_cast<float>(head_dim) + eps);
        for (u32 d = tid; d < head_dim; d += block_size())
            vec[d] = vec[d] * rms * k_norm[d];
        barrier();

        const float *r = rot + static_cast<unsigned long long>(t) * rotary_dim;
        for (u32 d = tid; d < half; d += block_size()) {
            const float s = r[d * 2];
            const float c = r[d * 2 + 1];
            const float a = vec[d];
            const float b = vec[d + half];
            dst_k[d] = a * c - b * s;
            dst_k[d + half] = b * c + a * s;
        }
        for (u32 d = rotary_dim + tid; d < head_dim; d += block_size())
            dst_k[d] = vec[d];
    }
}

// Causal F32 GQA with output sigmoid gate for head_dim <= 256.
// Grid: [num_q, count, 1], Block: [256, 1, 1].
KERNEL void gated_attn_f32(const float *q, const float *gate,
                           const float *k_cache, const float *v_cache,
                           float *out, const u32 *cursor,
                           u32 num_q, u32 num_kv, u32 head_dim) {
    SHARED float reduction[32];
    const u32 h = block_x();
    const u32 t = block_y();
    const u32 d = thread_x();
    const u32 pos = cursor[0] + t;
    const u32 kv_h = h / (num_q / num_kv);
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    const float q_val = d < head_dim ? q[q_off + d] : 0.0f;
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    float acc = 0.0f;
    float m = negative_infinity();
    float l = 0.0f;

    for (u32 s = 0; s <= pos; ++s) {
        const unsigned long long kv_off = static_cast<unsigned long long>(s * num_kv + kv_h) * head_dim;
        const float prod = d < head_dim ? (q_val * k_cache[kv_off + d]) : 0.0f;
        const float dot = reduce_sum(prod, reduction);
        const float score = dot * scale;
        const float m_new = score > m ? score : m;
        const float alpha = s == 0 ? 0.0f : exponential(m - m_new);
        const float p = exponential(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d < head_dim) {
            acc = acc * alpha + p * v_cache[kv_off + d];
        }
    }
    if (d < head_dim) {
        const float g = gate[q_off + d];
        out[q_off + d] = (acc / l) * sigmoid(g);
    }
}

// Prepare Q/gate (F32) and commit RMSNorm+RoPE K and raw V into F16 KV cache.
KERNEL void gated_attn_prepare_qk_f16(const float *q_gate, float *q_out, float *gate_out,
                                      const float *k_in, const float *v_in,
                                      const float *q_norm, const float *k_norm,
                                      const float *rot, u16 *k_cache, u16 *v_cache,
                                      const u32 *cursor, u32 count, u32 num_q, u32 num_kv,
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
        const u32 pos = cursor[0] + t;
        const unsigned long long src_off = static_cast<unsigned long long>(t * num_kv + h) * head_dim;
        const unsigned long long dst_off = static_cast<unsigned long long>(pos * num_kv + h) * head_dim;
        const float *src_k = k_in + src_off;
        const float *src_v = v_in + src_off;
        u16 *dst_k = k_cache + dst_off;
        u16 *dst_v = v_cache + dst_off;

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

// FlashAttention-2 style 8-warp F16-KV attention fallback for small counts (2..7)
// or non-16-aligned head dimensions.
// Grid: [num_q, ceil(count/8), 1], Block: [256, 1, 1].
KERNEL void gated_attn_f16_tiled(const float *q, const float *gate,
                                 const u16 *k_cache, const u16 *v_cache,
                                 float *out, const u32 *cursor,
                                 u32 count, u32 num_q, u32 num_kv, u32 head_dim) {
    static constexpr u32 KV_TILE = 32;
    SHARED u16 sh_k[KV_TILE][256];
    SHARED u16 sh_v[KV_TILE][256];

    const u32 h = block_x();
    const u32 t_base = block_y() * 8;
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 t = t_base + warp;
    const bool valid_q = t < count;
    const u32 pos = cursor[0] + t;
    const u32 max_pos = cursor[0] + (t_base + 7 < count ? t_base + 7 : count - 1);
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        q_reg[r] = (valid_q && d < head_dim)
            ? q[static_cast<unsigned long long>(t * num_q + h) * head_dim + d]
            : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;
    const u32 pairs = head_dim >> 1;

    for (u32 s0 = 0; s0 <= max_pos; s0 += KV_TILE) {
        const u32 tile_len = (max_pos + 1 - s0) < KV_TILE ? (max_pos + 1 - s0) : KV_TILE;
        for (u32 idx = tid; idx < tile_len * pairs; idx += 256) {
            const u32 st = idx / pairs;
            const u32 p = idx % pairs;
            const unsigned long long kv_off =
                static_cast<unsigned long long>((s0 + st) * num_kv + kv_h) * pairs + p;
            reinterpret_cast<u32 *>(sh_k[st])[p] = reinterpret_cast<const u32 *>(k_cache)[kv_off];
            reinterpret_cast<u32 *>(sh_v[st])[p] = reinterpret_cast<const u32 *>(v_cache)[kv_off];
        }
        barrier();

        if (valid_q && s0 <= pos) {
            const u32 local_end = (pos + 1 - s0) < tile_len ? (pos + 1 - s0) : tile_len;
            for (u32 st = 0; st < local_end; ++st) {
                float dot = 0.0f;
                #pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) dot += q_reg[r] * half_value(sh_k[st][d]);
                }
                dot = warp_sum(dot) * scale;
                const float m_new = dot > m ? dot : m;
                const float alpha = (s0 == 0 && st == 0) ? 0.0f : exponential(m - m_new);
                const float p = exponential(dot - m_new);
                l = l * alpha + p;
                m = m_new;
                #pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) acc[r] = acc[r] * alpha + p * half_value(sh_v[st][d]);
                }
            }
        }
        barrier();
    }

    if (valid_q) {
        const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
        const float inv_l = 1.0f / l;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32 + lane;
            if (d < head_dim) {
                const float g = gate[q_off + d];
                out[q_off + d] = acc[r] * inv_l * sigmoid(g);
            }
        }
    }
}
