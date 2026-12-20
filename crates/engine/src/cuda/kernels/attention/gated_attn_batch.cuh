// Batched F16-KV gated full-attention decode across C independent sequences:
// replaces C*3 per-lane kernel launches with 3 single batched launches per layer.
#pragma once
#include "attention/gated_attn.cuh"
#include "attention/gated_attn_tc.cuh"

// Batched Q/gate split + per-head RMSNorm + partial RoPE + per-lane F16 KV write.
// Grid: [count * (num_q + num_kv), 1, 1], Block: 256.
KERNEL void gated_attn_prep_qk_batch_f16(
    const float *q_and_gate, float *q_out, float *gate_out,
    const float *k_in, const float *v_in,
    const float *q_norm, const float *k_norm, const float *rot,
    const unsigned long long *k_ptrs, const unsigned long long *v_ptrs,
    const u32 *positions, u32 count, u32 num_q, u32 num_kv,
    u32 head_dim, u32 rotary_dim, float eps) {
    SHARED float reduction[256];
    SHARED float vec[256];
    const u32 tid = thread_x();
    const u32 block = block_x();
    const u32 q_blocks = count * num_q;
    const u32 half = rotary_dim / 2;

    if (block < q_blocks) {
        const u32 t = block / num_q;
        const u32 h = block % num_q;
        const u64 src_off = static_cast<u64>(t * num_q + h) * (2 * head_dim);
        const u64 dst_off = static_cast<u64>(t * num_q + h) * head_dim;
        const float *src_q = q_and_gate + src_off;
        const float *src_g = src_q + head_dim;
        float *dst_q = q_out + dst_off;
        float *dst_g = gate_out + dst_off;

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

        const float *r = rot + static_cast<u64>(t) * rotary_dim;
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
        const u32 pos = positions[t];
        const u64 src_off = static_cast<u64>(t * num_kv + h) * head_dim;
        const u64 dst_off = static_cast<u64>(pos * num_kv + h) * head_dim;
        const float *src_k = k_in + src_off;
        const float *src_v = v_in + src_off;
        u16 *dst_k = reinterpret_cast<u16 *>(k_ptrs[t]) + dst_off;
        u16 *dst_v = reinterpret_cast<u16 *>(v_ptrs[t]) + dst_off;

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

        const float *r = rot + static_cast<u64>(t) * rotary_dim;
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

// Batched 4-CTA split-KV F16 FlashDecoding across `count` sequences.
// Grid: [num_q, count, 4], Block: 256.
KERNEL void gated_attn_split_batch_f16(
    const float *q, const unsigned long long *k_ptrs, const unsigned long long *v_ptrs,
    float *scratch, const u32 *positions, u32 num_q, u32 num_kv, u32 head_dim) {
    SHARED float sh_m[8];
    SHARED float sh_l[8];
    SHARED float sh_o[8][256];

    const u32 h = block_x();
    const u32 t = block_y();
    const u32 split = block_z();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 pos = positions[t];
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));
    const u32 d0 = lane * 8;
    const bool active_lane = d0 < head_dim;
    const u16 *k_cache = reinterpret_cast<const u16 *>(k_ptrs[t]);
    const u16 *v_cache = reinterpret_cast<const u16 *>(v_ptrs[t]);

    float q_reg[8] = {};
    float acc[8] = {};
    const u64 q_off = static_cast<u64>(t * num_q + h) * head_dim;
    if (active_lane) {
        const F32x4 q0 = *reinterpret_cast<const F32x4 *>(q + q_off + d0);
        const F32x4 q1 = *reinterpret_cast<const F32x4 *>(q + q_off + d0 + 4);
        q_reg[0] = q0[0]; q_reg[1] = q0[1]; q_reg[2] = q0[2]; q_reg[3] = q0[3];
        q_reg[4] = q1[0]; q_reg[5] = q1[1]; q_reg[6] = q1[2]; q_reg[7] = q1[3];
    }

    float m = negative_infinity();
    float l = 0.0f;

    for (u32 s = split * 8 + warp; s <= pos; s += 32) {
        float dot = 0.0f;
        const u64 kv_off = static_cast<u64>(s * num_kv + kv_h) * head_dim + d0;
        if (active_lane) {
            u32 kw[4];
            int8_load4(reinterpret_cast<const u8 *>(k_cache + kv_off), kw);
            dot += q_reg[0] * half_value(static_cast<u16>(kw[0] & 0xffffu))
                 + q_reg[1] * half_value(static_cast<u16>(kw[0] >> 16))
                 + q_reg[2] * half_value(static_cast<u16>(kw[1] & 0xffffu))
                 + q_reg[3] * half_value(static_cast<u16>(kw[1] >> 16))
                 + q_reg[4] * half_value(static_cast<u16>(kw[2] & 0xffffu))
                 + q_reg[5] * half_value(static_cast<u16>(kw[2] >> 16))
                 + q_reg[6] * half_value(static_cast<u16>(kw[3] & 0xffffu))
                 + q_reg[7] * half_value(static_cast<u16>(kw[3] >> 16));
        }
        dot = warp_sum(dot) * scale;
        const float m_new = dot > m ? dot : m;
        const float alpha = (m > -1.0e30f) ? exponential(m - m_new) : 0.0f;
        const float p = exponential(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        if (active_lane) {
            u32 vw[4];
            int8_load4(reinterpret_cast<const u8 *>(v_cache + kv_off), vw);
            acc[0] = acc[0] * alpha + p * half_value(static_cast<u16>(vw[0] & 0xffffu));
            acc[1] = acc[1] * alpha + p * half_value(static_cast<u16>(vw[0] >> 16));
            acc[2] = acc[2] * alpha + p * half_value(static_cast<u16>(vw[1] & 0xffffu));
            acc[3] = acc[3] * alpha + p * half_value(static_cast<u16>(vw[1] >> 16));
            acc[4] = acc[4] * alpha + p * half_value(static_cast<u16>(vw[2] & 0xffffu));
            acc[5] = acc[5] * alpha + p * half_value(static_cast<u16>(vw[2] >> 16));
            acc[6] = acc[6] * alpha + p * half_value(static_cast<u16>(vw[3] & 0xffffu));
            acc[7] = acc[7] * alpha + p * half_value(static_cast<u16>(vw[3] >> 16));
        }
    }

    if (lane == 0) {
        sh_m[warp] = m;
        sh_l[warp] = l;
    }
    if (active_lane) {
        #pragma unroll
        for (u32 i = 0; i < 8; ++i) sh_o[warp][d0 + i] = acc[i];
    }
    barrier();

    float *dst = scratch + static_cast<u64>((t * num_q + h) * 4 + split) * (head_dim + 2);
    if (tid < head_dim) {
        float g_max = negative_infinity();
        #pragma unroll
        for (u32 w = 0; w < 8; ++w) {
            if (sh_l[w] > 0.0f && sh_m[w] > g_max) g_max = sh_m[w];
        }
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (u32 w = 0; w < 8; ++w) {
            if (sh_l[w] > 0.0f) {
                const float scale_w = exponential(sh_m[w] - g_max);
                num += sh_o[w][tid] * scale_w;
                den += sh_l[w] * scale_w;
            }
        }
        if (tid == 0) {
            dst[0] = g_max;
            dst[1] = den;
        }
        dst[2 + tid] = num;
    }
}

// Batched merge of 4 split-KV partials + sigmoid(gate) across `count` sequences.
// Grid: [num_q, count, 1], Block: 256.
KERNEL void gated_attn_merge_batch_f16(const float *scratch, const float *gate,
                                       float *out, u32 num_q, u32 head_dim) {
    const u32 h = block_x();
    const u32 t = block_y();
    const u32 d = thread_x();
    if (d >= head_dim) return;
    const u32 stride = head_dim + 2;
    const float *base = scratch + static_cast<u64>((t * num_q + h) * 4) * stride;

    float g_max = negative_infinity();
    #pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        const float ls = base[s * stride + 1];
        const float ms = base[s * stride];
        if (ls > 0.0f && ms > g_max) g_max = ms;
    }
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        const float ls = base[s * stride + 1];
        if (ls > 0.0f) {
            const float w = exponential(base[s * stride] - g_max);
            num += base[s * stride + 2 + d] * w;
            den += ls * w;
        }
    }
    const u64 off = static_cast<u64>(t * num_q + h) * head_dim + d;
    out[off] = (num / den) * sigmoid(gate[off]);
}
