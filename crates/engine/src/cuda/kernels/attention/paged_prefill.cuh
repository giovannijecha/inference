// In-place paged FlashAttention prefill over F16, Q8_0, and Q4_0 B=16 blocks.
#pragma once
#include "attention/kv_q4.cuh"

// Grid: [num_q, ceil(count / 8), 1], Block: [256, 1, 1].
KERNEL void paged_attn_prefill_f16(const float *q, const float *gate,
                                   const u16 *k_arena, const u16 *v_arena,
                                   float *out, const u32 *block_table,
                                   u32 start_pos, u32 count,
                                   u32 num_q, u32 num_kv, u32 head_dim,
                                   u32 window, u32 gate_mode) {
    static constexpr u32 KV_TILE = 16;
    SHARED u16 sh_k[KV_TILE][256];
    SHARED u16 sh_v[KV_TILE][256];

    const u32 h = block_x();
    const u32 t_base = block_y() * 8;
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 t = t_base + warp;
    const bool valid_q = t < count;
    const u32 pos = start_pos + t;
    const u32 max_pos = start_pos + (t_base + 7 < count ? t_base + 7 : count - 1);
    const u32 min_pos = start_pos + t_base;
    const u32 s_start = (window > 0 && min_pos + 1 > window) ? (min_pos + 1 - window) : 0;
    const u32 first_block = s_start >> 4;
    const u32 last_block = max_pos >> 4;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    float q_reg[8];
    float acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        q_reg[r] = (valid_q && d < head_dim) ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;
    const u32 pairs = head_dim >> 1;

    for (u32 lb = first_block; lb <= last_block; ++lb) {
        const u32 phys = block_table[lb];
        const u32 s0 = lb * KV_BLOCK_TOKENS;
        const u32 tile_len = (max_pos + 1 - s0) < KV_BLOCK_TOKENS ? (max_pos + 1 - s0) : KV_BLOCK_TOKENS;
        const unsigned long long blk_base = static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS;
        for (u32 idx = tid; idx < tile_len * pairs; idx += 256) {
            const u32 st = idx / pairs;
            const u32 p = idx % pairs;
            const unsigned long long kv_off = ((blk_base + st) * num_kv + kv_h) * pairs + p;
            reinterpret_cast<u32 *>(sh_k[st])[p] = reinterpret_cast<const u32 *>(k_arena)[kv_off];
            reinterpret_cast<u32 *>(sh_v[st])[p] = reinterpret_cast<const u32 *>(v_arena)[kv_off];
        }
        barrier();

        if (valid_q && s0 <= pos) {
            const u32 q_first = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
            const u32 local_beg = q_first > s0 ? (q_first - s0) : 0;
            const u32 local_end = (pos + 1 - s0) < tile_len ? (pos + 1 - s0) : tile_len;
            for (u32 st = local_beg; st < local_end; ++st) {
                float dot = 0.0f;
                #pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) dot += q_reg[r] * half_value(sh_k[st][d]);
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
                    if (d < head_dim) acc[r] = acc[r] * alpha + p * half_value(sh_v[st][d]);
                }
            }
        }
        barrier();
    }

    if (valid_q) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        const float head_g = gate_mode == 1
            ? sigmoid(gate[static_cast<unsigned long long>(t) * num_q + h])
            : 1.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32 + lane;
            if (d < head_dim) {
                float y = acc[r] * inv_l;
                if (gate_mode == 1) y *= head_g;
                else if (gate_mode == 2) y *= sigmoid(gate[q_off + d]);
                out[q_off + d] = y;
            }
        }
    }
}

// In-place paged FlashAttention prefill over Q8_0 B=16 blocks.
// Grid: [num_q, ceil(count / 8), 1], Block: [256, 1, 1].
KERNEL void paged_attn_prefill_q8(const float *q, const float *gate,
                                  const signed char *k_q, const u16 *k_s,
                                  const signed char *v_q, const u16 *v_s,
                                  float *out, const u32 *block_table,
                                  u32 start_pos, u32 count,
                                  u32 num_q, u32 num_kv, u32 head_dim,
                                  u32 window, u32 gate_mode) {
    static constexpr u32 KV_TILE = 16;
    SHARED signed char sh_kq[KV_TILE][256];
    SHARED signed char sh_vq[KV_TILE][256];
    SHARED u16 sh_ks[KV_TILE][8];
    SHARED u16 sh_vs[KV_TILE][8];

    const u32 h = block_x();
    const u32 t_base = block_y() * 8;
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 t = t_base + warp;
    const bool valid_q = t < count;
    const u32 pos = start_pos + t;
    const u32 max_pos = start_pos + (t_base + 7 < count ? t_base + 7 : count - 1);
    const u32 min_pos = start_pos + t_base;
    const u32 s_start = (window > 0 && min_pos + 1 > window) ? (min_pos + 1 - window) : 0;
    const u32 first_block = s_start >> 4;
    const u32 last_block = max_pos >> 4;
    const u32 kv_h = h / (num_q / num_kv);
    const u32 groups = head_dim >> 5;
    const u32 words = head_dim >> 2;
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    float q_reg[8];
    float acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        q_reg[r] = (valid_q && d < head_dim) ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;

    for (u32 lb = first_block; lb <= last_block; ++lb) {
        const u32 phys = block_table[lb];
        const u32 s0 = lb * KV_BLOCK_TOKENS;
        const u32 tile_len = (max_pos + 1 - s0) < KV_BLOCK_TOKENS ? (max_pos + 1 - s0) : KV_BLOCK_TOKENS;
        const unsigned long long blk_base = static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS;
        for (u32 idx = tid; idx < tile_len * words; idx += 256) {
            const u32 st = idx / words;
            const u32 w = idx % words;
            const unsigned long long q_src = ((blk_base + st) * num_kv + kv_h) * words + w;
            reinterpret_cast<u32 *>(sh_kq[st])[w] = reinterpret_cast<const u32 *>(k_q)[q_src];
            reinterpret_cast<u32 *>(sh_vq[st])[w] = reinterpret_cast<const u32 *>(v_q)[q_src];
        }
        for (u32 idx = tid; idx < tile_len * groups; idx += 256) {
            const u32 st = idx / groups;
            const u32 g = idx % groups;
            const unsigned long long s_src = ((blk_base + st) * num_kv + kv_h) * groups + g;
            sh_ks[st][g] = k_s[s_src];
            sh_vs[st][g] = v_s[s_src];
        }
        barrier();

        if (valid_q && s0 <= pos) {
            const u32 q_first = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
            const u32 local_beg = q_first > s0 ? (q_first - s0) : 0;
            const u32 local_end = (pos + 1 - s0) < tile_len ? (pos + 1 - s0) : tile_len;
            for (u32 st = local_beg; st < local_end; ++st) {
                float dot = 0.0f;
                #pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) {
                        dot += q_reg[r] * (static_cast<float>(sh_kq[st][d]) * half_value(sh_ks[st][r]));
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
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) {
                        const float vv = static_cast<float>(sh_vq[st][d]) * half_value(sh_vs[st][r]);
                        acc[r] = acc[r] * alpha + p * vv;
                    }
                }
            }
        }
        barrier();
    }

    if (valid_q) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        const float head_g = gate_mode == 1
            ? sigmoid(gate[static_cast<unsigned long long>(t) * num_q + h])
            : 1.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32 + lane;
            if (d < head_dim) {
                float y = acc[r] * inv_l;
                if (gate_mode == 1) y *= head_g;
                else if (gate_mode == 2) y *= sigmoid(gate[q_off + d]);
                out[q_off + d] = y;
            }
        }
    }
}

// In-place paged FlashAttention prefill over Q4_0 B=16 blocks.
// Grid: [num_q, ceil(count / 8), 1], Block: [256, 1, 1].
KERNEL void paged_attn_prefill_q4(const float *q, const float *gate,
                                  const u8 *k_q, const u16 *k_s,
                                  const u8 *v_q, const u16 *v_s,
                                  float *out, const u32 *block_table,
                                  u32 start_pos, u32 count,
                                  u32 num_q, u32 num_kv, u32 head_dim,
                                  u32 window, u32 gate_mode) {
    static constexpr u32 KV_TILE = 16;
    SHARED u8 sh_kq[KV_TILE][128];
    SHARED u8 sh_vq[KV_TILE][128];
    SHARED u16 sh_ks[KV_TILE][8];
    SHARED u16 sh_vs[KV_TILE][8];

    const u32 h = block_x();
    const u32 t_base = block_y() * 8;
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 t = t_base + warp;
    const bool valid_q = t < count;
    const u32 pos = start_pos + t;
    const u32 max_pos = start_pos + (t_base + 7 < count ? t_base + 7 : count - 1);
    const u32 min_pos = start_pos + t_base;
    const u32 s_start = (window > 0 && min_pos + 1 > window) ? (min_pos + 1 - window) : 0;
    const u32 first_block = s_start >> 4;
    const u32 last_block = max_pos >> 4;
    const u32 kv_h = h / (num_q / num_kv);
    const u32 groups = head_dim >> 5;
    const u32 words = head_dim >> 3; // (head_dim / 2) bytes / 4 bytes per u32
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    float q_reg[8];
    float acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        q_reg[r] = (valid_q && d < head_dim) ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;

    for (u32 lb = first_block; lb <= last_block; ++lb) {
        const u32 phys = block_table[lb];
        const u32 s0 = lb * KV_BLOCK_TOKENS;
        const u32 tile_len = (max_pos + 1 - s0) < KV_BLOCK_TOKENS ? (max_pos + 1 - s0) : KV_BLOCK_TOKENS;
        const unsigned long long blk_base = static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS;
        for (u32 idx = tid; idx < tile_len * words; idx += 256) {
            const u32 st = idx / words;
            const u32 w = idx % words;
            const unsigned long long q_src = ((blk_base + st) * num_kv + kv_h) * words + w;
            reinterpret_cast<u32 *>(sh_kq[st])[w] = reinterpret_cast<const u32 *>(k_q)[q_src];
            reinterpret_cast<u32 *>(sh_vq[st])[w] = reinterpret_cast<const u32 *>(v_q)[q_src];
        }
        for (u32 idx = tid; idx < tile_len * groups; idx += 256) {
            const u32 st = idx / groups;
            const u32 g = idx % groups;
            const unsigned long long s_src = ((blk_base + st) * num_kv + kv_h) * groups + g;
            sh_ks[st][g] = k_s[s_src];
            sh_vs[st][g] = v_s[s_src];
        }
        barrier();

        if (valid_q && s0 <= pos) {
            const u32 q_first = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
            const u32 local_beg = q_first > s0 ? (q_first - s0) : 0;
            const u32 local_end = (pos + 1 - s0) < tile_len ? (pos + 1 - s0) : tile_len;
            for (u32 st = local_beg; st < local_end; ++st) {
                float dot = 0.0f;
                #pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) {
                        dot += q_reg[r] * dequant_q4_lane(&sh_kq[st][r * 16], sh_ks[st][r], lane);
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
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) {
                        const float vv = dequant_q4_lane(&sh_vq[st][r * 16], sh_vs[st][r], lane);
                        acc[r] = acc[r] * alpha + p * vv;
                    }
                }
            }
        }
        barrier();
    }

    if (valid_q) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        const float head_g = gate_mode == 1
            ? sigmoid(gate[static_cast<unsigned long long>(t) * num_q + h])
            : 1.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32 + lane;
            if (d < head_dim) {
                float y = acc[r] * inv_l;
                if (gate_mode == 1) y *= head_g;
                else if (gate_mode == 2) y *= sigmoid(gate[q_off + d]);
                out[q_off + d] = y;
            }
        }
    }
}

// Strict exact-F32 in-place paged causal prefill over B=16 F32 KV blocks.
// Grid: [num_q, ceil(count / 8), 1], Block: [256, 1, 1].
KERNEL void paged_attn_prefill_f32(const float *q, const float *gate,
                                   const float *k_arena, const float *v_arena,
                                   float *out, const u32 *block_table,
                                   u32 start_pos, u32 count,
                                   u32 num_q, u32 num_kv, u32 head_dim,
                                   u32 window, u32 gate_mode) {
    static constexpr u32 KV_TILE = 16;
    SHARED float sh_k[KV_TILE][256];
    SHARED float sh_v[KV_TILE][256];

    const u32 h = block_x();
    const u32 t_base = block_y() * 8;
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 t = t_base + warp;
    const bool valid_q = t < count;
    const u32 pos = start_pos + t;
    const u32 max_pos = start_pos + (t_base + 7 < count ? t_base + 7 : count - 1);
    const u32 min_pos = start_pos + t_base;
    const u32 s_start = (window > 0 && min_pos + 1 > window) ? (min_pos + 1 - window) : 0;
    const u32 first_block = s_start >> 4;
    const u32 last_block = max_pos >> 4;
    const u32 kv_h = h / (num_q / num_kv);
    const float scale = 1.0f / root(static_cast<float>(head_dim));

    float q_reg[8];
    float acc[8];
    const unsigned long long q_off = static_cast<unsigned long long>(t * num_q + h) * head_dim;
    #pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        const u32 d = r * 32 + lane;
        q_reg[r] = (valid_q && d < head_dim) ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = negative_infinity();
    float l = 0.0f;

    for (u32 lb = first_block; lb <= last_block; ++lb) {
        const u32 phys = block_table[lb];
        const u32 s0 = lb * KV_BLOCK_TOKENS;
        const u32 tile_len = (max_pos + 1 - s0) < KV_BLOCK_TOKENS ? (max_pos + 1 - s0) : KV_BLOCK_TOKENS;
        const unsigned long long blk_base = static_cast<unsigned long long>(phys) * KV_BLOCK_TOKENS;
        for (u32 idx = tid; idx < tile_len * head_dim; idx += 256) {
            const u32 st = idx / head_dim;
            const u32 d = idx % head_dim;
            const unsigned long long kv_off = ((blk_base + st) * num_kv + kv_h) * head_dim + d;
            sh_k[st][d] = k_arena[kv_off];
            sh_v[st][d] = v_arena[kv_off];
        }
        barrier();

        if (valid_q && s0 <= pos) {
            const u32 q_first = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
            const u32 local_beg = q_first > s0 ? (q_first - s0) : 0;
            const u32 local_end = (pos + 1 - s0) < tile_len ? (pos + 1 - s0) : tile_len;
            for (u32 st = local_beg; st < local_end; ++st) {
                float dot = 0.0f;
                #pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const u32 d = r * 32 + lane;
                    if (d < head_dim) dot += q_reg[r] * sh_k[st][d];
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
                    if (d < head_dim) acc[r] = acc[r] * alpha + p * sh_v[st][d];
                }
            }
        }
        barrier();
    }

    if (valid_q) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        const float head_g = gate_mode == 1
            ? sigmoid(gate[static_cast<unsigned long long>(t) * num_q + h])
            : 1.0f;
        #pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const u32 d = r * 32 + lane;
            if (d < head_dim) {
                float y = acc[r] * inv_l;
                if (gate_mode == 1) y *= head_g;
                else if (gate_mode == 2) y *= sigmoid(gate[q_off + d]);
                out[q_off + d] = y;
            }
        }
    }
}
