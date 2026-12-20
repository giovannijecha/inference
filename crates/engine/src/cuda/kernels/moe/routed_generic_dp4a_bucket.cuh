// Generic expert-bucketed batched dp4a routed MoE kernels (1..=4 routes/group).
// Reads and decodes each quantized weight row ONCE per unique expert across all
// M in {1, 2, 3, 4} tokens sharing that expert, staying 100% bit-identical to
// single-route `raw_row_dot_dp4a` across IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q4_K,
// and Q8_0 (used for speculative K+1 verify and small-batch MoE decode).
#pragma once
#include "moe/routed_generic.cuh"

template<int M>
DEVICE __attribute__((always_inline)) void iq3_xxs_row_dot_dp4a_m(
    const u8 *row_ptr, const u8 * const *ad, const float * const *asc,
    const u32 *grid, u32 columns, u32 lane, float out[M]) {
    const u32 sbs = columns / 256u;
    const u32 group = lane >> 2;
    const u32 l = lane & 3u;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.0f;
    for (u32 sb = 0u; sb < sbs; ++sb) {
        const u8 *blk = row_ptr + static_cast<u64>(sb) * 98u;
        const u32 aux = encoded_u32(blk + 66u + group * 4u);
        const u8 signs = iq3xxs_sign_mask_dev(static_cast<u8>((aux >> (7u * l)) & 0x7fu));
        const u32 g0 = grid[blk[2u + group * 8u + 2u * l]];
        const u32 g1 = grid[blk[2u + group * 8u + 2u * l + 1u]];
        const u32 w0 = apply_4_signs_u8_to_s8(g0, signs & 0xfu);
        const u32 w1 = apply_4_signs_u8_to_s8(g1, signs >> 4);
        const float scale = half_value(encoded_u16(blk))
            * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const u32 b = sb * 8u + group;
        const u32 x_off = b * 32u + l * 8u;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 x0 = *reinterpret_cast<const u32 *>(ad[j] + x_off);
            const u32 x1 = *reinterpret_cast<const u32 *>(ad[j] + x_off + 4u);
            const int dot = dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0));
            acc[j] += static_cast<float>(dot) * (scale * asc[j][b]);
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) out[j] = warp_sum(acc[j]);
}

template<int M>
DEVICE __attribute__((always_inline)) void iq3_s_row_dot_dp4a_m(
    const u8 *row_ptr, const u8 * const *ad, const float * const *asc,
    const u32 *grid, u32 columns, u32 lane, float out[M]) {
    const u32 sbs = columns / 256u;
    const u32 group = lane >> 2;
    const u32 l = lane & 3u;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.0f;
    for (u32 sb = 0u; sb < sbs; ++sb) {
        const u8 *blk = row_ptr + static_cast<u64>(sb) * 110u;
        const u8 qh = blk[66u + group];
        const u32 i0 = static_cast<u32>(blk[2u + group * 8u + 2u * l])
            | ((static_cast<u32>((qh >> (2u * l)) & 1u)) << 8);
        const u32 i1 = static_cast<u32>(blk[2u + group * 8u + 2u * l + 1u])
            | ((static_cast<u32>((qh >> (2u * l + 1u)) & 1u)) << 8);
        const u8 signs = blk[74u + group * 4u + l];
        const u32 w0 = apply_4_signs_u8_to_s8(grid[i0], signs & 0xfu);
        const u32 w1 = apply_4_signs_u8_to_s8(grid[i1], signs >> 4);
        const u32 nibble = (blk[106u + (group >> 1)] >> (4u * (group & 1u))) & 15u;
        const float scale = half_value(encoded_u16(blk)) * static_cast<float>(1u + 2u * nibble);
        const u32 b = sb * 8u + group;
        const u32 x_off = b * 32u + l * 8u;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 x0 = *reinterpret_cast<const u32 *>(ad[j] + x_off);
            const u32 x1 = *reinterpret_cast<const u32 *>(ad[j] + x_off + 4u);
            const int dot = dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0));
            acc[j] += static_cast<float>(dot) * (scale * asc[j][b]);
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) out[j] = warp_sum(acc[j]);
}

template<int M>
DEVICE __attribute__((always_inline)) void iq4_xs_row_dot_dp4a_m(
    const u8 *row_ptr, const u8 * const *ad, const float * const *asc,
    u32 columns, u32 lane, float out[M]) {
    const u32 sbs = columns / 256u;
    const u32 sub = lane >> 2;
    const u32 part = lane & 3u;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.0f;
    for (u32 sb = 0u; sb < sbs; ++sb) {
        const u8 *blk = row_ptr + static_cast<u64>(sb) * 136u;
        const u32 q4 = *reinterpret_cast<const u32 *>(blk + 8u + sub * 16u + part * 4u);
        const u32 w_lo = pack_4xi8_from_lut(q4 & 0x0f0f0f0fu);
        const u32 w_hi = pack_4xi8_from_lut((q4 >> 4) & 0x0f0f0f0fu);
        const u32 low = (blk[4u + (sub >> 1)] >> (4u * (sub & 1u))) & 15u;
        const u32 high = (encoded_u16(blk + 2u) >> (2u * sub)) & 3u;
        const float scale = half_value(encoded_u16(blk))
            * static_cast<float>(static_cast<int>(low | (high << 4)) - 32);
        const u32 b = sb * 8u + sub;
        const u32 x_off = b * 32u + part * 4u;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 x_lo = *reinterpret_cast<const u32 *>(ad[j] + x_off);
            const u32 x_hi = *reinterpret_cast<const u32 *>(ad[j] + x_off + 16u);
            const int dot = dp4a_s8(w_lo, x_lo, dp4a_s8(w_hi, x_hi, 0));
            acc[j] += static_cast<float>(dot) * (scale * asc[j][b]);
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) out[j] = warp_sum(acc[j]);
}

template<int M>
DEVICE __attribute__((always_inline)) void iq4_nl_row_dot_dp4a_m(
    const u8 *row_ptr, const u8 * const *ad, const float * const *asc,
    u32 columns, u32 lane, float out[M]) {
    const u32 blocks = columns / 32u;
    const u32 blk_lane = lane >> 2;
    const u32 part = lane & 3u;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.0f;
    for (u32 b = blk_lane; b < blocks; b += 8u) {
        const u8 *blk = row_ptr + static_cast<u64>(b) * 18u;
        const u32 q4 = encoded_u32(blk + 2u + part * 4u);
        const u32 w_lo = pack_4xi8_from_lut(q4 & 0x0f0f0f0fu);
        const u32 w_hi = pack_4xi8_from_lut((q4 >> 4) & 0x0f0f0f0fu);
        const float d = half_value(encoded_u16(blk));
        const u32 x_off = b * 32u + part * 4u;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 x_lo = *reinterpret_cast<const u32 *>(ad[j] + x_off);
            const u32 x_hi = *reinterpret_cast<const u32 *>(ad[j] + x_off + 16u);
            const int dot = dp4a_s8(w_lo, x_lo, dp4a_s8(w_hi, x_hi, 0));
            acc[j] += static_cast<float>(dot) * (d * asc[j][b]);
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) out[j] = warp_sum(acc[j]);
}

template<int M>
DEVICE __attribute__((always_inline)) void q4_k_raw_row_dot_dp4a_m(
    const u8 *row_ptr, const u8 * const *ad, const float * const *asc,
    const float * const *asm_, u32 columns, u32 lane, float out[M]) {
    const u32 sbs = columns / 256u;
    const u32 chunk = lane >> 3;
    const u32 part = lane & 7u;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.0f;
    for (u32 sb = 0u; sb < sbs; ++sb) {
        const u8 *blk = row_ptr + static_cast<u64>(sb) * 144u;
        const float d = half_value(encoded_u16(blk));
        const float dmin = half_value(encoded_u16(blk + 2u));
        const u8 *sc_bytes = blk + 4u;
        const u32 sb_lo = chunk * 2u;
        const u32 sb_hi = sb_lo + 1u;
        u32 sc0, m0, sc1, m1;
        if (sb_lo < 4u) {
            sc0 = sc_bytes[sb_lo] & 63u;
            m0 = sc_bytes[sb_lo + 4u] & 63u;
            sc1 = sc_bytes[sb_hi] & 63u;
            m1 = sc_bytes[sb_hi + 4u] & 63u;
        } else {
            sc0 = (sc_bytes[sb_lo + 4u] & 0x0fu) | ((sc_bytes[sb_lo - 4u] >> 6) << 4);
            m0 = (sc_bytes[sb_lo + 4u] >> 4) | ((sc_bytes[sb_lo] >> 6) << 4);
            sc1 = (sc_bytes[sb_hi + 4u] & 0x0fu) | ((sc_bytes[sb_hi - 4u] >> 6) << 4);
            m1 = (sc_bytes[sb_hi + 4u] >> 4) | ((sc_bytes[sb_hi] >> 6) << 4);
        }
        const u32 q4 = encoded_u32(blk + 16u + chunk * 32u + part * 4u);
        const u32 w_lo = q4 & 0x0f0f0f0fu;
        const u32 w_hi = (q4 >> 4) & 0x0f0f0f0fu;
        const u32 b_lo = sb * 8u + sb_lo;
        const u32 b_hi = sb * 8u + sb_hi;
        const float ds0 = d * static_cast<float>(sc0);
        const float ds1 = d * static_cast<float>(sc1);
        const float fm0 = static_cast<float>(m0);
        const float fm1 = static_cast<float>(m1);
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 x_lo = *reinterpret_cast<const u32 *>(ad[j] + b_lo * 32u + part * 4u);
            const u32 x_hi = *reinterpret_cast<const u32 *>(ad[j] + b_hi * 32u + part * 4u);
            const int dot_lo = dp4a_s8(w_lo, x_lo, 0);
            const int dot_hi = dp4a_s8(w_hi, x_hi, 0);
            acc[j] += static_cast<float>(dot_lo) * (ds0 * asc[j][b_lo])
                    + static_cast<float>(dot_hi) * (ds1 * asc[j][b_hi]);
            if (part == 0u) {
                acc[j] -= dmin * (fm0 * asm_[j][b_lo] + fm1 * asm_[j][b_hi]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) out[j] = warp_sum(acc[j]);
}

template<int M>
DEVICE __attribute__((always_inline)) void q8_0_raw_row_dot_dp4a_m(
    const u8 *row_ptr, const u8 * const *ad, const float * const *asc,
    u32 columns, u32 lane, float out[M]) {
    const u32 blocks = columns / 32u;
    const u32 blk_lane = lane >> 2;
    const u32 part = lane & 3u;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.0f;
    for (u32 b = blk_lane; b < blocks; b += 8u) {
        const u8 *blk = row_ptr + static_cast<u64>(b) * 34u;
        const u32 w0 = encoded_u32(blk + 2u + part * 8u);
        const u32 w1 = encoded_u32(blk + 6u + part * 8u);
        const float d = half_value(encoded_u16(blk));
        const u32 x_off = b * 32u + part * 8u;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 x0 = *reinterpret_cast<const u32 *>(ad[j] + x_off);
            const u32 x1 = *reinterpret_cast<const u32 *>(ad[j] + x_off + 4u);
            const int dot = dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0));
            acc[j] += static_cast<float>(dot) * (d * asc[j][b]);
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) out[j] = warp_sum(acc[j]);
}

template<int M>
DEVICE __attribute__((always_inline)) void nvfp4_row_dot_dp4a_m(
    const u8 *row_ptr, const u8 * const *ad, const float * const *asc,
    u32 columns, u32 lane, float out[M]) {
    const u32 blocks64 = columns / 64u;
    const u32 blk_lane = lane >> 3;
    const u32 sub = (lane >> 1) & 3u;
    const u32 part = lane & 1u;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.0f;
    for (u32 b = blk_lane; b < blocks64; b += 4u) {
        const u8 *blk = row_ptr + static_cast<u64>(b) * 36u;
        const u32 q4 = encoded_u32(blk + 4u + sub * 8u + part * 4u);
        const u32 w_lo = pack_4xi8_fp4_2x(q4 & 0x0f0f0f0fu);
        const u32 w_hi = pack_4xi8_fp4_2x((q4 >> 4) & 0x0f0f0f0fu);
        const float d = 0.5f * nvfp4_ue4m3_to_f32(blk[sub]);
        const u32 x_off = b * 64u + sub * 16u + part * 4u;
        const u32 sb = b * 2u + (sub >> 1);
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 x_lo = *reinterpret_cast<const u32 *>(ad[j] + x_off);
            const u32 x_hi = *reinterpret_cast<const u32 *>(ad[j] + x_off + 8u);
            const int dot = dp4a_s8(w_lo, x_lo, dp4a_s8(w_hi, x_hi, 0));
            acc[j] += static_cast<float>(dot) * (d * asc[j][sb]);
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) out[j] = warp_sum(acc[j]);
}

template<int M>
DEVICE __attribute__((always_inline)) void raw_row_dot_dp4a_m(
    const u8 *matrix, u32 row, u32 columns, u32 kind,
    const u8 * const *ad, const float * const *asc, const float * const *asm_,
    const u32 *s_grid, u32 lane, float out[M]) {
    if (kind == 18u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 98u;
        iq3_xxs_row_dot_dp4a_m<M>(rp, ad, asc, s_grid, columns, lane, out);
    } else if (kind == 21u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 110u;
        iq3_s_row_dot_dp4a_m<M>(rp, ad, asc, s_grid, columns, lane, out);
    } else if (kind == 23u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 136u;
        iq4_xs_row_dot_dp4a_m<M>(rp, ad, asc, columns, lane, out);
    } else if (kind == 20u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 32u) * 18u;
        iq4_nl_row_dot_dp4a_m<M>(rp, ad, asc, columns, lane, out);
    } else if (kind == 4u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 144u;
        q4_k_raw_row_dot_dp4a_m<M>(rp, ad, asc, asm_, columns, lane, out);
    } else if (kind == 40u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 64u) * 36u;
        nvfp4_row_dot_dp4a_m<M>(rp, ad, asc, columns, lane, out);
    } else {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 32u) * 34u;
        q8_0_raw_row_dot_dp4a_m<M>(rp, ad, asc, columns, lane, out);
    }
}

template<int M>
DEVICE __attribute__((always_inline)) void bucket_swiglu_body(
    const u8 *g_mat, const u8 *u_mat, u32 row, u32 columns, u32 inner, u32 kind,
    const u32 *route_map, u32 off, u32 top_k,
    const u8 *act_digits, const float *act_scales, const float *act_sums,
    const u32 *s_grid, u32 lane, float *out) {
    const u32 blocks = columns / 32u;
    const u8 *ad[M];
    const float *asc[M];
    const float *asm_[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        const u32 tok = route_map[off + j] / top_k;
        ad[j] = act_digits + static_cast<u64>(tok) * columns;
        asc[j] = act_scales + static_cast<u64>(tok) * blocks;
        asm_[j] = act_sums + static_cast<u64>(tok) * blocks;
    }
    float gv[M], uv[M];
    raw_row_dot_dp4a_m<M>(g_mat, row, columns, kind, ad, asc, asm_, s_grid, lane, gv);
    raw_row_dot_dp4a_m<M>(u_mat, row, columns, kind, ad, asc, asm_, s_grid, lane, uv);
    if (lane == 0u) {
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const float g = gv[j];
            out[static_cast<u64>(off + j) * inner + row] = (g / (1.0f + exponential(-g))) * uv[j];
        }
    }
}

// Expert-bucketed dp4a gate + up + SwiGLU for 1..=4 routes per expert group.
// Grid: [ceil(inner / 4), num_groups, 1], Block: [128, 1, 1].
KERNEL void routed_expert_bucket_gate_up_swiglu_dp4a(
    const unsigned long long *gate_ptrs, const unsigned long long *up_ptrs,
    const u32 *group_meta, const u32 *route_map,
    const u8 *act_digits, const float *act_scales, const float *act_sums,
    float *out, u32 columns, u32 inner, u32 top_k, u32 kind) {
    const u32 g = block_y();
    const u32 m = group_meta[g * 2u + 1u];
    if (m == 0u) return;
    SHARED u32 s_grid[512];
    const u32 tid = thread_x();
    load_iq_grid_shared(s_grid, kind, tid, 128u);
    const u32 row = block_x() * 4u + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= inner) return;
    const u32 off = group_meta[g * 2u];
    const u8 *g_mat = reinterpret_cast<const u8 *>(gate_ptrs[g]);
    const u8 *u_mat = reinterpret_cast<const u8 *>(up_ptrs[g]);
    if (m == 1u) {
        bucket_swiglu_body<1>(g_mat, u_mat, row, columns, inner, kind, route_map, off, top_k,
                              act_digits, act_scales, act_sums, s_grid, lane, out);
    } else if (m == 2u) {
        bucket_swiglu_body<2>(g_mat, u_mat, row, columns, inner, kind, route_map, off, top_k,
                              act_digits, act_scales, act_sums, s_grid, lane, out);
    } else if (m == 3u) {
        bucket_swiglu_body<3>(g_mat, u_mat, row, columns, inner, kind, route_map, off, top_k,
                              act_digits, act_scales, act_sums, s_grid, lane, out);
    } else {
        bucket_swiglu_body<4>(g_mat, u_mat, row, columns, inner, kind, route_map, off, top_k,
                              act_digits, act_scales, act_sums, s_grid, lane, out);
    }
}

template<int M>
DEVICE __attribute__((always_inline)) void bucket_down_body(
    const u8 *d_mat, u32 row, u32 inner, u32 width, u32 kind,
    const u32 *route_map, u32 off,
    const u8 *act_digits, const float *act_scales, const float *act_sums,
    const u32 *s_grid, u32 lane, float *out) {
    const u32 blocks = inner / 32u;
    const u8 *ad[M];
    const float *asc[M];
    const float *asm_[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        const u32 idx = off + j;
        ad[j] = act_digits + static_cast<u64>(idx) * inner;
        asc[j] = act_scales + static_cast<u64>(idx) * blocks;
        asm_[j] = act_sums + static_cast<u64>(idx) * blocks;
    }
    float dv[M];
    raw_row_dot_dp4a_m<M>(d_mat, row, inner, kind, ad, asc, asm_, s_grid, lane, dv);
    if (lane == 0u) {
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const u32 route = route_map[off + j];
            out[static_cast<u64>(route) * width + row] = dv[j];
        }
    }
}

// Expert-bucketed dp4a down projection for 1..=4 routes per expert group.
// Grid: [ceil(width / 4), num_groups, 1], Block: [128, 1, 1].
KERNEL void routed_expert_bucket_down_dp4a(
    const unsigned long long *down_ptrs, const u32 *group_meta, const u32 *route_map,
    const u8 *act_digits, const float *act_scales, const float *act_sums,
    float *out, u32 inner, u32 width, u32 kind) {
    const u32 g = block_y();
    const u32 m = group_meta[g * 2u + 1u];
    if (m == 0u) return;
    SHARED u32 s_grid[512];
    const u32 tid = thread_x();
    load_iq_grid_shared(s_grid, kind, tid, 128u);
    const u32 row = block_x() * 4u + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= width) return;
    const u32 off = group_meta[g * 2u];
    const u8 *d_mat = reinterpret_cast<const u8 *>(down_ptrs[g]);
    if (m == 1u) {
        bucket_down_body<1>(d_mat, row, inner, width, kind, route_map, off,
                            act_digits, act_scales, act_sums, s_grid, lane, out);
    } else if (m == 2u) {
        bucket_down_body<2>(d_mat, row, inner, width, kind, route_map, off,
                            act_digits, act_scales, act_sums, s_grid, lane, out);
    } else if (m == 3u) {
        bucket_down_body<3>(d_mat, row, inner, width, kind, route_map, off,
                            act_digits, act_scales, act_sums, s_grid, lane, out);
    } else {
        bucket_down_body<4>(d_mat, row, inner, width, kind, route_map, off,
                            act_digits, act_scales, act_sums, s_grid, lane, out);
    }
}
