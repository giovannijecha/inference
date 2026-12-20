// Grouped multi-token (up to 8 routes per expert) raw-GGUF F32-activation routed
// MoE kernels for IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q4_K, and Q8_0.
// Unpacks each quantized weight block ONCE and reuses it across up to 8 tokens
// routed to the same expert while keeping full F32 activation precision (preserving
// SwiGLU outliers and eliminating Q8_1 row-packing launches).
#pragma once
#include "moe/routed_generic.cuh"

struct alignas(16) f32x4 { float x, y, z, w; };

DEVICE float dot_s8x4_f4(u32 w, const float *x) {
    const f32x4 v = *reinterpret_cast<const f32x4 *>(x);
    return static_cast<float>(static_cast<i8>(w & 0xffu)) * v.x
         + static_cast<float>(static_cast<i8>((w >> 8) & 0xffu)) * v.y
         + static_cast<float>(static_cast<i8>((w >> 16) & 0xffu)) * v.z
         + static_cast<float>(static_cast<i8>((w >> 24) & 0xffu)) * v.w;
}

template <u32 M>
DEVICE __attribute__((always_inline)) void raw_row_dot_f32_group_fixed(
    const u8 *matrix, u32 row, u32 columns, u32 kind,
    const float *act, const u32 *src_rows, u32 m,
    float acc[M], const u32 *s_grid, u32 lane) {
    #pragma unroll
    for (u32 t = 0; t < M; ++t) acc[t] = 0.0f;
    const u32 blocks = columns / 32u;

    if (kind == 18u) {
        // IQ3_XXS: 98 bytes / 256 cols
        const u32 sbs = columns / 256u;
        const u32 group = lane >> 2;
        const u32 l = lane & 3u;
        const u8 *row_ptr = matrix + static_cast<u64>(row) * sbs * 98u;
        for (u32 sb = 0; sb < sbs; ++sb) {
            const u8 *blk = row_ptr + static_cast<u64>(sb) * 98u;
            const u32 aux = encoded_u32(blk + 66u + group * 4u);
            const u8 signs = iq3xxs_sign_mask_dev(static_cast<u8>((aux >> (7u * l)) & 0x7fu));
            const u32 w0 = apply_4_signs_u8_to_s8(s_grid[blk[2u + group * 8u + 2u * l]], signs & 0xfu);
            const u32 w1 = apply_4_signs_u8_to_s8(s_grid[blk[2u + group * 8u + 2u * l + 1u]], signs >> 4);
            const float scale = half_value(encoded_u16(blk))
                * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const u32 off_col = (sb * 8u + group) * 32u + l * 8u;
            #pragma unroll
            for (u32 t = 0; t < M; ++t) {
                if (t < m) {
                    const float *ax = act + static_cast<u64>(src_rows[t]) * columns + off_col;
                    acc[t] += (dot_s8x4_f4(w0, ax) + dot_s8x4_f4(w1, ax + 4u)) * scale;
                }
            }
        }
        return;
    }

    if (kind == 21u) {
        // IQ3_S: 110 bytes / 256 cols
        const u32 sbs = columns / 256u;
        const u32 group = lane >> 2;
        const u32 l = lane & 3u;
        const u8 *row_ptr = matrix + static_cast<u64>(row) * sbs * 110u;
        for (u32 sb = 0; sb < sbs; ++sb) {
            const u8 *blk = row_ptr + static_cast<u64>(sb) * 110u;
            const u8 qh = blk[66u + group];
            const u32 i0 = static_cast<u32>(blk[2u + group * 8u + 2u * l])
                | ((static_cast<u32>((qh >> (2u * l)) & 1u)) << 8);
            const u32 i1 = static_cast<u32>(blk[2u + group * 8u + 2u * l + 1u])
                | ((static_cast<u32>((qh >> (2u * l + 1u)) & 1u)) << 8);
            const u8 signs = blk[74u + group * 4u + l];
            const u32 w0 = apply_4_signs_u8_to_s8(s_grid[i0], signs & 0xfu);
            const u32 w1 = apply_4_signs_u8_to_s8(s_grid[i1], signs >> 4);
            const u32 nibble = (blk[106u + (group >> 1)] >> (4u * (group & 1u))) & 15u;
            const float scale = half_value(encoded_u16(blk)) * static_cast<float>(1u + 2u * nibble);
            const u32 off_col = (sb * 8u + group) * 32u + l * 8u;
            #pragma unroll
            for (u32 t = 0; t < M; ++t) {
                if (t < m) {
                    const float *ax = act + static_cast<u64>(src_rows[t]) * columns + off_col;
                    acc[t] += (dot_s8x4_f4(w0, ax) + dot_s8x4_f4(w1, ax + 4u)) * scale;
                }
            }
        }
        return;
    }

    if (kind == 23u) {
        // IQ4_XS: 136 bytes / 256 cols
        const u32 sbs = columns / 256u;
        const u32 sub = lane >> 2;
        const u32 part = lane & 3u;
        const u8 *row_ptr = matrix + static_cast<u64>(row) * sbs * 136u;
        for (u32 sb = 0; sb < sbs; ++sb) {
            const u8 *blk = row_ptr + static_cast<u64>(sb) * 136u;
            const u32 q4 = *reinterpret_cast<const u32 *>(blk + 8u + sub * 16u + part * 4u);
            const u32 w_lo = pack_4xi8_from_lut(q4 & 0x0f0f0f0fu);
            const u32 w_hi = pack_4xi8_from_lut((q4 >> 4) & 0x0f0f0f0fu);
            const u32 low = (blk[4u + (sub >> 1)] >> (4u * (sub & 1u))) & 15u;
            const u32 high = (encoded_u16(blk + 2u) >> (2u * sub)) & 3u;
            const float scale = half_value(encoded_u16(blk))
                * static_cast<float>(static_cast<int>(low | (high << 4)) - 32);
            const u32 off_col = (sb * 8u + sub) * 32u + part * 4u;
            #pragma unroll
            for (u32 t = 0; t < M; ++t) {
                if (t < m) {
                    const float *ax = act + static_cast<u64>(src_rows[t]) * columns + off_col;
                    acc[t] += (dot_s8x4_f4(w_lo, ax) + dot_s8x4_f4(w_hi, ax + 16u)) * scale;
                }
            }
        }
        return;
    }

    if (kind == 20u) {
        // IQ4_NL: 18 bytes / 32 cols
        const u32 blk_lane = lane >> 2;
        const u32 part = lane & 3u;
        const u8 *row_ptr = matrix + static_cast<u64>(row) * blocks * 18u;
        for (u32 b = blk_lane; b < blocks; b += 8u) {
            const u8 *blk = row_ptr + static_cast<u64>(b) * 18u;
            const u32 q4 = encoded_u32(blk + 2u + part * 4u);
            const u32 w_lo = pack_4xi8_from_lut(q4 & 0x0f0f0f0fu);
            const u32 w_hi = pack_4xi8_from_lut((q4 >> 4) & 0x0f0f0f0fu);
            const float d = half_value(encoded_u16(blk));
            const u32 off_col = b * 32u + part * 4u;
            #pragma unroll
            for (u32 t = 0; t < M; ++t) {
                if (t < m) {
                    const float *ax = act + static_cast<u64>(src_rows[t]) * columns + off_col;
                    acc[t] += (dot_s8x4_f4(w_lo, ax) + dot_s8x4_f4(w_hi, ax + 16u)) * d;
                }
            }
        }
        return;
    }

    if (kind == 4u) {
        // Raw Q4_K: 144 bytes / 256 cols
        const u32 sbs = columns / 256u;
        const u32 chunk = lane >> 3;
        const u32 part = lane & 7u;
        const u8 *row_ptr = matrix + static_cast<u64>(row) * sbs * 144u;
        for (u32 sb = 0; sb < sbs; ++sb) {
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
            const float ds0 = d * static_cast<float>(sc0);
            const float ds1 = d * static_cast<float>(sc1);
            const float dm0 = dmin * static_cast<float>(m0);
            const float dm1 = dmin * static_cast<float>(m1);
            const u32 off_lo = (sb * 8u + sb_lo) * 32u + part * 4u;
            const u32 off_hi = (sb * 8u + sb_hi) * 32u + part * 4u;
            #pragma unroll
            for (u32 t = 0; t < M; ++t) {
                if (t < m) {
                    const float *base_x = act + static_cast<u64>(src_rows[t]) * columns;
                    const f32x4 x0 = *reinterpret_cast<const f32x4 *>(base_x + off_lo);
                    const f32x4 x1 = *reinterpret_cast<const f32x4 *>(base_x + off_hi);
                    const float d0 = static_cast<float>(w_lo & 0xffu) * x0.x
                                   + static_cast<float>((w_lo >> 8) & 0xffu) * x0.y
                                   + static_cast<float>((w_lo >> 16) & 0xffu) * x0.z
                                   + static_cast<float>((w_lo >> 24) & 0xffu) * x0.w;
                    const float d1 = static_cast<float>(w_hi & 0xffu) * x1.x
                                   + static_cast<float>((w_hi >> 8) & 0xffu) * x1.y
                                   + static_cast<float>((w_hi >> 16) & 0xffu) * x1.z
                                   + static_cast<float>((w_hi >> 24) & 0xffu) * x1.w;
                    acc[t] += d0 * ds0 - dm0 * (x0.x + x0.y + x0.z + x0.w)
                            + d1 * ds1 - dm1 * (x1.x + x1.y + x1.z + x1.w);
                }
            }
        }
        return;
    }

    if (kind == 40u) {
        // NVFP4: 36 bytes / 64 cols
        const u32 blocks64 = columns / 64u;
        const u32 blk_lane = lane >> 3;
        const u32 sub = (lane >> 1) & 3u;
        const u32 part = lane & 1u;
        const u8 *row_ptr = matrix + static_cast<u64>(row) * blocks64 * 36u;
        for (u32 b = blk_lane; b < blocks64; b += 4u) {
            const u8 *blk = row_ptr + static_cast<u64>(b) * 36u;
            const u32 q4 = encoded_u32(blk + 4u + sub * 8u + part * 4u);
            const u32 w_lo = pack_4xi8_fp4_2x(q4 & 0x0f0f0f0fu);
            const u32 w_hi = pack_4xi8_fp4_2x((q4 >> 4) & 0x0f0f0f0fu);
            const float d = 0.5f * nvfp4_ue4m3_to_f32(blk[sub]);
            const u32 off_col = b * 64u + sub * 16u + part * 4u;
            #pragma unroll
            for (u32 t = 0; t < M; ++t) {
                if (t < m) {
                    const float *ax = act + static_cast<u64>(src_rows[t]) * columns + off_col;
                    acc[t] += (dot_s8x4_f4(w_lo, ax) + dot_s8x4_f4(w_hi, ax + 8u)) * d;
                }
            }
        }
        return;
    }

    // Raw Q8_0: 34 bytes / 32 cols
    const u32 blk_lane = lane >> 2;
    const u32 part = lane & 3u;
    const u8 *row_ptr = matrix + static_cast<u64>(row) * blocks * 34u;
    for (u32 b = blk_lane; b < blocks; b += 8u) {
        const u8 *blk = row_ptr + static_cast<u64>(b) * 34u;
        const u32 w0 = encoded_u32(blk + 2u + part * 8u);
        const u32 w1 = encoded_u32(blk + 6u + part * 8u);
        const float d = half_value(encoded_u16(blk));
        const u32 off_col = b * 32u + part * 8u;
        #pragma unroll
        for (u32 t = 0; t < M; ++t) {
            if (t < m) {
                const float *ax = act + static_cast<u64>(src_rows[t]) * columns + off_col;
                acc[t] += (dot_s8x4_f4(w0, ax) + dot_s8x4_f4(w1, ax + 4u)) * d;
            }
        }
    }
}

// Grouped fused gate + up + SwiGLU F32-activation over expert groups of 1..=4 routes.
// Each warp processes 2 rows (8 rows/CTA) to amortize the shared IQ3 grid load.
// `group_meta[2 * g] = route_offset`, `group_meta[2 * g + 1] = group_len (1..=4)`.
// Grid: [ceil(inner / 8), num_groups, 1], Block: [128, 1, 1].
KERNEL void routed_expert_grouped_gate_up_swiglu_dp4a(const unsigned long long *gate_ptrs,
                                                      const unsigned long long *up_ptrs,
                                                      const u32 *group_meta,
                                                      const u32 *route_map,
                                                      const float *act, float *out,
                                                      u32 columns, u32 inner, u32 top_k, u32 kind) {
    SHARED u32 s_grid[512];
    const u32 grp = block_y();
    const u32 off = group_meta[grp * 2u];
    const u32 m = group_meta[grp * 2u + 1u];
    if (m == 0u) return;
    const u32 tid = thread_x();
    load_iq_grid_shared(s_grid, kind, tid, 128u);
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 base_row = block_x() * 8u + warp;
    const u8 *g_mat = reinterpret_cast<const u8 *>(gate_ptrs[grp]);
    const u8 *u_mat = reinterpret_cast<const u8 *>(up_ptrs[grp]);
    if (m == 1u) {
        const u32 toks[1] = {route_map[off] / top_k};
        #pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            const u32 row = base_row + step * 4u;
            if (row < inner) {
                float ga[1], ua[1];
                raw_row_dot_f32_group_fixed<1>(g_mat, row, columns, kind, act, toks, 1u, ga, s_grid, lane);
                const float g = warp_sum(ga[0]);
                raw_row_dot_f32_group_fixed<1>(u_mat, row, columns, kind, act, toks, 1u, ua, s_grid, lane);
                const float u = warp_sum(ua[0]);
                if (lane == 0u) {
                    out[static_cast<u64>(off) * inner + row] = (g / (1.0f + exponential(-g))) * u;
                }
            }
        }
        return;
    }
    u32 toks[4];
    #pragma unroll
    for (u32 t = 0; t < 4u; ++t) {
        toks[t] = (t < m) ? (route_map[off + t] / top_k) : 0u;
    }
    #pragma unroll
    for (u32 step = 0u; step < 2u; ++step) {
        const u32 row = base_row + step * 4u;
        if (row < inner) {
            float acc[4];
            float g_vals[4];
            raw_row_dot_f32_group_fixed<4>(g_mat, row, columns, kind, act, toks, m, acc, s_grid, lane);
            #pragma unroll
            for (u32 t = 0; t < 4u; ++t) {
                if (t < m) g_vals[t] = warp_sum(acc[t]);
            }
            raw_row_dot_f32_group_fixed<4>(u_mat, row, columns, kind, act, toks, m, acc, s_grid, lane);
            #pragma unroll
            for (u32 t = 0; t < 4u; ++t) {
                if (t < m) {
                    const float u = warp_sum(acc[t]);
                    if (lane == 0u) {
                        const float g = g_vals[t];
                        out[static_cast<u64>(off + t) * inner + row] = (g / (1.0f + exponential(-g))) * u;
                    }
                }
            }
        }
    }
}

// Grouped down projection F32-activation over expert groups of 1..=4 routes.
// Each warp processes 4 rows (16 rows/CTA) to amortize the shared IQ3 grid load.
// Reads compact `act[off + t]` and scatters to `out[route_map[off + t] * width]`.
// Grid: [ceil(width / 16), num_groups, 1], Block: [128, 1, 1].
KERNEL void routed_expert_grouped_down_dp4a(const unsigned long long *down_ptrs,
                                            const u32 *group_meta,
                                            const u32 *route_map,
                                            const float *act, float *out,
                                            u32 inner, u32 width, u32 kind) {
    SHARED u32 s_grid[512];
    const u32 grp = block_y();
    const u32 off = group_meta[grp * 2u];
    const u32 m = group_meta[grp * 2u + 1u];
    if (m == 0u) return;
    const u32 tid = thread_x();
    load_iq_grid_shared(s_grid, kind, tid, 128u);
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 base_row = block_x() * 16u + warp;
    const u8 *d_mat = reinterpret_cast<const u8 *>(down_ptrs[grp]);
    if (m == 1u) {
        const u32 src[1] = {off};
        const u32 dst_route = route_map[off];
        #pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            const u32 row = base_row + step * 4u;
            if (row < width) {
                float da[1];
                raw_row_dot_f32_group_fixed<1>(d_mat, row, inner, kind, act, src, 1u, da, s_grid, lane);
                const float v = warp_sum(da[0]);
                if (lane == 0u) {
                    out[static_cast<u64>(dst_route) * width + row] = v;
                }
            }
        }
        return;
    }
    u32 src_rows[4];
    u32 dst_routes[4];
    #pragma unroll
    for (u32 t = 0; t < 4u; ++t) {
        src_rows[t] = off + t;
        dst_routes[t] = (t < m) ? route_map[off + t] : 0u;
    }
    #pragma unroll
    for (u32 step = 0u; step < 4u; ++step) {
        const u32 row = base_row + step * 4u;
        if (row < width) {
            float acc[4];
            raw_row_dot_f32_group_fixed<4>(d_mat, row, inner, kind, act, src_rows, m, acc, s_grid, lane);
            #pragma unroll
            for (u32 t = 0; t < 4u; ++t) {
                if (t < m) {
                    const float v = warp_sum(acc[t]);
                    if (lane == 0u) {
                        out[static_cast<u64>(dst_routes[t]) * width + row] = v;
                    }
                }
            }
        }
    }
}

// Device-side zero-sync route grouper for FullGpu MoE layers (`routes <= 64`, `top_k <= 16`).
// Groups identical experts (`<= 4` routes/group) directly from `route_ids` and emits
// `gate_ptrs`, `up_ptrs`, `down_ptrs`, `group_meta`, and `route_map` without any CPU sync.
// Grid: [1, 1, 1], Block: [32, 1, 1].
KERNEL void plan_full_gpu_routes(const u32 *route_ids,
                                 unsigned long long pool_base,
                                 unsigned long long slot_bytes,
                                 unsigned long long up_off,
                                 unsigned long long down_off,
                                 u32 routes,
                                 unsigned long long *gate_ptrs,
                                 unsigned long long *up_ptrs,
                                 unsigned long long *down_ptrs,
                                 u32 *group_meta,
                                 u32 *route_map) {
    if (thread_x() != 0u) return;
    u32 grp_expert[64];
    u32 grp_len[64];
    u32 grp_routes[64][4];
    u32 n_grp = 0u;
    for (u32 r = 0u; r < routes; ++r) {
        const u32 e = route_ids[r];
        u32 found = 0xffffffffu;
        for (u32 g = 0u; g < n_grp; ++g) {
            if (grp_expert[g] == e && grp_len[g] < 4u) {
                found = g;
                break;
            }
        }
        if (found == 0xffffffffu) {
            found = n_grp++;
            grp_expert[found] = e;
            grp_len[found] = 0u;
        }
        grp_routes[found][grp_len[found]++] = r;
    }
    u32 off = 0u;
    for (u32 g = 0u; g < n_grp; ++g) {
        const unsigned long long base = pool_base + static_cast<unsigned long long>(grp_expert[g]) * slot_bytes;
        gate_ptrs[g] = base;
        up_ptrs[g] = base + up_off;
        down_ptrs[g] = base + down_off;
        group_meta[g * 2u] = off;
        group_meta[g * 2u + 1u] = grp_len[g];
        for (u32 t = 0u; t < grp_len[g]; ++t) {
            route_map[off + t] = grp_routes[g][t];
        }
        off += grp_len[g];
    }
    for (u32 g = n_grp; g < routes; ++g) {
        group_meta[g * 2u] = 0u;
        group_meta[g * 2u + 1u] = 0u;
    }
}
