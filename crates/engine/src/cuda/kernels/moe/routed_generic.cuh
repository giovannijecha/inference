// Generic routed MoE kernels supporting arbitrary `num_experts` (<= 256),
// `top_k` (<= 16), per-route pointer tables (resident or GPU LRU expert cache),
// strict F32 evaluation, and balanced raw-GGUF dp4a fused gate+up+SwiGLU & down
// for IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q4_K, and Q8_0.
#pragma once
#include "projection/balanced_decode_iq.cuh"

// Generic MoE router: F32 softmax over `num_experts` (<= 256) + deterministic
// top-`top_k` selection (smaller expert ID wins ties) + optional weight renorm.
// Grid: [count, 1, 1], Block: [256, 1, 1].
KERNEL void moe_topk_routes(const float *logits, u32 *route_ids, float *route_weights,
                            u32 count, u32 num_experts, u32 top_k, u32 renorm) {
    SHARED float probs[256];
    SHARED float reduction[32];
    const u32 t = block_x();
    const u32 tid = thread_x();
    if (t >= count) return;

    const float *row = logits + static_cast<unsigned long long>(t) * num_experts;
    const float val = tid < num_experts ? row[tid] : negative_infinity();
    const float max_v = reduce_max(val, reduction);
    const float e = tid < num_experts ? exponential(val - max_v) : 0.0f;
    const float denom = reduce_sum(e, reduction);
    if (tid < num_experts) {
        probs[tid] = denom > 0.0f ? (e / denom) : 0.0f;
    }
    barrier();

    if (tid == 0) {
        u32 *dst_ids = route_ids + static_cast<unsigned long long>(t) * top_k;
        float *dst_w = route_weights + static_cast<unsigned long long>(t) * top_k;
        float sum_w = 0.0f;
        for (u32 k = 0; k < top_k; ++k) {
            float best_p = -1.0f;
            u32 best_id = 0u;
            for (u32 i = 0; i < num_experts; ++i) {
                const float p = probs[i];
                if (p > best_p) {
                    best_p = p;
                    best_id = i;
                }
            }
            dst_ids[k] = best_id;
            dst_w[k] = best_p;
            probs[best_id] = -2.0f;
            sum_w += best_p;
        }
        if (renorm != 0u && sum_w > 0.0f) {
            const float inv = 1.0f / sum_w;
            for (u32 k = 0; k < top_k; ++k) {
                dst_w[k] *= inv;
            }
        }
    }
}

// Raw GGUF Q4_K (144 bytes / 256 cols) dp4a row dot product (1 warp = 1 row).
DEVICE float q4_k_raw_row_dot_dp4a(const u8 *row_ptr, const u8 *act_digits,
                                   const float *act_scales, const float *act_sums,
                                   u32 columns, u32 lane) {
    const u32 sbs = columns / 256u;
    const u32 chunk = lane >> 3; // 0..3 (each chunk = 64 elements = 2 subblocks of 32)
    const u32 part = lane & 7u;  // 0..7 (4 bytes = 4 lo + 4 hi elements)
    float acc = 0.0f;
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
        const u32 b_lo = sb * 8u + sb_lo;
        const u32 b_hi = sb * 8u + sb_hi;
        const u32 x_lo = *reinterpret_cast<const u32 *>(act_digits + b_lo * 32u + part * 4u);
        const u32 x_hi = *reinterpret_cast<const u32 *>(act_digits + b_hi * 32u + part * 4u);
        const int dot_lo = dp4a_s8(q4 & 0x0f0f0f0fu, x_lo, 0);
        const int dot_hi = dp4a_s8((q4 >> 4) & 0x0f0f0f0fu, x_hi, 0);
        acc += static_cast<float>(dot_lo) * (d * static_cast<float>(sc0) * act_scales[b_lo])
             + static_cast<float>(dot_hi) * (d * static_cast<float>(sc1) * act_scales[b_hi]);
        if (part == 0u) {
            acc -= dmin * (static_cast<float>(m0) * act_sums[b_lo]
                         + static_cast<float>(m1) * act_sums[b_hi]);
        }
    }
    return warp_sum(acc);
}

// Raw GGUF Q8_0 (34 bytes / 32 cols) dp4a row dot product (1 warp = 1 row).
DEVICE float q8_0_raw_row_dot_dp4a(const u8 *row_ptr, const u8 *act_digits,
                                   const float *act_scales, u32 columns, u32 lane) {
    const u32 blocks = columns / 32u;
    const u32 blk_lane = lane >> 2; // 0..7
    const u32 part = lane & 3u;     // 0..3 -> 8 elements
    float acc = 0.0f;
    for (u32 b = blk_lane; b < blocks; b += 8u) {
        const u8 *blk = row_ptr + static_cast<u64>(b) * 34u;
        const u32 w0 = encoded_u32(blk + 2u + part * 8u);
        const u32 w1 = encoded_u32(blk + 6u + part * 8u);
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32u + part * 8u);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32u + part * 8u + 4u);
        const int dot = dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0));
        acc += static_cast<float>(dot) * (half_value(encoded_u16(blk)) * act_scales[b]);
    }
    return warp_sum(acc);
}

// Dispatch raw GGUF dp4a row dot product by GGML encoding ID.
DEVICE __attribute__((always_inline)) float raw_row_dot_dp4a(
    const u8 *matrix, u32 row, u32 columns, u32 kind,
    const u8 *act_digits, const float *act_scales,
    const float *act_sums, const u32 *s_grid, u32 lane) {
    if (kind == 18u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 98u;
        return iq3_xxs_row_dot_dp4a(rp, act_digits, act_scales, s_grid, columns, lane);
    }
    if (kind == 21u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 110u;
        return iq3_s_row_dot_dp4a(rp, act_digits, act_scales, s_grid, columns, lane);
    }
    if (kind == 23u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 136u;
        return iq4_xs_row_dot_dp4a(rp, act_digits, act_scales, columns, lane);
    }
    if (kind == 20u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 32u) * 18u;
        return iq4_nl_row_dot_dp4a(rp, act_digits, act_scales, columns, lane);
    }
    if (kind == 4u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 256u) * 144u;
        return q4_k_raw_row_dot_dp4a(rp, act_digits, act_scales, act_sums, columns, lane);
    }
    if (kind == 40u) {
        const u8 *rp = matrix + static_cast<u64>(row) * (columns / 64u) * 36u;
        return nvfp4_row_dot_dp4a(rp, act_digits, act_scales, columns, lane);
    }
    // kind == 8u: raw Q8_0
    const u8 *rp = matrix + static_cast<u64>(row) * (columns / 32u) * 34u;
    return q8_0_raw_row_dot_dp4a(rp, act_digits, act_scales, columns, lane);
}

// Fused balanced dp4a gate + up + SwiGLU over per-route pointer tables.
// When `route_map` is non-null, `block_y()` indexes a subset of routes whose
// source token is `route_map[block_y()] / top_k`, writing compactly to
// `out[block_y() * inner]`.
// Grid: [ceil(inner / 4), batch_routes, 1], Block: [128, 1, 1].
KERNEL void routed_expert_gate_up_swiglu_dp4a(const unsigned long long *gate_ptrs,
                                              const unsigned long long *up_ptrs,
                                              const u32 *route_map,
                                              const u8 *act_digits, const float *act_scales,
                                              const float *act_sums, float *out,
                                              u32 columns, u32 inner, u32 top_k, u32 kind) {
    SHARED u32 s_grid[512];
    const u32 tid = thread_x();
    load_iq_grid_shared(s_grid, kind, tid, 128u);
    const u32 row = block_x() * 4u + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= inner) return;
    const u32 idx = block_y();
    const u32 route = route_map != nullptr ? route_map[idx] : idx;
    const u32 tok = route / top_k;
    const u32 blocks = columns / 32u;
    const u8 *ad = act_digits + static_cast<u64>(tok) * columns;
    const float *asc = act_scales + static_cast<u64>(tok) * blocks;
    const float *asm_ = act_sums + static_cast<u64>(tok) * blocks;
    const u8 *g_mat = reinterpret_cast<const u8 *>(gate_ptrs[idx]);
    const u8 *u_mat = reinterpret_cast<const u8 *>(up_ptrs[idx]);
    const float g = raw_row_dot_dp4a(g_mat, row, columns, kind, ad, asc, asm_, s_grid, lane);
    const float u = raw_row_dot_dp4a(u_mat, row, columns, kind, ad, asc, asm_, s_grid, lane);
    if (lane == 0u) {
        out[static_cast<u64>(idx) * inner + row] = (g / (1.0f + exponential(-g))) * u;
    }
}

// Balanced dp4a down projection over per-route pointer table.
// Reads compact `act_digits[block_y()]` and scatters to `out[route * width]`.
// Grid: [ceil(width / 4), batch_routes, 1], Block: [128, 1, 1].
KERNEL void routed_expert_down_dp4a(const unsigned long long *down_ptrs,
                                    const u32 *route_map,
                                    const u8 *act_digits, const float *act_scales,
                                    const float *act_sums, float *out,
                                    u32 inner, u32 width, u32 kind) {
    SHARED u32 s_grid[512];
    const u32 tid = thread_x();
    load_iq_grid_shared(s_grid, kind, tid, 128u);
    const u32 row = block_x() * 4u + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= width) return;
    const u32 idx = block_y();
    const u32 route = route_map != nullptr ? route_map[idx] : idx;
    const u32 blocks = inner / 32u;
    const u8 *ad = act_digits + static_cast<u64>(idx) * inner;
    const float *asc = act_scales + static_cast<u64>(idx) * blocks;
    const float *asm_ = act_sums + static_cast<u64>(idx) * blocks;
    const u8 *d_mat = reinterpret_cast<const u8 *>(down_ptrs[idx]);
    const float v = raw_row_dot_dp4a(d_mat, row, inner, kind, ad, asc, asm_, s_grid, lane);
    if (lane == 0u) {
        out[static_cast<u64>(route) * width + row] = v;
    }
}

// Strict F32 projection over raw GGUF expert pointer table (supports ALL raw formats,
// including raw Q8_0 34-byte blocks and all IQ / K-quant / BF16 / F32 formats).
// When `route_map` is non-null:
//   - `per_route_input == 0`: reads `input[(route_map[idx] / top_k) * columns]`, writes compact `out[idx * rows]`.
//   - `per_route_input != 0`: reads compact `input[idx * columns]`, scatters `out[route_map[idx] * rows]`.
// Grid: [ceil(rows / 4), batch_routes, 1], Block: [128, 1, 1].
KERNEL void routed_expert_project_strict(const unsigned long long *ptrs,
                                         const u32 *route_map,
                                         const float *input, float *out,
                                         u32 columns, u32 rows, u32 top_k,
                                         u32 kind, u32 per_route_input) {
    const u32 idx = block_y();
    const u32 route = route_map != nullptr ? route_map[idx] : idx;
    const u32 src_idx = per_route_input != 0u ? idx : (route / top_k);
    const u32 dst_idx = per_route_input != 0u ? route : idx;
    const u8 *weights = reinterpret_cast<const u8 *>(ptrs[idx]);
    const float *x = input + static_cast<u64>(src_idx) * columns;
    float *y = out + static_cast<u64>(dst_idx) * rows;

    if (kind == 8u) {
        // Raw GGUF Q8_0 (34 bytes per 32 elements)
        const u32 tid = thread_x();
        const u32 row = block_x() * 4u + (tid >> 5);
        const u32 lane = tid & 31u;
        if (row >= rows) return;
        const u32 blocks = columns / 32u;
        const u8 *rp = weights + static_cast<u64>(row) * blocks * 34u;
        float acc = 0.0f;
        for (u32 b = 0; b < blocks; ++b) {
            const u8 *blk = rp + static_cast<u64>(b) * 34u;
            const float d = half_value(encoded_u16(blk));
            const i8 q = static_cast<i8>(blk[2u + lane]);
            acc += (static_cast<float>(q) * d) * x[b * 32u + lane];
        }
        acc = warp_sum(acc);
        if (lane == 0u) y[row] = acc;
        return;
    }
    project_encoded_tile(weights, x, y, columns, rows, kind, block_x());
}

// Weighted reduction of `top_k` routed expert outputs into `[count, width]`.
// Grid: [ceil(count * width / 256), 1, 1], Block: [256, 1, 1].
KERNEL void routed_expert_reduce(const float *projected, const float *route_weights,
                                 float *out, u32 width, u32 count, u32 top_k) {
    const u32 idx = block_x() * block_size() + thread_x();
    if (idx >= count * width) return;
    const u32 t = idx / width;
    const u32 col = idx % width;
    const float *w = route_weights + static_cast<u64>(t) * top_k;
    const float *base = projected + static_cast<u64>(t) * top_k * width + col;
    float sum = 0.0f;
    for (u32 k = 0; k < top_k; ++k) {
        sum += base[static_cast<u64>(k) * width] * w[k];
    }
    out[idx] = sum;
}
