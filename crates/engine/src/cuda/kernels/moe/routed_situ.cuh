// Generic sigmoid+bias top-K MoE router and SiTU-activated routed MoE kernels
// supporting optional per-expert gate_up/down F32 scales (for NVFP4 / Q8_0 / IQ).
#pragma once
#include "elementwise/attn_res.cuh"
#include "moe/routed_generic_dp4a_bucket.cuh"
#include "moe/routed_generic_tc.cuh"

DEVICE float situ_f32(float g, float u, float beta1, float beta2) {
    const float hg = beta1 * tanh_f32(g / beta1) * sigmoid(g);
    const float hu = beta2 * tanh_f32(u / beta2);
    return hg * hu;
}

// Generic MoE router: `probs = sigmoid(logits)`, select top-K by `probs + bias`
// (smaller expert ID wins ties), normalize selected unbiased `probs` to sum 1,
// multiply by `weights_scale`, and optionally fold `down_scales[expert_id]`.
// Grid: [count, 1, 1], Block: [256, 1, 1].
KERNEL void moe_sigmoid_bias_topk_routes(const float *logits, const float *bias,
                                         const float *down_scales,
                                         u32 *route_ids, float *route_weights,
                                         u32 count, u32 num_experts, u32 top_k,
                                         float weights_scale) {
    SHARED float probs[256];
    SHARED float sel[256];
    const u32 t = block_x();
    const u32 tid = thread_x();
    if (t >= count) return;

    const float *row = logits + static_cast<unsigned long long>(t) * num_experts;
    if (tid < num_experts) {
        const float p = sigmoid(row[tid]);
        probs[tid] = p;
        sel[tid] = p + (bias != nullptr ? bias[tid] : 0.0f);
    }
    barrier();

    if (tid == 0u) {
        u32 *dst_ids = route_ids + static_cast<unsigned long long>(t) * top_k;
        float *dst_w = route_weights + static_cast<unsigned long long>(t) * top_k;
        float sum_w = 0.0f;
        for (u32 k = 0u; k < top_k; ++k) {
            float best_s = negative_infinity();
            u32 best_id = 0u;
            for (u32 i = 0u; i < num_experts; ++i) {
                const float s = sel[i];
                if (s > best_s) {
                    best_s = s;
                    best_id = i;
                }
            }
            dst_ids[k] = best_id;
            dst_w[k] = probs[best_id];
            sel[best_id] = negative_infinity();
            sum_w += probs[best_id];
        }
        const float inv = weights_scale / (sum_w + 1e-20f);
        for (u32 k = 0u; k < top_k; ++k) {
            const float ds = down_scales != nullptr ? down_scales[dst_ids[k]] : 1.0f;
            dst_w[k] *= inv * ds;
        }
    }
}

// Elementwise SiTU activation for strict F32 path (applies optional per-route `gu_scales`).
// `gates[idx * inner + c] = situ_f32(gates * sc, up * sc, beta1, beta2)`.
// Grid: [ceil(batch_routes * inner / 256), 1, 1], Block: [256, 1, 1].
KERNEL void routed_situ_activate(float *gates, const float *up, const float *route_scales,
                                 u32 batch_routes, u32 inner, float beta1, float beta2) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= batch_routes * inner) return;
    const u32 idx = i / inner;
    const float sc = route_scales != nullptr ? route_scales[idx] : 1.0f;
    gates[i] = situ_f32(gates[i] * sc, up[i] * sc, beta1, beta2);
}

// Single-route dp4a gate + up + SiTU (supports optional per-route `route_scales`).
// Grid: [ceil(inner / 4), batch_routes, 1], Block: [128, 1, 1].
KERNEL void routed_expert_gate_up_situ_dp4a(const unsigned long long *gate_ptrs,
                                            const unsigned long long *up_ptrs,
                                            const u32 *route_map, const float *route_scales,
                                            const u8 *act_digits, const float *act_scales,
                                            const float *act_sums, float *out,
                                            u32 columns, u32 inner, u32 top_k, u32 kind,
                                            float beta1, float beta2) {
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
    const float sc = route_scales != nullptr ? route_scales[idx] : 1.0f;
    const float g = raw_row_dot_dp4a(g_mat, row, columns, kind, ad, asc, asm_, s_grid, lane) * sc;
    const float u = raw_row_dot_dp4a(u_mat, row, columns, kind, ad, asc, asm_, s_grid, lane) * sc;
    if (lane == 0u) {
        out[static_cast<u64>(idx) * inner + row] = situ_f32(g, u, beta1, beta2);
    }
}

template<int M>
DEVICE __attribute__((always_inline)) void bucket_situ_body(
    const u8 *g_mat, const u8 *u_mat, float sc, u32 row, u32 columns, u32 inner, u32 kind,
    const u32 *route_map, u32 off, u32 top_k,
    const u8 *act_digits, const float *act_scales, const float *act_sums,
    const u32 *s_grid, u32 lane, float beta1, float beta2, float *out) {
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
            out[static_cast<u64>(off + j) * inner + row] =
                situ_f32(gv[j] * sc, uv[j] * sc, beta1, beta2);
        }
    }
}

// Expert-bucketed dp4a gate + up + SiTU for 1..=4 routes per expert group.
// Grid: [ceil(inner / 4), num_groups, 1], Block: [128, 1, 1].
KERNEL void routed_expert_bucket_gate_up_situ_dp4a(
    const unsigned long long *gate_ptrs, const unsigned long long *up_ptrs,
    const u32 *group_meta, const u32 *route_map, const float *group_scales,
    const u8 *act_digits, const float *act_scales, const float *act_sums,
    float *out, u32 columns, u32 inner, u32 top_k, u32 kind, float beta1, float beta2) {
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
    const float sc = group_scales != nullptr ? group_scales[g] : 1.0f;
    if (m == 1u) {
        bucket_situ_body<1>(g_mat, u_mat, sc, row, columns, inner, kind, route_map, off, top_k,
                            act_digits, act_scales, act_sums, s_grid, lane, beta1, beta2, out);
    } else if (m == 2u) {
        bucket_situ_body<2>(g_mat, u_mat, sc, row, columns, inner, kind, route_map, off, top_k,
                            act_digits, act_scales, act_sums, s_grid, lane, beta1, beta2, out);
    } else if (m == 3u) {
        bucket_situ_body<3>(g_mat, u_mat, sc, row, columns, inner, kind, route_map, off, top_k,
                            act_digits, act_scales, act_sums, s_grid, lane, beta1, beta2, out);
    } else {
        bucket_situ_body<4>(g_mat, u_mat, sc, row, columns, inner, kind, route_map, off, top_k,
                            act_digits, act_scales, act_sums, s_grid, lane, beta1, beta2, out);
    }
}

// Grouped fused gate + up + SiTU TF32 Tensor-Core kernel (BM=32, BN=64, BK=32).
// Grid: [ceil(inner / 32), num_groups, 1], Block: [256, 1, 1].
KERNEL __attribute__((launch_bounds(256, 4))) void routed_expert_tc_gate_up_situ(
    const unsigned long long *gate_ptrs, const unsigned long long *up_ptrs,
    const u32 *group_meta, const u32 *route_map, const float *group_scales,
    const float *act, float *out,
    u32 columns, u32 inner, u32 top_k, u32 gate_kind, u32 up_kind,
    float beta1, float beta2) {
    SHARED u32 sh_g[32][36];
    SHARED u32 sh_u[32][36];
    SHARED float sh_b[64][36];
    SHARED float sh_gs[32];
    SHARED float sh_us[32];
    SHARED u32 sh_tok[64];
    SHARED u32 s_grid[512];

    const u32 grp = block_y();
    const u32 off = group_meta[grp * 2u];
    const u32 m = group_meta[grp * 2u + 1u];
    if (m == 0u) return;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row0 = block_x() * 32u;

    if (gate_kind == 18u || up_kind == 18u) {
        s_grid[tid] = IQ3XXS_GRID[tid];
    } else if (gate_kind == 21u || up_kind == 21u) {
        s_grid[tid] = IQ3S_GRID[tid];
        s_grid[tid + 256u] = IQ3S_GRID[tid + 256u];
    }
    if (tid < 64u) {
        sh_tok[tid] = tid < m ? (route_map[off + tid] / top_k) : 0u;
    }
    barrier();

    const u8 *g_mat = reinterpret_cast<const u8 *>(gate_ptrs[grp]);
    const u8 *u_mat = reinterpret_cast<const u8 *>(up_ptrs[grp]);
    const float sc = group_scales != nullptr ? group_scales[grp] : 1.0f;

    const u32 warp_m = (warp >> 2) * 16u;
    const u32 warp_n = (warp & 3u) * 16u;
    const u32 g_id = lane >> 2;
    const u32 t_id = lane & 3u;

    float ga[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float ua[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const bool is_up = tid >= 128u;
    const u32 w_tid = tid & 127u;
    const u32 w_row = w_tid >> 2;
    const u32 w_q = w_tid & 3u;
    const u32 b_row_base = tid >> 2;
    const u32 b_k = (tid & 3u) * 8u;

    for (u32 k0 = 0u; k0 < columns; k0 += 32u) {
        const u32 gr = row0 + w_row;
        if (gr < inner) {
            const u8 *mat = is_up ? u_mat : g_mat;
            const u32 kind = is_up ? up_kind : gate_kind;
            u32 *dst = is_up ? &sh_u[w_row][w_q * 8u] : &sh_g[w_row][w_q * 8u];
            const float s = load_raw_gguf_tf32x8(mat, gr, columns, k0, w_q, kind, s_grid, dst);
            if (w_q == 0u) {
                if (is_up) sh_us[w_row] = s; else sh_gs[w_row] = s;
            }
        } else {
            u32 *dst = is_up ? &sh_u[w_row][w_q * 8u] : &sh_g[w_row][w_q * 8u];
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) dst[j] = 0u;
            if (w_q == 0u) {
                if (is_up) sh_us[w_row] = 0.0f; else sh_gs[w_row] = 0.0f;
            }
        }

        if (b_row_base < m) {
            const float *src = act + static_cast<u64>(sh_tok[b_row_base]) * columns + k0 + b_k;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) sh_b[b_row_base][b_k + j] = src[j];
        } else {
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) sh_b[b_row_base][b_k + j] = 0.0f;
        }
        barrier();

        float gb[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float ub[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (u32 ks = 0u; ks < 32u; ks += 8u) {
            const u32 ag[4] = {
                sh_g[warp_m + g_id][ks + t_id],
                sh_g[warp_m + g_id + 8u][ks + t_id],
                sh_g[warp_m + g_id][ks + t_id + 4u],
                sh_g[warp_m + g_id + 8u][ks + t_id + 4u],
            };
            const u32 au[4] = {
                sh_u[warp_m + g_id][ks + t_id],
                sh_u[warp_m + g_id + 8u][ks + t_id],
                sh_u[warp_m + g_id][ks + t_id + 4u],
                sh_u[warp_m + g_id + 8u][ks + t_id + 4u],
            };
            #pragma unroll
            for (u32 ni = 0u; ni < 2u; ++ni) {
                const u32 n_col = warp_n + ni * 8u + g_id;
                const float f0 = sh_b[n_col][ks + t_id];
                const float f1 = sh_b[n_col][ks + t_id + 4u];
                const u32 b0 = cvt_tf32(f0);
                const u32 b1 = cvt_tf32(f1);
                const u32 b_hi[2] = {b0, b1};
                const u32 b_lo[2] = {cvt_tf32(f0 - bits_to_float(b0)), cvt_tf32(f1 - bits_to_float(b1))};
                mma_tf32_m16n8k8(gb[ni], ag, b_hi);
                mma_tf32_m16n8k8(gb[ni], ag, b_lo);
                mma_tf32_m16n8k8(ub[ni], au, b_hi);
                mma_tf32_m16n8k8(ub[ni], au, b_lo);
            }
        }
        const float gs0 = sh_gs[warp_m + g_id];
        const float gs1 = sh_gs[warp_m + g_id + 8u];
        const float us0 = sh_us[warp_m + g_id];
        const float us1 = sh_us[warp_m + g_id + 8u];
        #pragma unroll
        for (u32 ni = 0u; ni < 2u; ++ni) {
            ga[ni][0] += gb[ni][0] * gs0; ga[ni][1] += gb[ni][1] * gs0;
            ga[ni][2] += gb[ni][2] * gs1; ga[ni][3] += gb[ni][3] * gs1;
            ua[ni][0] += ub[ni][0] * us0; ua[ni][1] += ub[ni][1] * us0;
            ua[ni][2] += ub[ni][2] * us1; ua[ni][3] += ub[ni][3] * us1;
        }
        barrier();
    }

    const u32 r0 = row0 + warp_m + g_id;
    const u32 r1 = r0 + 8u;
    #pragma unroll
    for (u32 ni = 0u; ni < 2u; ++ni) {
        const u32 c0 = warp_n + ni * 8u + t_id * 2u;
        const u32 c1 = c0 + 1u;
        if (r0 < inner && c0 < m) out[static_cast<u64>(off + c0) * inner + r0] = situ_f32(ga[ni][0] * sc, ua[ni][0] * sc, beta1, beta2);
        if (r0 < inner && c1 < m) out[static_cast<u64>(off + c1) * inner + r0] = situ_f32(ga[ni][1] * sc, ua[ni][1] * sc, beta1, beta2);
        if (r1 < inner && c0 < m) out[static_cast<u64>(off + c0) * inner + r1] = situ_f32(ga[ni][2] * sc, ua[ni][2] * sc, beta1, beta2);
        if (r1 < inner && c1 < m) out[static_cast<u64>(off + c1) * inner + r1] = situ_f32(ga[ni][3] * sc, ua[ni][3] * sc, beta1, beta2);
    }
}

// Device-side zero-sync route planner for single-token fully resident MoE layers
// (`1 <= routes <= 64`, identity-mapped GPU slots `0..num_experts`).
// Resolves per-route gate/up/down pointers, identity `route_map`, and optional
// per-route F32 scales directly on device in exact router selection order.
// Out-of-range route IDs clamp pointer addressing to slot 0 and poison
// `route_weights[r]` (and `dst_scales[r]` if present) with NaN.
// Grid: [1, 1, 1], Block: [32, 1, 1].
KERNEL void plan_resident_routes(const u32 *route_ids,
                                 float *route_weights,
                                 unsigned long long pool_base,
                                 unsigned long long slot_bytes,
                                 unsigned long long up_off,
                                 unsigned long long down_off,
                                 u32 routes,
                                 u32 num_experts,
                                 const float *src_scales,
                                 unsigned long long *gate_ptrs,
                                 unsigned long long *up_ptrs,
                                 unsigned long long *down_ptrs,
                                 u32 *route_map,
                                 float *dst_scales) {
    for (u32 r = thread_x(); r < routes; r += 32u) {
        const u32 e = route_ids[r];
        const bool valid = e < num_experts;
        const u32 safe_e = valid ? e : 0u;
        const unsigned long long base =
            pool_base + static_cast<unsigned long long>(safe_e) * slot_bytes;
        gate_ptrs[r] = base;
        up_ptrs[r] = base + up_off;
        down_ptrs[r] = base + down_off;
        route_map[r] = r;
        if (!valid) {
            route_weights[r] = quiet_nan();
        }
        if (dst_scales != nullptr) {
            dst_scales[r] = (valid && src_scales != nullptr)
                ? src_scales[safe_e]
                : (valid ? 1.0f : quiet_nan());
        }
    }
}
