// Balanced MoE routed INT8 Tensor-Core GEMM (Q4_K panels, Q8_0, Q5_0)
// prefill using single-pass row-wise Q8_1 quantization and 32-token expert tiles
// (4x fewer weight reads per expert than 8-token octets, 4-warp parallel B loads).
#pragma once
#include "projection/balanced_mmq.cuh"

// Single-pass row-wise Q8_1 quantizer: quantizes rows_in x columns F32 into
// digits[row, block, 32] (i8), scales[row, block] (f32), sums[row, block] (f32).
// Grid: [ceil(rows_in * (columns / 32) / 8), 1, 1], Block: 256 (8 warps).
KERNEL void pack_q8_1_rows(const float *input, u8 *digits, float *scales, float *sums,
                           u32 columns, u32 rows_in) {
    const u32 blocks = columns / 32;
    const u32 item = block_x() * 8 + (thread_x() >> 5);
    if (item >= rows_in * blocks) return;

    const u32 lane = thread_x() & 31;
    const float v = input[static_cast<u64>(item) * 32 + lane];
    float amax = v < 0.0f ? -v : v;
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        const float oa = shuffle_xor(amax, bit);
        amax = oa > amax ? oa : amax;
    }

    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int r = int8_round_small(v * inv);
    if (r > 127) r = 127;
    if (r < -127) r = -127;
    digits[static_cast<u64>(item) * 32 + lane] = static_cast<u8>(static_cast<i8>(r));

    int q_sum = r;
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        q_sum += static_cast<int>(int8_shuffle_xor(static_cast<u32>(q_sum), bit));
    }
    if (lane == 0) {
        scales[item] = scale;
        sums[item] = scale * static_cast<float>(q_sum);
    }
}

// Balanced routed Q4_K panel x Q8_1 Tensor-Core GEMM for MoE gate + up projections.
// Each CTA handles up to 64 tokens (8 octets) x 128 output rows (8 warps x 16 rows)
// with a 2-slot double-buffered B ring (1 barrier/k-block) and TF32 min terms.
// Grid: [ceil(rows/128) * 2, max_groups, 1], Block: 256.
KERNEL __attribute__((launch_bounds(256, 3))) void mmq_routed_q4_k(
                            const unsigned long long *table,
                            const u8 *act_digits, const float *act_scales, const float *act_sums,
                            float *gate, float *up, const u32 *plan,
                            u32 columns, u32 rows, u32 count, u32 max_groups) {
    SHARED u32 sh_b[2][8][2][32];
    SHARED float sh_b_sc[2][8][8];
    SHARED u32 sh_b_sum_lo[8][32];
    SHARED u32 sh_b_sum_hi[8][32];
    SHARED u32 sh_route[64];

    const u32 routes = count * 8;
    const u32 grp = block_y();
    if (grp >= plan[routes + 3 * max_groups]) return;

    const u32 *desc = plan + routes + 3 * grp;
    const u32 expert = desc[0];
    const u32 start = desc[1];
    const u32 len = desc[2];
    const u32 rg_blocks = (rows + 127) / 128;
    const u32 role = block_x() / rg_blocks;
    const u32 rg_cta = (block_x() % rg_blocks) * 8;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 rg_me = rg_cta + warp;
    const u32 total_rg = rows / 16;
    const u32 rg_ld = rg_me < total_rg ? rg_me : rg_cta;

    if (tid < 64) {
        sh_route[tid] = tid < len ? plan[start + tid] : 0;
    }
    barrier();

    const u8 *q4_tiles = reinterpret_cast<const u8 *>(table[role * 64 + expert]);
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;
    const u32 slot = warp * 8 + group;
    float acc[8][4] = {};

    for (u32 sb = 0; sb < superblocks; ++sb) {
        const u8 *tile = q4_tiles + (static_cast<u64>(rg_ld) * superblocks + sb) * Q4_TILE_BYTES;
        {
            const u32 s_slot = tid >> 2;
            const u32 s_g = tid & 3;
            const u32 s_ni = s_slot >> 3;
            const u32 s_lt = s_slot & 7;
            if (s_slot < len) {
                const u64 s_base = static_cast<u64>(sh_route[s_slot] >> 3) * blocks + sb * 8;
                sh_b_sum_lo[s_ni][s_lt * 4 + s_g] = cvt_tf32(act_sums[s_base + s_g]);
                sh_b_sum_hi[s_ni][s_lt * 4 + s_g] = cvt_tf32(act_sums[s_base + s_g + 4]);
            } else {
                sh_b_sum_lo[s_ni][s_lt * 4 + s_g] = 0;
                sh_b_sum_hi[s_ni][s_lt * 4 + s_g] = 0;
            }
            const float m0 = half_value(*reinterpret_cast<const u16 *>(tile + 2050 + group * 4));
            const float m1 = half_value(*reinterpret_cast<const u16 *>(tile + 2050 + (group + 8) * 4));
            const u16 *fac = reinterpret_cast<const u16 *>(tile + 2112);
            const u32 neg_am[4] = {
                cvt_tf32(-m0 * static_cast<float>((fac[part * 16 + group] >> 6) & 63u)),
                cvt_tf32(-m1 * static_cast<float>((fac[part * 16 + group + 8] >> 6) & 63u)),
                cvt_tf32(-m0 * static_cast<float>((fac[(part + 4) * 16 + group] >> 6) & 63u)),
                cvt_tf32(-m1 * static_cast<float>((fac[(part + 4) * 16 + group + 8] >> 6) & 63u)),
            };
            barrier();
            #pragma unroll
            for (u32 ni = 0; ni < 8; ++ni) {
                const u32 bs_tf[2] = {sh_b_sum_lo[ni][lane], sh_b_sum_hi[ni][lane]};
                mma_tf32_m16n8k8(acc[ni], neg_am, bs_tf);
            }
        }

        const float d0 = half_value(*reinterpret_cast<const u16 *>(tile + 2048 + group * 4));
        const float d1 = half_value(*reinterpret_cast<const u16 *>(tile + 2048 + (group + 8) * 4));
        #pragma unroll 1
        for (u32 pair = 0; pair < 4; ++pair) {
            u32 raw[4];
            int8_load4(tile + pair * 512 + lane * 16, raw);

            #pragma unroll 1
            for (u32 half = 0; half < 2; ++half) {
                const u32 g = pair * 2 + half;
                const u32 b = sb * 8 + g;
                const u32 s = b & 1;
                const u32 shift = half * 4;

                if (slot < len) {
                    const u64 item = static_cast<u64>(sh_route[slot] >> 3) * blocks + b;
                    sh_b[s][warp][0][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
                    sh_b[s][warp][1][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
                    if (part == 0) sh_b_sc[s][warp][group] = act_scales[item];
                } else {
                    sh_b[s][warp][0][lane] = 0;
                    sh_b[s][warp][1][lane] = 0;
                    if (part == 0) sh_b_sc[s][warp][group] = 0.0f;
                }

                const u32 a[4] = {
                    (raw[0] >> shift) & 0x0f0f0f0fu, (raw[1] >> shift) & 0x0f0f0f0fu,
                    (raw[2] >> shift) & 0x0f0f0f0fu, (raw[3] >> shift) & 0x0f0f0f0fu
                };
                const u16 *fac = reinterpret_cast<const u16 *>(tile + 2112);
                const float as0 = d0 * static_cast<float>(fac[g * 16 + group] & 63u);
                const float as1 = d1 * static_cast<float>(fac[g * 16 + group + 8] & 63u);
                barrier();

                #pragma unroll
                for (u32 ni = 0; ni < 8; ++ni) {
                    const u32 bf[2] = {sh_b[s][ni][0][lane], sh_b[s][ni][1][lane]};
                    const float bs0 = sh_b_sc[s][ni][part * 2];
                    const float bs1 = sh_b_sc[s][ni][part * 2 + 1];
                    int d[4];
                    mma_s8_m16n8k32(d, a, bf);
                    acc[ni][0] += static_cast<float>(d[0]) * (as0 * bs0);
                    acc[ni][1] += static_cast<float>(d[1]) * (as0 * bs1);
                    acc[ni][2] += static_cast<float>(d[2]) * (as1 * bs0);
                    acc[ni][3] += static_cast<float>(d[3]) * (as1 * bs1);
                }
            }
        }
    }

    float *dst = role != 0 ? up : gate;
    const u32 r0 = rg_me * 16 + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 8; ++ni) {
        const u32 s0 = ni * 8 + part * 2;
        const u32 s1 = s0 + 1;
        if (r0 < rows && s0 < len) dst[static_cast<u64>(sh_route[s0]) * rows + r0] = acc[ni][0];
        if (r0 < rows && s1 < len) dst[static_cast<u64>(sh_route[s1]) * rows + r0] = acc[ni][1];
        if (r1 < rows && s0 < len) dst[static_cast<u64>(sh_route[s0]) * rows + r1] = acc[ni][2];
        if (r1 < rows && s1 < len) dst[static_cast<u64>(sh_route[s1]) * rows + r1] = acc[ni][3];
    }
}

// Balanced routed Q8_0 x Q8_1 Tensor-Core GEMM for MoE down projection (64 tokens/CTA).
// Grid: [ceil(rows/128), max_groups, 1], Block: 256 (8 warps x 16 rows).
KERNEL __attribute__((launch_bounds(256, 3))) void mmq_routed_q8_0(
                            const unsigned long long *table,
                            const u8 *act_digits, const float *act_scales,
                            float *out, const u32 *plan,
                            u32 columns, u32 rows, u32 count, u32 max_groups, u32 role) {
    SHARED u32 sh_b[2][8][2][32];
    SHARED float sh_b_sc[2][8][8];
    SHARED u32 sh_route[64];

    const u32 routes = count * 8;
    const u32 grp = block_y();
    if (grp >= plan[routes + 3 * max_groups]) return;

    const u32 *desc = plan + routes + 3 * grp;
    const u32 expert = desc[0];
    const u32 start = desc[1];
    const u32 len = desc[2];
    const u32 rg_cta = block_x() * 8;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 rg_me = rg_cta + warp;
    const u32 total_rg = (rows + 15) / 16;
    const u32 rg_ld = rg_me < total_rg ? rg_me : rg_cta;

    if (tid < 64) {
        sh_route[tid] = tid < len ? plan[start + tid] : 0;
    }
    barrier();

    const u8 *weights = reinterpret_cast<const u8 *>(table[role * 64 + expert]);
    const u64 padded_rows = static_cast<u64>(total_rg) * 16;
    const u16 *w_scales = reinterpret_cast<const u16 *>(weights + padded_rows * columns);
    const u32 blocks = columns / 32;
    const u32 slot = warp * 8 + group;
    const bool active_slot = slot < len;
    const u32 slot_route = active_slot ? (role == 2 ? sh_route[slot] : (sh_route[slot] >> 3)) : 0;
    float acc[8][4] = {};

    for (u32 b = 0; b < blocks; ++b) {
        const u32 s = b & 1;
        if (active_slot) {
            const u64 item = static_cast<u64>(slot_route) * blocks + b;
            sh_b[s][warp][0][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
            sh_b[s][warp][1][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
            if (part == 0) sh_b_sc[s][warp][group] = act_scales[item];
        } else {
            sh_b[s][warp][0][lane] = 0;
            sh_b[s][warp][1][lane] = 0;
            if (part == 0) sh_b_sc[s][warp][group] = 0.0f;
        }
        const u64 tile = static_cast<u64>(rg_ld) * blocks + b;
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        const u32 ws = reinterpret_cast<const u32 *>(w_scales)[tile * 8 + group];
        const float as0 = half_value(static_cast<u16>(ws & 0xffffu));
        const float as1 = half_value(static_cast<u16>(ws >> 16));
        barrier();

        #pragma unroll
        for (u32 ni = 0; ni < 8; ++ni) {
            const u32 bf[2] = {sh_b[s][ni][0][lane], sh_b[s][ni][1][lane]};
            const float bs0 = sh_b_sc[s][ni][part * 2];
            const float bs1 = sh_b_sc[s][ni][part * 2 + 1];
            int d[4];
            mma_s8_m16n8k32(d, a, bf);
            acc[ni][0] += static_cast<float>(d[0]) * (as0 * bs0);
            acc[ni][1] += static_cast<float>(d[1]) * (as0 * bs1);
            acc[ni][2] += static_cast<float>(d[2]) * (as1 * bs0);
            acc[ni][3] += static_cast<float>(d[3]) * (as1 * bs1);
        }
    }

    const u32 r0 = rg_me * 16 + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 8; ++ni) {
        const u32 s0 = ni * 8 + part * 2;
        const u32 s1 = s0 + 1;
        if (r0 < rows && s0 < len) out[static_cast<u64>(sh_route[s0]) * rows + r0] = acc[ni][0];
        if (r0 < rows && s1 < len) out[static_cast<u64>(sh_route[s1]) * rows + r0] = acc[ni][1];
        if (r1 < rows && s0 < len) out[static_cast<u64>(sh_route[s0]) * rows + r1] = acc[ni][2];
        if (r1 < rows && s1 < len) out[static_cast<u64>(sh_route[s1]) * rows + r1] = acc[ni][3];
    }
}

// Balanced routed Q5_0 x Q8_1 Tensor-Core GEMM for MoE down projection (64 tokens/CTA).
// Grid: [ceil(rows/128), max_groups, 1], Block: 256 (8 warps x 16 rows).
KERNEL __attribute__((launch_bounds(256, 3))) void mmq_routed_q5_0(
                            const unsigned long long *table,
                            const u8 *act_digits, const float *act_scales,
                            float *out, const u32 *plan,
                            u32 columns, u32 rows, u32 count, u32 max_groups) {
    SHARED u32 sh_b[2][8][2][32];
    SHARED float sh_b_sc[2][8][8];
    SHARED u32 sh_route[64];

    const u32 routes = count * 8;
    const u32 grp = block_y();
    if (grp >= plan[routes + 3 * max_groups]) return;

    const u32 *desc = plan + routes + 3 * grp;
    const u32 expert = desc[0];
    const u32 start = desc[1];
    const u32 len = desc[2];
    const u32 rg_cta = block_x() * 8;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 rg_me = rg_cta + warp;
    const u32 r0 = rg_me * 16 + group;
    const u32 r1 = r0 + 8;

    if (tid < 64) {
        sh_route[tid] = tid < len ? plan[start + tid] : 0;
    }
    barrier();

    const u8 *weights = reinterpret_cast<const u8 *>(table[2 * 64 + expert]);
    const u32 blocks = columns / 32;
    const u64 row_stride = static_cast<u64>(blocks) * 22;
    const u8 *row0_ptr = weights + static_cast<u64>(r0 < rows ? r0 : 0) * row_stride;
    const u8 *row1_ptr = weights + static_cast<u64>(r1 < rows ? r1 : 0) * row_stride;
    const u32 slot = warp * 8 + group;
    const bool active_slot = slot < len;
    const u32 slot_route = active_slot ? sh_route[slot] : 0;
    float acc[8][4] = {};

    for (u32 b = 0; b < blocks; ++b) {
        const u32 s = b & 1;
        if (active_slot) {
            const u64 item = static_cast<u64>(slot_route) * blocks + b;
            sh_b[s][warp][0][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + part * 4);
            sh_b[s][warp][1][lane] = *reinterpret_cast<const u32 *>(act_digits + item * 32 + 16 + part * 4);
            if (part == 0) sh_b_sc[s][warp][group] = act_scales[item];
        } else {
            sh_b[s][warp][0][lane] = 0;
            sh_b[s][warp][1][lane] = 0;
            if (part == 0) sh_b_sc[s][warp][group] = 0.0f;
        }
        const u8 *b0 = row0_ptr + b * 22;
        const u8 *b1 = row1_ptr + b * 22;
        u32 a[4];
        load_q5_0_pair(b0, part, a[0], a[2]);
        load_q5_0_pair(b1, part, a[1], a[3]);
        const float as0 = half_value(encoded_u16(b0));
        const float as1 = half_value(encoded_u16(b1));
        barrier();

        #pragma unroll
        for (u32 ni = 0; ni < 8; ++ni) {
            const u32 bf[2] = {sh_b[s][ni][0][lane], sh_b[s][ni][1][lane]};
            const float bs0 = sh_b_sc[s][ni][part * 2];
            const float bs1 = sh_b_sc[s][ni][part * 2 + 1];
            int d[4];
            mma_s8_m16n8k32(d, a, bf);
            acc[ni][0] += static_cast<float>(d[0]) * (as0 * bs0);
            acc[ni][1] += static_cast<float>(d[1]) * (as0 * bs1);
            acc[ni][2] += static_cast<float>(d[2]) * (as1 * bs0);
            acc[ni][3] += static_cast<float>(d[3]) * (as1 * bs1);
        }
    }

    #pragma unroll
    for (u32 ni = 0; ni < 8; ++ni) {
        const u32 s0 = ni * 8 + part * 2;
        const u32 s1 = s0 + 1;
        if (r0 < rows && s0 < len) out[static_cast<u64>(sh_route[s0]) * rows + r0] = acc[ni][0];
        if (r0 < rows && s1 < len) out[static_cast<u64>(sh_route[s1]) * rows + r0] = acc[ni][1];
        if (r1 < rows && s0 < len) out[static_cast<u64>(sh_route[s0]) * rows + r1] = acc[ni][2];
        if (r1 < rows && s1 < len) out[static_cast<u64>(sh_route[s1]) * rows + r1] = acc[ni][3];
    }
}

// Balanced routed BF16 Tensor-Core GEMM (`mma.sync.m16n8k16.f32.bf16`) for MoE
// prefill/batching (`count >= 3`). Reads each BF16 expert once per 64-route group.
// `down == 0`: grid `[ceil(rows/64) * 2, max_groups, 1]` (role 0 -> gate, 1 -> up; input indexed by `route >> 3`).
// `down == 1`: grid `[ceil(rows/64), max_groups, 1]` (role 2 -> out; input indexed by `route`).
// Block: 256 (8 warps: 4 row-tiles x 2 route-tiles of 32 routes = 4 x n=8).
KERNEL void mm_routed_bf16(const unsigned long long *table, const float *input,
                           float *out0, float *out1, const u32 *plan,
                           u32 columns, u32 rows, u32 count, u32 max_groups, u32 down) {
    SHARED u32 sh_w[64][9];
    SHARED u32 sh_x[64][9];
    SHARED u32 sh_route[64];

    const u32 routes = count * 8u;
    const u32 grp = block_y();
    if (grp >= plan[routes + 3u * max_groups]) return;

    const u32 *desc = plan + routes + 3u * grp;
    const u32 expert = desc[0];
    const u32 start = desc[1];
    const u32 len = desc[2];
    const u32 r_blocks = (rows + 63u) / 64u;
    const u32 role = down ? 2u : (block_x() / r_blocks);
    const u32 row_base = (down ? block_x() : (block_x() % r_blocks)) * 64u;
    float *out = (down || role == 0u) ? out0 : out1;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wy = warp >> 1;      // 0..3 -> 16 rows each
    const u32 wx = warp & 1u;      // 0..1 -> 32 routes each (4 x n=8)
    const u32 group = lane >> 2;   // 0..7
    const u32 t4 = lane & 3u;      // 0..3

    if (tid < 64u) {
        sh_route[tid] = tid < len ? plan[start + tid] : 0u;
    }
    barrier();

    const u32 *w_bf16 = reinterpret_cast<const u32 *>(table[role * 64u + expert]);
    const u32 col_pairs = columns / 2u;
    float acc[4][4] = {};

    const u32 l_row = tid >> 2;       // 0..63
    const u32 l_p2 = (tid & 3u) * 2u; // 0, 2, 4, 6 (pairs of bf16 -> 4 cols/thread)

    for (u32 kb = 0u; kb < columns; kb += 16u) {
        const u32 g_row = row_base + l_row;
        const u32 p_off = (kb >> 1) + l_p2;
        if (g_row < rows) {
            const u64 wp = static_cast<u64>(g_row) * col_pairs + p_off;
            sh_w[l_row][l_p2 + 0u] = w_bf16[wp + 0u];
            sh_w[l_row][l_p2 + 1u] = w_bf16[wp + 1u];
        } else {
            sh_w[l_row][l_p2 + 0u] = 0u;
            sh_w[l_row][l_p2 + 1u] = 0u;
        }
        if (l_row < len) {
            const u32 src_idx = down ? sh_route[l_row] : (sh_route[l_row] >> 3);
            const float *xp = input + static_cast<u64>(src_idx) * columns + kb + l_p2 * 2u;
            sh_x[l_row][l_p2 + 0u] = cvt_bf16x2(xp[0], xp[1]);
            sh_x[l_row][l_p2 + 1u] = cvt_bf16x2(xp[2], xp[3]);
        } else {
            sh_x[l_row][l_p2 + 0u] = 0u;
            sh_x[l_row][l_p2 + 1u] = 0u;
        }
        barrier();

        const u32 r0 = wy * 16u + group;
        const u32 r1 = r0 + 8u;
        u32 a[4];
        a[0] = sh_w[r0][t4];
        a[1] = sh_w[r1][t4];
        a[2] = sh_w[r0][t4 + 4u];
        a[3] = sh_w[r1][t4 + 4u];
        #pragma unroll
        for (u32 ni = 0u; ni < 4u; ++ni) {
            const u32 rn = wx * 32u + ni * 8u + group;
            u32 b[2];
            b[0] = sh_x[rn][t4];
            b[1] = sh_x[rn][t4 + 4u];
            mma_bf16_m16n8k16(acc[ni], a, b);
        }
        barrier();
    }

    const u32 out_r0 = row_base + wy * 16u + group;
    const u32 out_r1 = out_r0 + 8u;
    #pragma unroll
    for (u32 ni = 0u; ni < 4u; ++ni) {
        const u32 s0 = wx * 32u + ni * 8u + t4 * 2u;
        const u32 s1 = s0 + 1u;
        if (s0 < len) {
            const u64 o0 = static_cast<u64>(sh_route[s0]) * rows;
            if (out_r0 < rows) out[o0 + out_r0] = acc[ni][0];
            if (out_r1 < rows) out[o0 + out_r1] = acc[ni][2];
        }
        if (s1 < len) {
            const u64 o1 = static_cast<u64>(sh_route[s1]) * rows;
            if (out_r0 < rows) out[o1 + out_r0] = acc[ni][1];
            if (out_r1 < rows) out[o1 + out_r1] = acc[ni][3];
        }
    }
}
