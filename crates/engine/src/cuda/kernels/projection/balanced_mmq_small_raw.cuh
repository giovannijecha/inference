// Small-M (2 <= count <= 16) K-split INT8 Tensor-Core MMQ kernels for raw GGUF
// Q5_K (176 B / 256 cols) and raw GGUF Q6_K (210 B / 256 cols) on sm_120.
// Grid: [ceil(rows / 16), 1, 1], Block: 128 (4 warps split along K).
// Operates directly on native GGUF rows (zero weight repacking, zero extra VRAM),
// reusing single-pass Q8_1 activations with zero K-loop barriers and zero spills.
#pragma once
#include "projection/balanced_mmq.cuh"
#include "projection/balanced_bf16.cuh"
#include "projection/balanced_decode_raw.cuh"

template <u32 NTG>
DEVICE void mmq_small_q5_k_raw_impl(const u8 *weights, const u8 *act_digits,
                                    const float *act_scales, const float *act_sums,
                                    float *out, u32 columns, u32 rows, u32 count, u32 rg) {
    SHARED float sh_red[4][16][NTG * 8];
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;

    const u32 r0 = rg * 16 + group;
    const u32 r1 = r0 + 8;
    const u32 r0_ld = r0 < rows ? r0 : 0;
    const u32 r1_ld = r1 < rows ? r1 : 0;
    const u8 *row0 = weights + static_cast<u64>(r0_ld) * superblocks * 176;
    const u8 *row1 = weights + static_cast<u64>(r1_ld) * superblocks * 176;

    float acc[NTG][4];
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    for (u32 sb = warp; sb < superblocks; sb += 4) {
        const u8 *blk0 = row0 + static_cast<u64>(sb) * 176;
        const u8 *blk1 = row1 + static_cast<u64>(sb) * 176;
        const float d0 = half_value(*reinterpret_cast<const u16 *>(blk0));
        const float m0 = half_value(*reinterpret_cast<const u16 *>(blk0 + 2));
        const float d1 = half_value(*reinterpret_cast<const u16 *>(blk1));
        const float m1 = half_value(*reinterpret_cast<const u16 *>(blk1 + 2));
        const u32 qh0_lo = *reinterpret_cast<const u32 *>(blk0 + 16 + part * 4);
        const u32 qh0_hi = *reinterpret_cast<const u32 *>(blk0 + 32 + part * 4);
        const u32 qh1_lo = *reinterpret_cast<const u32 *>(blk1 + 16 + part * 4);
        const u32 qh1_hi = *reinterpret_cast<const u32 *>(blk1 + 32 + part * 4);

        #pragma unroll 1
        for (u32 pair = 0; pair < 4; ++pair) {
            const u32 qs0_lo = *reinterpret_cast<const u32 *>(blk0 + 48 + pair * 32 + part * 4);
            const u32 qs0_hi = *reinterpret_cast<const u32 *>(blk0 + 64 + pair * 32 + part * 4);
            const u32 qs1_lo = *reinterpret_cast<const u32 *>(blk1 + 48 + pair * 32 + part * 4);
            const u32 qs1_hi = *reinterpret_cast<const u32 *>(blk1 + 64 + pair * 32 + part * 4);

            #pragma unroll
            for (u32 half = 0; half < 2; ++half) {
                const u32 g = pair * 2 + half;
                const u32 b = sb * 8 + g;
                const u32 shift = half * 4;
                const u32 a[4] = {
                    ((qs0_lo >> shift) & 0x0f0f0f0fu) | (((qh0_lo >> g) & 0x01010101u) << 4),
                    ((qs1_lo >> shift) & 0x0f0f0f0fu) | (((qh1_lo >> g) & 0x01010101u) << 4),
                    ((qs0_hi >> shift) & 0x0f0f0f0fu) | (((qh0_hi >> g) & 0x01010101u) << 4),
                    ((qs1_hi >> shift) & 0x0f0f0f0fu) | (((qh1_hi >> g) & 0x01010101u) << 4),
                };
                u32 sc0, off0, sc1, off1;
                q4_group_factors(blk0 + 4, g, sc0, off0);
                q4_group_factors(blk1 + 4, g, sc1, off1);
                const float as0 = d0 * static_cast<float>(sc0);
                const float as1 = d1 * static_cast<float>(sc1);
                const float sm0 = m0 * static_cast<float>(off0);
                const float sm1 = m1 * static_cast<float>(off1);

                #pragma unroll
                for (u32 tg = 0; tg < NTG; ++tg) {
                    const u64 item = static_cast<u64>(tg) * blocks + b;
                    u32 bf[2];
                    int8_load2(act_digits + item * 256 + lane * 8, bf);
                    const float bs0 = act_scales[item * 8 + part * 2];
                    const float bs1 = act_scales[item * 8 + part * 2 + 1];
                    const float bm0 = act_sums[item * 8 + part * 2];
                    const float bm1 = act_sums[item * 8 + part * 2 + 1];
                    int d[4];
                    mma_s8_m16n8k32(d, a, bf);
                    acc[tg][0] += static_cast<float>(d[0]) * (as0 * bs0) - sm0 * bm0;
                    acc[tg][1] += static_cast<float>(d[1]) * (as0 * bs1) - sm0 * bm1;
                    acc[tg][2] += static_cast<float>(d[2]) * (as1 * bs0) - sm1 * bm0;
                    acc[tg][3] += static_cast<float>(d[3]) * (as1 * bs1) - sm1 * bm1;
                }
            }
        }
    }

    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        sh_red[warp][group][tg * 8 + part * 2] = acc[tg][0];
        sh_red[warp][group][tg * 8 + part * 2 + 1] = acc[tg][1];
        sh_red[warp][group + 8][tg * 8 + part * 2] = acc[tg][2];
        sh_red[warp][group + 8][tg * 8 + part * 2 + 1] = acc[tg][3];
    }
    barrier();
    const u32 n_tok = NTG * 8;
    for (u32 idx = tid; idx < 16 * n_tok; idx += 128) {
        const u32 r = idx / n_tok;
        const u32 tok = idx % n_tok;
        if (rg * 16 + r < rows && tok < count) {
            const float sum = sh_red[0][r][tok] + sh_red[1][r][tok]
                            + sh_red[2][r][tok] + sh_red[3][r][tok];
            out[static_cast<u64>(tok) * rows + rg * 16 + r] = sum;
        }
    }
}

KERNEL void mmq_small_q5_k_raw_t8(const u8 *weights, const u8 *act_digits,
                                  const float *act_scales, const float *act_sums,
                                  float *out, u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q5_k_raw_impl<1>(weights, act_digits, act_scales, act_sums, out, columns, rows, count, rg);
}

KERNEL void mmq_small_q5_k_raw_t16(const u8 *weights, const u8 *act_digits,
                                   const float *act_scales, const float *act_sums,
                                   float *out, u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q5_k_raw_impl<2>(weights, act_digits, act_scales, act_sums, out, columns, rows, count, rg);
}

template <u32 NTG>
DEVICE void mmq_small_q6_k_raw_impl(const u8 *weights, const u8 *act_digits,
                                    const float *act_scales, float *out,
                                    u32 columns, u32 rows, u32 count, u32 rg) {
    SHARED float sh_red[4][16][NTG * 8];
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;

    const u32 r0 = rg * 16 + group;
    const u32 r1 = r0 + 8;
    const u32 r0_ld = r0 < rows ? r0 : 0;
    const u32 r1_ld = r1 < rows ? r1 : 0;
    const u8 *row0 = weights + static_cast<u64>(r0_ld) * superblocks * 210;
    const u8 *row1 = weights + static_cast<u64>(r1_ld) * superblocks * 210;
    const u32 k_lo = part * 4;
    const u32 k_hi = 16 + part * 4;

    float acc[NTG][4];
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    for (u32 sb = warp; sb < superblocks; sb += 4) {
        const u8 *blk0 = row0 + static_cast<u64>(sb) * 210;
        const u8 *blk1 = row1 + static_cast<u64>(sb) * 210;
        const float d0 = half_value(encoded_u16(blk0 + 208));
        const float d1 = half_value(encoded_u16(blk1 + 208));

        #pragma unroll 1
        for (u32 half128 = 0; half128 < 2; ++half128) {
            const u32 qh0_lo = load_u32_h(blk0 + 128 + half128 * 32 + k_lo);
            const u32 qh0_hi = load_u32_h(blk0 + 128 + half128 * 32 + k_hi);
            const u32 qh1_lo = load_u32_h(blk1 + 128 + half128 * 32 + k_lo);
            const u32 qh1_hi = load_u32_h(blk1 + 128 + half128 * 32 + k_hi);

            #pragma unroll 1
            for (u32 plane = 0; plane < 4; ++plane) {
                const u32 g = half128 * 4 + plane;
                const u32 b = sb * 8 + g;
                const u32 ql_off = half128 * 64 + (plane & 1u) * 32;
                const u32 lshift = (plane >> 1) * 4;
                const u32 hshift = plane * 2;

                const u32 ql0_lo = load_u32_h(blk0 + ql_off + k_lo);
                const u32 ql0_hi = load_u32_h(blk0 + ql_off + k_hi);
                const u32 ql1_lo = load_u32_h(blk1 + ql_off + k_lo);
                const u32 ql1_hi = load_u32_h(blk1 + ql_off + k_hi);

                const u32 a0 = q6_u6_to_s8x4(((ql0_lo >> lshift) & 0x0f0f0f0fu) | (((qh0_lo >> hshift) & 0x03030303u) << 4));
                const u32 a1 = q6_u6_to_s8x4(((ql1_lo >> lshift) & 0x0f0f0f0fu) | (((qh1_lo >> hshift) & 0x03030303u) << 4));
                const u32 a2 = q6_u6_to_s8x4(((ql0_hi >> lshift) & 0x0f0f0f0fu) | (((qh0_hi >> hshift) & 0x03030303u) << 4));
                const u32 a3 = q6_u6_to_s8x4(((ql1_hi >> lshift) & 0x0f0f0f0fu) | (((qh1_hi >> hshift) & 0x03030303u) << 4));

                const float s_lo0 = d0 * static_cast<float>(static_cast<i8>(blk0[192 + g * 2]));
                const float s_hi0 = d0 * static_cast<float>(static_cast<i8>(blk0[192 + g * 2 + 1]));
                const float s_lo1 = d1 * static_cast<float>(static_cast<i8>(blk1[192 + g * 2]));
                const float s_hi1 = d1 * static_cast<float>(static_cast<i8>(blk1[192 + g * 2 + 1]));

                #pragma unroll
                for (u32 tg = 0; tg < NTG; ++tg) {
                    const u64 item = static_cast<u64>(tg) * blocks + b;
                    u32 bf[2];
                    int8_load2(act_digits + item * 256 + lane * 8, bf);
                    const float bs0 = act_scales[item * 8 + part * 2];
                    const float bs1 = act_scales[item * 8 + part * 2 + 1];
                    int d_lo[4], d_hi[4];
                    mma_s8_m16n8k16(d_lo, a0, a1, bf[0]);
                    mma_s8_m16n8k16(d_hi, a2, a3, bf[1]);
                    acc[tg][0] += (static_cast<float>(d_lo[0]) * s_lo0 + static_cast<float>(d_hi[0]) * s_hi0) * bs0;
                    acc[tg][1] += (static_cast<float>(d_lo[1]) * s_lo0 + static_cast<float>(d_hi[1]) * s_hi0) * bs1;
                    acc[tg][2] += (static_cast<float>(d_lo[2]) * s_lo1 + static_cast<float>(d_hi[2]) * s_hi1) * bs0;
                    acc[tg][3] += (static_cast<float>(d_lo[3]) * s_lo1 + static_cast<float>(d_hi[3]) * s_hi1) * bs1;
                }
            }
        }
    }

    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        sh_red[warp][group][tg * 8 + part * 2] = acc[tg][0];
        sh_red[warp][group][tg * 8 + part * 2 + 1] = acc[tg][1];
        sh_red[warp][group + 8][tg * 8 + part * 2] = acc[tg][2];
        sh_red[warp][group + 8][tg * 8 + part * 2 + 1] = acc[tg][3];
    }
    barrier();
    const u32 n_tok = NTG * 8;
    for (u32 idx = tid; idx < 16 * n_tok; idx += 128) {
        const u32 r = idx / n_tok;
        const u32 tok = idx % n_tok;
        if (rg * 16 + r < rows && tok < count) {
            const float sum = sh_red[0][r][tok] + sh_red[1][r][tok]
                            + sh_red[2][r][tok] + sh_red[3][r][tok];
            out[static_cast<u64>(tok) * rows + rg * 16 + r] = sum;
        }
    }
}

KERNEL void mmq_small_q6_k_raw_t8(const u8 *weights, const u8 *act_digits,
                                  const float *act_scales, float *out,
                                  u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q6_k_raw_impl<1>(weights, act_digits, act_scales, out, columns, rows, count, rg);
}

KERNEL void mmq_small_q6_k_raw_t16(const u8 *weights, const u8 *act_digits,
                                   const float *act_scales, float *out,
                                   u32 columns, u32 rows, u32 count) {
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;
    mmq_small_q6_k_raw_impl<2>(weights, act_digits, act_scales, out, columns, rows, count, rg);
}
