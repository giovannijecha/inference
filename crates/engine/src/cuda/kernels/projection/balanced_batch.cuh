// Zero-spill small-batch (2 <= count <= 16) single-read decode kernels for raw
// GGUF Q5_K, raw GGUF Q6_K, BF16, and small F32 matrices.
// Every weight row is read ONCE across all C <= 16 tokens with zero inner-loop
// shuffles and zero CTA barriers on the raw Q5_K/Q6_K/BF16 paths.
#pragma once
#include "projection/balanced_decode.cuh"
#include "projection/balanced_decode_raw.cuh"

template <u32 NT>
DEVICE void batch_q5_k_impl(const u8 *weights, const u8 *act_digits,
                            const float *act_scales, const float *act_sums,
                            float *out, u32 columns, u32 rows, u32 count, u32 row) {
    const u32 lane = thread_x() & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 shift = (group & 1) * 4;
    const u32 superblocks = columns / 256;
    const u32 blocks_per_tok = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * superblocks * 176;

    float acc[NT];
    #pragma unroll
    for (u32 t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (u32 sb = 0; sb < superblocks; ++sb) {
        const u8 *block = row_ptr + static_cast<u64>(sb) * 176;
        const u8 *qs_ptr = block + 48 + (group >> 1) * 32 + part * 8;
        const u8 *qh_ptr = block + 16 + part * 8;

        const u32 qs0 = *reinterpret_cast<const u32 *>(qs_ptr);
        const u32 qs1 = *reinterpret_cast<const u32 *>(qs_ptr + 4);
        const u32 qh0 = *reinterpret_cast<const u32 *>(qh_ptr);
        const u32 qh1 = *reinterpret_cast<const u32 *>(qh_ptr + 4);

        const u32 w0 = ((qs0 >> shift) & 0x0f0f0f0fu) | (((qh0 >> group) & 0x01010101u) << 4);
        const u32 w1 = ((qs1 >> shift) & 0x0f0f0f0fu) | (((qh1 >> group) & 0x01010101u) << 4);
        const u32 b = sb * 8 + group;

        const float d = half_value(*reinterpret_cast<const u16 *>(block));
        const float dmin = half_value(*reinterpret_cast<const u16 *>(block + 2));
        u32 slope, offset;
        q4_group_factors(block + 4, group, slope, offset);
        const float ds = d * static_cast<float>(slope);
        const float dm = dmin * static_cast<float>(offset);

        #pragma unroll
        for (u32 t = 0; t < NT; ++t) {
            const u64 tok = t < count ? t : (count - 1);
            const u8 *ad = act_digits + tok * columns + b * 32 + part * 8;
            const u32 x0 = *reinterpret_cast<const u32 *>(ad);
            const u32 x1 = *reinterpret_cast<const u32 *>(ad + 4);
            const int dot = dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0));
            acc[t] += static_cast<float>(dot) * (ds * act_scales[tok * blocks_per_tok + b]);
            if (part == 0) {
                acc[t] -= dm * act_sums[tok * blocks_per_tok + b];
            }
        }
    }

    #pragma unroll
    for (u32 t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0 && t < count) out[static_cast<u64>(t) * rows + row] = v;
    }
}

KERNEL void batch_decode_q5_k_dp4a(const u8 *weights, const u8 *act_digits,
                                   const float *act_scales, const float *act_sums,
                                   float *out, u32 columns, u32 rows, u32 count) {
    const u32 row = block_x() * 4 + (thread_x() >> 5);
    if (row >= rows) return;
    batch_q5_k_impl<4>(weights, act_digits, act_scales, act_sums, out, columns, rows, count, row);
}

template <u32 NT>
DEVICE void batch_q6_k_raw_impl(const u8 *weights, const u8 *act_digits,
                                const float *act_scales, float *out,
                                u32 columns, u32 rows, u32 count, u32 row) {
    const u32 lane = thread_x() & 31;
    const u32 sb_half = lane >> 4;
    const u32 sb_lane = lane & 15;
    const u32 half128 = sb_lane >> 3;
    const u32 k_grp = sb_lane & 7;
    const u32 sub = k_grp >> 2;
    const u32 superblocks = columns / 256;
    const u32 blocks_per_tok = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * superblocks * 210;

    float acc[NT];
    #pragma unroll
    for (u32 t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (u32 sb = sb_half; sb < superblocks; sb += 2) {
        const u8 *block = row_ptr + static_cast<u64>(sb) * 210;
        const u32 ql_lo = load_u32_h(block + half128 * 64 + k_grp * 4);
        const u32 ql_hi = load_u32_h(block + half128 * 64 + 32 + k_grp * 4);
        const u32 qh = load_u32_h(block + 128 + half128 * 32 + k_grp * 4);

        const u32 w0 = q6_u6_to_s8x4((ql_lo & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
        const u32 w1 = q6_u6_to_s8x4((ql_hi & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
        const u32 w2 = q6_u6_to_s8x4(((ql_lo >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
        const u32 w3 = q6_u6_to_s8x4(((ql_hi >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));

        const u32 b0 = sb * 8 + half128 * 4;
        const u8 *sc_ptr = block + 192 + half128 * 8 + sub;
        const float d = half_value(*reinterpret_cast<const u16 *>(block + 208));
        const float s0 = d * static_cast<float>(static_cast<i8>(sc_ptr[0]));
        const float s1 = d * static_cast<float>(static_cast<i8>(sc_ptr[2]));
        const float s2 = d * static_cast<float>(static_cast<i8>(sc_ptr[4]));
        const float s3 = d * static_cast<float>(static_cast<i8>(sc_ptr[6]));
        const u32 k_off = k_grp * 4;

        #pragma unroll
        for (u32 t = 0; t < NT; ++t) {
            const u64 tok = t < count ? t : (count - 1);
            const u8 *ad = act_digits + tok * columns;
            const float *as = act_scales + tok * blocks_per_tok;
            const u32 x0 = *reinterpret_cast<const u32 *>(ad + (b0 + 0) * 32 + k_off);
            const u32 x1 = *reinterpret_cast<const u32 *>(ad + (b0 + 1) * 32 + k_off);
            const u32 x2 = *reinterpret_cast<const u32 *>(ad + (b0 + 2) * 32 + k_off);
            const u32 x3 = *reinterpret_cast<const u32 *>(ad + (b0 + 3) * 32 + k_off);
            const int d0 = dp4a_s8(w0, x0, 0);
            const int d1 = dp4a_s8(w1, x1, 0);
            const int d2 = dp4a_s8(w2, x2, 0);
            const int d3 = dp4a_s8(w3, x3, 0);
            acc[t] += static_cast<float>(d0) * (s0 * as[b0 + 0])
                    + static_cast<float>(d1) * (s1 * as[b0 + 1])
                    + static_cast<float>(d2) * (s2 * as[b0 + 2])
                    + static_cast<float>(d3) * (s3 * as[b0 + 3]);
        }
    }

    #pragma unroll
    for (u32 t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0 && t < count) out[static_cast<u64>(t) * rows + row] = v;
    }
}

KERNEL void batch_decode_q6_k_raw_dp4a(const u8 *weights, const u8 *act_digits,
                                       const float *act_scales, float *out,
                                       u32 columns, u32 rows, u32 count) {
    const u32 row = block_x() * 4 + (thread_x() >> 5);
    if (row >= rows) return;
    batch_q6_k_raw_impl<4>(weights, act_digits, act_scales, out, columns, rows, count, row);
}

template <u32 NT>
DEVICE void batch_f32_impl(const float *weights, const float *input, float *out,
                           u32 columns, u32 rows, u32 count, u32 row, u32 t0) {
    SHARED float sh_red[8];
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const float *rp = weights + static_cast<u64>(row) * columns;
    const u32 stride = block_size() * 4;

    float acc[NT];
    #pragma unroll
    for (u32 t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (u32 k = tid * 4; k < columns; k += stride) {
        const F32x4 w = *reinterpret_cast<const F32x4 *>(rp + k);
        #pragma unroll
        for (u32 t = 0; t < NT; ++t) {
            const u64 tok = (t0 + t < count) ? (t0 + t) : (count - 1);
            const F32x4 x = *reinterpret_cast<const F32x4 *>(input + tok * columns + k);
            acc[t] += w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
        }
    }
    #pragma unroll
    for (u32 t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) sh_red[warp] = v;
        barrier();
        if (tid == 0 && t0 + t < count) {
            float total = 0.0f;
            #pragma unroll
            for (u32 w = 0; w < 8; ++w) total += sh_red[w];
            out[static_cast<u64>(t0 + t) * rows + row] = total;
        }
        barrier();
    }
}

KERNEL void batch_decode_f32_vec(const float *weights, const float *input, float *out,
                                 u32 columns, u32 rows, u32 count) {
    const u32 row = block_x();
    const u32 t0 = block_y() * 8;
    if (row >= rows || t0 >= count) return;
    if (count - t0 <= 4) {
        batch_f32_impl<4>(weights, input, out, columns, rows, count, row, t0);
    } else {
        batch_f32_impl<8>(weights, input, out, columns, rows, count, row, t0);
    }
}
