// TF32 Tensor-Core GEMM (reusing `cvt_tf32` and `mma_tf32_m16n8k8` from
// `balanced_mmq.cuh`) for balanced F32 and F16 projections (preserving 10-bit
// FP16/TF32 mantissa precision without 7-bit BF16 truncation).
#pragma once
#include "projection/balanced_mmq.cuh"

// 32 output rows x 32 tokens tile, 128 threads (4 warps: 2 row-tiles x 2 tok-tiles).
// Grid: [ceil(count / 32), ceil(rows / 32), 1], Block: 128.
// `is_f16 == 0` -> F32 weights; `is_f16 != 0` -> F16 weights. `columns % 8 == 0`.
KERNEL void mm_tf32_32x32(const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count, u32 is_f16) {
    SHARED u32 sh_w[32][17];
    SHARED u32 sh_x[32][17];

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wy = warp >> 1;   // 0..1 -> 16 output rows each
    const u32 wx = warp & 1u;   // 0..1 -> 16 tokens each (2 x n=8)
    const u32 tok_base = block_x() * 32u;
    const u32 row_base = block_y() * 32u;

    float acc[2][4];
    #pragma unroll
    for (u32 n = 0; n < 2; ++n) {
        acc[n][0] = 0.0f;
        acc[n][1] = 0.0f;
        acc[n][2] = 0.0f;
        acc[n][3] = 0.0f;
    }

    const u32 l_row = tid >> 2;         // 0..31
    const u32 l_k4 = (tid & 3u) * 4u;   // 0, 4, 8, 12
    const u32 group = lane >> 2;        // 0..7
    const u32 t4 = lane & 3u;           // 0..3

    const float *w_f32 = reinterpret_cast<const float *>(weights);
    const u16 *w_f16 = reinterpret_cast<const u16 *>(weights);

    for (u32 kb = 0; kb < columns; kb += 16u) {
        const u32 g_row = row_base + l_row;
        const u32 g_tok = tok_base + l_row;
        const u32 col = kb + l_k4;
        if (g_row < rows && col + 4u <= columns) {
            const u64 w_off = static_cast<u64>(g_row) * columns + col;
            if (is_f16 == 0u) {
                const float *wp = w_f32 + w_off;
                sh_w[l_row][l_k4 + 0] = cvt_tf32(wp[0]);
                sh_w[l_row][l_k4 + 1] = cvt_tf32(wp[1]);
                sh_w[l_row][l_k4 + 2] = cvt_tf32(wp[2]);
                sh_w[l_row][l_k4 + 3] = cvt_tf32(wp[3]);
            } else {
                const u16 *wp = w_f16 + w_off;
                sh_w[l_row][l_k4 + 0] = cvt_tf32(half_value(wp[0]));
                sh_w[l_row][l_k4 + 1] = cvt_tf32(half_value(wp[1]));
                sh_w[l_row][l_k4 + 2] = cvt_tf32(half_value(wp[2]));
                sh_w[l_row][l_k4 + 3] = cvt_tf32(half_value(wp[3]));
            }
        } else {
            #pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                float v = 0.0f;
                if (g_row < rows && col + j < columns) {
                    const u64 w_off = static_cast<u64>(g_row) * columns + col + j;
                    v = is_f16 == 0u ? w_f32[w_off] : half_value(w_f16[w_off]);
                }
                sh_w[l_row][l_k4 + j] = cvt_tf32(v);
            }
        }

        if (g_tok < count && col + 4u <= columns) {
            const float *xp = input + static_cast<u64>(g_tok) * columns + col;
            sh_x[l_row][l_k4 + 0] = cvt_tf32(xp[0]);
            sh_x[l_row][l_k4 + 1] = cvt_tf32(xp[1]);
            sh_x[l_row][l_k4 + 2] = cvt_tf32(xp[2]);
            sh_x[l_row][l_k4 + 3] = cvt_tf32(xp[3]);
        } else {
            #pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                const float v = (g_tok < count && col + j < columns)
                    ? input[static_cast<u64>(g_tok) * columns + col + j]
                    : 0.0f;
                sh_x[l_row][l_k4 + j] = cvt_tf32(v);
            }
        }
        barrier();

        const u32 r0 = wy * 16u + group;
        const u32 r1 = r0 + 8u;
        #pragma unroll
        for (u32 ks = 0; ks < 16u; ks += 8u) {
            u32 a[4];
            a[0] = sh_w[r0][ks + t4];
            a[1] = sh_w[r1][ks + t4];
            a[2] = sh_w[r0][ks + t4 + 4u];
            a[3] = sh_w[r1][ks + t4 + 4u];
            #pragma unroll
            for (u32 n = 0; n < 2; ++n) {
                const u32 tn = wx * 16u + n * 8u + group;
                u32 b[2];
                b[0] = sh_x[tn][ks + t4];
                b[1] = sh_x[tn][ks + t4 + 4u];
                mma_tf32_m16n8k8(acc[n], a, b);
            }
        }
        barrier();
    }

    const u32 out_r0 = row_base + wy * 16u + group;
    const u32 out_r1 = out_r0 + 8u;
    #pragma unroll
    for (u32 n = 0; n < 2; ++n) {
        const u32 out_t0 = tok_base + wx * 16u + n * 8u + t4 * 2u;
        const u32 out_t1 = out_t0 + 1u;
        if (out_t0 < count) {
            if (out_r0 < rows) out[static_cast<u64>(out_t0) * rows + out_r0] = acc[n][0];
            if (out_r1 < rows) out[static_cast<u64>(out_t0) * rows + out_r1] = acc[n][2];
        }
        if (out_t1 < count) {
            if (out_r0 < rows) out[static_cast<u64>(out_t1) * rows + out_r0] = acc[n][1];
            if (out_r1 < rows) out[static_cast<u64>(out_t1) * rows + out_r1] = acc[n][3];
        }
    }
}
