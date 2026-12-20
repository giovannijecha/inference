// Small-M (2 <= count <= 16) BF16 decode kernels on sm_120 (zero `pack_bf16_b`!):
// - `C <= 4`: zero-barrier, zero-smem 512-byte streaming GEMV + fused SwiGLU.
// - `C = 5..=16`: 64-row/CTA direct-`sh_b` Tensor-Core GEMM with optional
//   deterministic split-K (`grid.y = split_k`) for full SM occupancy on narrow
//   matrices (`down_proj`, `out_proj`, `k_proj`/`v_proj`, `beta`/`alpha`).
#pragma once
#include "projection/balanced_bf16.cuh"

// Streaming 512-byte/warp BF16 GEMV for C = 2..=4 (0 B smem, 0 barriers).
// Grid: [ceil(rows / 4), 1, 1], Block: 128.
KERNEL void batch_decode_bf16_vec4(const u8 *weights, const float *input, float *out,
                                   u32 columns, u32 rows, u32 count) {
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;

    const u8 *row_ptr = weights + static_cast<u64>(row) * columns * 2;
    const u64 stride = static_cast<u64>(columns);
    float sum[4] = {};

    for (u32 k = lane * 8; k < columns; k += 256) {
        u32 w4[4];
        int8_load4(row_ptr + static_cast<u64>(k) * 2, w4);
        const float w0 = encoded_bfloat(static_cast<u16>(w4[0] & 0xffffu));
        const float w1 = encoded_bfloat(static_cast<u16>(w4[0] >> 16));
        const float w2 = encoded_bfloat(static_cast<u16>(w4[1] & 0xffffu));
        const float w3 = encoded_bfloat(static_cast<u16>(w4[1] >> 16));
        const float w4f = encoded_bfloat(static_cast<u16>(w4[2] & 0xffffu));
        const float w5 = encoded_bfloat(static_cast<u16>(w4[2] >> 16));
        const float w6 = encoded_bfloat(static_cast<u16>(w4[3] & 0xffffu));
        const float w7 = encoded_bfloat(static_cast<u16>(w4[3] >> 16));

        #pragma unroll
        for (u32 t = 0; t < 4; ++t) {
            const float *xp = input + static_cast<u64>(t < count ? t : 0) * stride + k;
            const F32x4 x0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 x1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            sum[t] += w0 * x0[0] + w1 * x0[1] + w2 * x0[2] + w3 * x0[3]
                    + w4f * x1[0] + w5 * x1[1] + w6 * x1[2] + w7 * x1[3];
        }
    }

    #pragma unroll
    for (u32 t = 0; t < 4; ++t) {
        const float v = warp_sum(sum[t]);
        if (lane == 0 && t < count) out[static_cast<u64>(t) * rows + row] = v;
    }
}

// Streaming 512-byte/warp fused BF16 gate+up+SwiGLU for C = 2..=4.
// Grid: [ceil(rows / 4), 1, 1], Block: 128.
KERNEL void batch_decode_bf16_swiglu4(const u8 *gate_w, const u8 *up_w,
                                      const float *input, float *out,
                                      u32 columns, u32 rows, u32 count) {
    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 row = block_x() * 4 + warp;
    if (row >= rows) return;

    const u64 row_off = static_cast<u64>(row) * columns * 2;
    const u8 *g_ptr = gate_w + row_off;
    const u8 *u_ptr = up_w + row_off;
    const u64 stride = static_cast<u64>(columns);
    float gsum[4] = {}, usum[4] = {};

    for (u32 k = lane * 8; k < columns; k += 256) {
        u32 gw4[4], uw4[4];
        int8_load4(g_ptr + static_cast<u64>(k) * 2, gw4);
        int8_load4(u_ptr + static_cast<u64>(k) * 2, uw4);
        const float gw0 = encoded_bfloat(static_cast<u16>(gw4[0] & 0xffffu));
        const float gw1 = encoded_bfloat(static_cast<u16>(gw4[0] >> 16));
        const float gw2 = encoded_bfloat(static_cast<u16>(gw4[1] & 0xffffu));
        const float gw3 = encoded_bfloat(static_cast<u16>(gw4[1] >> 16));
        const float gw4f = encoded_bfloat(static_cast<u16>(gw4[2] & 0xffffu));
        const float gw5 = encoded_bfloat(static_cast<u16>(gw4[2] >> 16));
        const float gw6 = encoded_bfloat(static_cast<u16>(gw4[3] & 0xffffu));
        const float gw7 = encoded_bfloat(static_cast<u16>(gw4[3] >> 16));
        const float uw0 = encoded_bfloat(static_cast<u16>(uw4[0] & 0xffffu));
        const float uw1 = encoded_bfloat(static_cast<u16>(uw4[0] >> 16));
        const float uw2 = encoded_bfloat(static_cast<u16>(uw4[1] & 0xffffu));
        const float uw3 = encoded_bfloat(static_cast<u16>(uw4[1] >> 16));
        const float uw4f = encoded_bfloat(static_cast<u16>(uw4[2] & 0xffffu));
        const float uw5 = encoded_bfloat(static_cast<u16>(uw4[2] >> 16));
        const float uw6 = encoded_bfloat(static_cast<u16>(uw4[3] & 0xffffu));
        const float uw7 = encoded_bfloat(static_cast<u16>(uw4[3] >> 16));

        #pragma unroll
        for (u32 t = 0; t < 4; ++t) {
            const float *xp = input + static_cast<u64>(t < count ? t : 0) * stride + k;
            const F32x4 x0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 x1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            gsum[t] += gw0 * x0[0] + gw1 * x0[1] + gw2 * x0[2] + gw3 * x0[3]
                     + gw4f * x1[0] + gw5 * x1[1] + gw6 * x1[2] + gw7 * x1[3];
            usum[t] += uw0 * x0[0] + uw1 * x0[1] + uw2 * x0[2] + uw3 * x0[3]
                     + uw4f * x1[0] + uw5 * x1[1] + uw6 * x1[2] + uw7 * x1[3];
        }
    }

    #pragma unroll
    for (u32 t = 0; t < 4; ++t) {
        const float gv = warp_sum(gsum[t]);
        const float uv = warp_sum(usum[t]);
        if (lane == 0 && t < count) {
            out[static_cast<u64>(t) * rows + row] = (gv * sigmoid(gv)) * uv;
        }
    }
}

// 2-stage cp.async software-pipelined XOR-swizzled BF16 Tensor-Core GEMM for
// C = 5..=8 (NTG=1) and C = 9..=16 (NTG=2), 64 rows/CTA (WARPS=4) or 128 rows/CTA (WARPS=8).
// Overlaps next 128-byte coalesced weight DMA with current Tensor-Core MMAs (0 bank conflicts).
template <u32 NTG, u32 WARPS>
DEVICE void mm_wide_bf16_impl(const u8 *weights, const float *input, float *out,
                              u32 columns, u32 rows, u32 count, u32 split_k) {
    SHARED u32 sh_b[2][NTG * 8][32];       // 2048 B (NTG=1) or 4096 B (NTG=2)
    SHARED u32 sh_a[2][WARPS][16][32];     // 16384 B (WARPS=4) or 32768 B (WARPS=8)

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 row_base = (block_x() * WARPS + warp) * 16;
    const u32 sk = block_y();
    const u32 ld_r = lane >> 3;            // 0..3 rows
    const u32 ld_c = lane & 7;             // 0..7 -> 8 bf16 (16 B) each = 128 B/row!
    const u32 k_steps = (columns + 15) / 16;

    const u32 total_tiles = (columns + 63) / 64;
    const u32 t_per = (total_tiles + split_k - 1) / split_k;
    const u32 k_begin = sk * t_per * 64;
    const u32 k_end_raw = (sk + 1) * t_per * 64;
    const u32 k_end = k_end_raw < columns ? k_end_raw : columns;

    const bool full_warp = (row_base + 16 <= rows) && ((columns & 63u) == 0u);
    auto issue_a = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_c * 8;
        if (full_warp) {
            #pragma unroll
            for (u32 rp = 0; rp < 4; ++rp) {
                const u32 r = rp * 4 + ld_r;
                const u32 swz = (ld_c ^ (r & 7u)) * 4;
                cp_async_bf16_16(&sh_a[slot][warp][r][swz],
                                 weights + (static_cast<u64>(row_base + r) * columns + k_off) * 2);
            }
        } else {
            #pragma unroll
            for (u32 rp = 0; rp < 4; ++rp) {
                const u32 r = rp * 4 + ld_r;
                const u32 gr = row_base + r;
                const u32 swz = (ld_c ^ (r & 7u)) * 4;
                if (gr < rows && k_off < columns) {
                    cp_async_bf16_16(&sh_a[slot][warp][r][swz],
                                     weights + (static_cast<u64>(gr) * columns + k_off) * 2);
                } else {
                    sh_a[slot][warp][r][swz + 0] = 0u; sh_a[slot][warp][r][swz + 1] = 0u;
                    sh_a[slot][warp][r][swz + 2] = 0u; sh_a[slot][warp][r][swz + 3] = 0u;
                }
            }
        }
        cp_async_commit();
    };
    auto load_b = [&](u32 slot, u32 k0) {
        if constexpr (WARPS == 8) {
            const u32 b_t = tid >> 4;
            const u32 b_q = tid & 15;
            const u32 bk_off = k0 + b_q * 4;
            if (b_t < NTG * 8) {
                const u32 c_chunk = b_q >> 1;
                const u32 swz_base = (c_chunk ^ (b_t & 7u)) * 4 + (b_q & 1u) * 2;
                if (b_t < count && bk_off < columns) {
                    const F32x4 v = *reinterpret_cast<const F32x4 *>(
                        input + static_cast<u64>(b_t) * columns + bk_off);
                    sh_b[slot][b_t][swz_base + 0] = cvt_bf16x2(v[0], v[1]);
                    sh_b[slot][b_t][swz_base + 1] = cvt_bf16x2(v[2], v[3]);
                } else {
                    sh_b[slot][b_t][swz_base + 0] = 0u;
                    sh_b[slot][b_t][swz_base + 1] = 0u;
                }
            }
        } else {
            const u32 b_c = tid & 7;
            const u32 bk_off = k0 + b_c * 8;
            #pragma unroll
            for (u32 b_t = tid >> 3; b_t < NTG * 8; b_t += WARPS * 4) {
                const u32 swz = (b_c ^ (b_t & 7u)) * 4;
                if (b_t < count && bk_off < columns) {
                    const float *xp = input + static_cast<u64>(b_t) * columns + bk_off;
                    const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
                    const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
                    sh_b[slot][b_t][swz + 0] = cvt_bf16x2(v0[0], v0[1]);
                    sh_b[slot][b_t][swz + 1] = cvt_bf16x2(v0[2], v0[3]);
                    sh_b[slot][b_t][swz + 2] = cvt_bf16x2(v1[0], v1[1]);
                    sh_b[slot][b_t][swz + 3] = cvt_bf16x2(v1[2], v1[3]);
                } else {
                    sh_b[slot][b_t][swz + 0] = 0u; sh_b[slot][b_t][swz + 1] = 0u;
                    sh_b[slot][b_t][swz + 2] = 0u; sh_b[slot][b_t][swz + 3] = 0u;
                }
            }
        }
    };

    float acc[NTG][4] = {};
    if (k_begin < k_end) {
        issue_a(0, k_begin);
        load_b(0, k_begin);
        cp_async_wait0();
        barrier();

        u32 step = 0;
        for (u32 k0 = k_begin; k0 < k_end; k0 += 64, ++step) {
            const u32 cur = step & 1;
            const u32 nxt = cur ^ 1;
            const u32 nk0 = k0 + 64;
            if (nk0 < k_end) {
                issue_a(nxt, nk0);
                load_b(nxt, nk0);
            }

            const u32 ks_base = k0 >> 4;
            #pragma unroll
            for (u32 sub = 0; sub < 4; ++sub) {
                if (ks_base + sub < k_steps) {
                    const u32 c0 = (sub * 2) ^ group;
                    const u32 c1 = (sub * 2 + 1) ^ group;
                    const u32 a_frag[4] = {
                        sh_a[cur][warp][group][c0 * 4 + part],
                        sh_a[cur][warp][group + 8][c0 * 4 + part],
                        sh_a[cur][warp][group][c1 * 4 + part],
                        sh_a[cur][warp][group + 8][c1 * 4 + part]
                    };
                    #pragma unroll
                    for (u32 tg = 0; tg < NTG; ++tg) {
                        const u32 t = tg * 8 + group;
                        const u32 bf[2] = {sh_b[cur][t][c0 * 4 + part], sh_b[cur][t][c1 * 4 + part]};
                        mma_bf16_m16n8k16(acc[tg], a_frag, bf);
                    }
                }
            }
            if (nk0 < k_end) {
                cp_async_wait0();
                barrier();
            }
        }
    }

    const u64 sk_off = static_cast<u64>(sk) * count * rows;
    const u32 r0 = row_base + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        const u32 t0 = tg * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) out[sk_off + static_cast<u64>(t0) * rows + r0] = acc[tg][0];
        if (r0 < rows && t1 < count) out[sk_off + static_cast<u64>(t1) * rows + r0] = acc[tg][1];
        if (r1 < rows && t0 < count) out[sk_off + static_cast<u64>(t0) * rows + r1] = acc[tg][2];
        if (r1 < rows && t1 < count) out[sk_off + static_cast<u64>(t1) * rows + r1] = acc[tg][3];
    }
}

KERNEL __attribute__((launch_bounds(128, 4))) void mm_wide_bf16_8(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count, u32 split_k) {
    mm_wide_bf16_impl<1, 4>(weights, input, out, columns, rows, count, split_k);
}

KERNEL __attribute__((launch_bounds(128, 4))) void mm_wide_bf16_16(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count, u32 split_k) {
    mm_wide_bf16_impl<2, 4>(weights, input, out, columns, rows, count, split_k);
}

KERNEL __attribute__((launch_bounds(64, 8))) void mm_wide_bf16_32_16(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count, u32 split_k) {
    mm_wide_bf16_impl<2, 2>(weights, input, out, columns, rows, count, split_k);
}

KERNEL __attribute__((launch_bounds(256, 2))) void mm_wide_bf16_128_16(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count, u32 split_k) {
    mm_wide_bf16_impl<2, 8>(weights, input, out, columns, rows, count, split_k);
}

// Vectorized deterministic reduction of `split_k` contiguous `[elems]` slices.
// Grid: [ceil(elems / 1024), 1, 1] when elems % 4 == 0, Block: 256.
KERNEL void reduce_split_k_f32(const float *partials, float *out, u32 elems, u32 split_k) {
    const u32 idx = block_x() * block_size() + thread_x();
    if ((elems & 3u) == 0u) {
        const u32 vecs = elems >> 2;
        if (idx >= vecs) return;
        const F32x4 *src = reinterpret_cast<const F32x4 *>(partials);
        F32x4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 s = 0; s < split_k; ++s) {
            const F32x4 v = src[static_cast<u64>(s) * vecs + idx];
            sum[0] += v[0]; sum[1] += v[1]; sum[2] += v[2]; sum[3] += v[3];
        }
        reinterpret_cast<F32x4 *>(out)[idx] = sum;
        return;
    }
    if (idx >= elems) return;
    float sum = 0.0f;
    for (u32 s = 0; s < split_k; ++s) {
        sum += partials[static_cast<u64>(s) * elems + idx];
    }
    out[idx] = sum;
}

// Split-K single-launch BF16 GEMV for tiny row counts (rows <= 256, e.g.
// beta/alpha 32x2560) across C = 5..=16: 1 CTA per row, 4 warps split K, zero
// external partial buffer or reduce_split_k_f32 launch.
// Grid: [rows, 1, 1], Block: 128.
KERNEL void batch_decode_bf16_small_rows(const u8 *weights, const float *input, float *out,
                                         u32 columns, u32 rows, u32 count) {
    SHARED float sh_red[4][16];
    const u32 row = block_x();
    if (row >= rows) return;
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u8 *row_ptr = weights + static_cast<u64>(row) * columns * 2;
    float sum[16] = {};
    for (u32 k = tid * 8; k < columns; k += 1024) {
        u32 w4[4];
        int8_load4(row_ptr + static_cast<u64>(k) * 2, w4);
        const float w0 = encoded_bfloat(static_cast<u16>(w4[0] & 0xffffu));
        const float w1 = encoded_bfloat(static_cast<u16>(w4[0] >> 16));
        const float w2 = encoded_bfloat(static_cast<u16>(w4[1] & 0xffffu));
        const float w3 = encoded_bfloat(static_cast<u16>(w4[1] >> 16));
        const float w4f = encoded_bfloat(static_cast<u16>(w4[2] & 0xffffu));
        const float w5 = encoded_bfloat(static_cast<u16>(w4[2] >> 16));
        const float w6 = encoded_bfloat(static_cast<u16>(w4[3] & 0xffffu));
        const float w7 = encoded_bfloat(static_cast<u16>(w4[3] >> 16));
        for (u32 t = 0; t < count; ++t) {
            const float *xp = input + static_cast<u64>(t) * columns + k;
            const F32x4 x0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 x1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            sum[t] += w0 * x0[0] + w1 * x0[1] + w2 * x0[2] + w3 * x0[3]
                    + w4f * x1[0] + w5 * x1[1] + w6 * x1[2] + w7 * x1[3];
        }
    }
    for (u32 t = 0; t < count; ++t) {
        const float v = warp_sum(sum[t]);
        if (lane == 0) sh_red[warp][t] = v;
    }
    barrier();
    if (tid < count) {
        out[static_cast<u64>(tid) * rows + row] =
            sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
    }
}
