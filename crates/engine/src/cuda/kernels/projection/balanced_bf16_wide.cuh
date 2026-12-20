// Small-M (C = 5..=16) specialized BF16 Tensor-Core GEMMs on sm_120:
// - `mm_wide_bf16_16r_*`: in-CTA 4-warp split-K 16-row GEMM (128 B coalesced DMA,
//   zero CTA barriers inside K-loop, zero external split-K buffer or reduce launch).
// - `mm_wide_bf16_swiglu_*`: ping-pong cp.async 64-row/CTA fused gate+up+SwiGLU.
#pragma once
#include "projection/balanced_bf16.cuh"

// In-CTA 4-warp split-K 16-row BF16 Tensor-Core GEMM for C = 5..=8 (NTG=1) and
// C = 9..=16 (NTG=2) on narrow matrices (rows <= 3072): 128-byte coalesced DMA
// per warp (64 cols/warp), 24 KB smem (4 CTAs/SM = 16 warps/SM, 1 wave for 2560),
// zero CTA barriers in K-loop, zero external split-K buffer or reduce launch.
// Grid: [ceil(rows / 16), 1, 1], Block: 128.
template <u32 NTG>
DEVICE void mm_wide_bf16_16r_impl(const u8 *weights, const float *input, float *out,
                                  u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_a[2][4][16][32];      // 16384 B (reused for 4096 B epilogue reduction)
    SHARED u32 sh_b[4][NTG * 8][32];    // 4096 B (NTG=1) or 8192 B (NTG=2)

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 row_base = block_x() * 16;
    const u32 ld_r = lane >> 3;         // 0..3
    const u32 ld_c = lane & 7;          // 0..7 -> 8 bf16 (16 B) each = 128 B/row!
    const bool full_row = (row_base + 16 <= rows) && ((columns & 63u) == 0u);

    auto issue_a = [&](u32 slot, u32 wk) {
        const u32 k_off = wk + ld_c * 8;
        if (full_row) {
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
    auto load_b = [&](u32 wk) {
        const u32 k_off = wk + ld_c * 8;
        #pragma unroll
        for (u32 tp = 0; tp < NTG * 2; ++tp) {
            const u32 t = tp * 4 + ld_r;
            const u32 swz = (ld_c ^ (t & 7u)) * 4;
            if (t < count && k_off < columns) {
                const float *xp = input + static_cast<u64>(t) * columns + k_off;
                const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
                const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
                sh_b[warp][t][swz + 0] = cvt_bf16x2(v0[0], v0[1]);
                sh_b[warp][t][swz + 1] = cvt_bf16x2(v0[2], v0[3]);
                sh_b[warp][t][swz + 2] = cvt_bf16x2(v1[0], v1[1]);
                sh_b[warp][t][swz + 3] = cvt_bf16x2(v1[2], v1[3]);
            } else {
                sh_b[warp][t][swz + 0] = 0u; sh_b[warp][t][swz + 1] = 0u;
                sh_b[warp][t][swz + 2] = 0u; sh_b[warp][t][swz + 3] = 0u;
            }
        }
    };

    float acc[NTG][4] = {};
    const u32 wk_start = warp * 64;
    if (wk_start < columns) {
        issue_a(0, wk_start);
        load_b(wk_start);
        cp_async_wait0();
        warp_sync();

        u32 step = 0;
        for (u32 wk = wk_start; wk < columns; wk += 256, ++step) {
            const u32 cur = step & 1;
            const u32 nxt = cur ^ 1;
            const u32 nwk = wk + 256;
            if (nwk < columns) issue_a(nxt, nwk);
            #pragma unroll
            for (u32 sub = 0; sub < 4; ++sub) {
                if (wk + sub * 16 < columns) {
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
                        const u32 bf[2] = {
                            sh_b[warp][t][c0 * 4 + part],
                            sh_b[warp][t][c1 * 4 + part]
                        };
                        mma_bf16_m16n8k16(acc[tg], a_frag, bf);
                    }
                }
            }
            if (nwk < columns) {
                warp_sync();
                load_b(nwk);
                cp_async_wait0();
                warp_sync();
            }
        }
    }

    barrier();
    float *red = reinterpret_cast<float *>(sh_a);
    const u32 cols_t = NTG * 8;
    const u32 r0 = group;
    const u32 r1 = group + 8;
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        const u32 t0 = tg * 8 + part * 2;
        const u32 t1 = t0 + 1;
        red[(warp * 16 + r0) * cols_t + t0] = acc[tg][0];
        red[(warp * 16 + r0) * cols_t + t1] = acc[tg][1];
        red[(warp * 16 + r1) * cols_t + t0] = acc[tg][2];
        red[(warp * 16 + r1) * cols_t + t1] = acc[tg][3];
    }
    barrier();
    for (u32 idx = tid; idx < 16 * cols_t; idx += 128) {
        const u32 r = idx / cols_t;
        const u32 t = idx % cols_t;
        const u32 gr = row_base + r;
        if (gr < rows && t < count) {
            out[static_cast<u64>(t) * rows + gr] =
                red[(0 * 16 + r) * cols_t + t] + red[(1 * 16 + r) * cols_t + t]
              + red[(2 * 16 + r) * cols_t + t] + red[(3 * 16 + r) * cols_t + t];
        }
    }
}

KERNEL __attribute__((launch_bounds(128, 4))) void mm_wide_bf16_16r_8(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count) {
    mm_wide_bf16_16r_impl<1>(weights, input, out, columns, rows, count);
}

KERNEL __attribute__((launch_bounds(128, 4))) void mm_wide_bf16_16r_16(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count) {
    mm_wide_bf16_16r_impl<2>(weights, input, out, columns, rows, count);
}

// Ping-pong cp.async 64-row/CTA fused BF16 SwiGLU for C = 5..=8 (NTG=1, 18.4 KB)
// and C = 9..=16 (NTG=2, 20.5 KB). Overlaps up_w DMA with gate MMA and next gate_w
// DMA with up MMA (continuous 128-byte coalesced DMA, 0 bank conflicts).
// Grid: [ceil(rows/64), 1, 1], Block: 128.
template <u32 NTG>
DEVICE void mm_wide_bf16_swiglu_impl(const u8 *gate_w, const u8 *up_w,
                                     const float *input, float *out,
                                     u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_b[2][NTG * 8][32]; // 2048 B (NTG=1) or 4096 B (NTG=2)
    SHARED u32 sh_a[2][4][16][32];   // 16384 B: slot 0 = gate_w, slot 1 = up_w

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 row_base = (block_x() * 4 + warp) * 16;
    const u32 ld_t = tid >> 3;
    const u32 ld_c = tid & 7;
    const u32 ld_r = lane >> 3;
    const u32 k_steps = (columns + 15) / 16;
    if (columns == 0) return;

    const bool full_warp = (row_base + 16 <= rows) && ((columns & 63u) == 0u);
    auto issue_w = [&](u32 slot, const u8 *wptr, u32 k0) {
        const u32 k_off = k0 + ld_c * 8;
        if (full_warp) {
            #pragma unroll
            for (u32 rp = 0; rp < 4; ++rp) {
                const u32 r = rp * 4 + ld_r;
                const u32 swz = (ld_c ^ (r & 7u)) * 4;
                cp_async_bf16_16(&sh_a[slot][warp][r][swz],
                                 wptr + (static_cast<u64>(row_base + r) * columns + k_off) * 2);
            }
        } else {
            #pragma unroll
            for (u32 rp = 0; rp < 4; ++rp) {
                const u32 r = rp * 4 + ld_r;
                const u32 gr = row_base + r;
                const u32 swz = (ld_c ^ (r & 7u)) * 4;
                if (gr < rows && k_off < columns) {
                    cp_async_bf16_16(&sh_a[slot][warp][r][swz],
                                     wptr + (static_cast<u64>(gr) * columns + k_off) * 2);
                } else {
                    sh_a[slot][warp][r][swz + 0] = 0u; sh_a[slot][warp][r][swz + 1] = 0u;
                    sh_a[slot][warp][r][swz + 2] = 0u; sh_a[slot][warp][r][swz + 3] = 0u;
                }
            }
        }
        cp_async_commit();
    };
    auto load_b = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_c * 8;
        if (ld_t < NTG * 8) {
            const u32 swz = (ld_c ^ (ld_t & 7u)) * 4;
            if (ld_t < count && k_off < columns) {
                const float *xp = input + static_cast<u64>(ld_t) * columns + k_off;
                const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
                const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
                sh_b[slot][ld_t][swz + 0] = cvt_bf16x2(v0[0], v0[1]);
                sh_b[slot][ld_t][swz + 1] = cvt_bf16x2(v0[2], v0[3]);
                sh_b[slot][ld_t][swz + 2] = cvt_bf16x2(v1[0], v1[1]);
                sh_b[slot][ld_t][swz + 3] = cvt_bf16x2(v1[2], v1[3]);
            } else {
                sh_b[slot][ld_t][swz + 0] = 0u; sh_b[slot][ld_t][swz + 1] = 0u;
                sh_b[slot][ld_t][swz + 2] = 0u; sh_b[slot][ld_t][swz + 3] = 0u;
            }
        }
    };

    issue_w(0, gate_w, 0);
    load_b(0, 0);
    cp_async_wait0();
    barrier();

    float g_acc[NTG][4] = {}, u_acc[NTG][4] = {};
    u32 step = 0;
    for (u32 k0 = 0; k0 < columns; k0 += 64, ++step) {
        const u32 cur = step & 1;
        const u32 nxt = cur ^ 1;
        const u32 nk0 = k0 + 64;
        const u32 ks_base = step * 4;

        issue_w(1, up_w, k0);
        #pragma unroll
        for (u32 sub = 0; sub < 4; ++sub) {
            if (ks_base + sub < k_steps) {
                const u32 c0 = (sub * 2) ^ group;
                const u32 c1 = (sub * 2 + 1) ^ group;
                const u32 ga[4] = {
                    sh_a[0][warp][group][c0 * 4 + part],
                    sh_a[0][warp][group + 8][c0 * 4 + part],
                    sh_a[0][warp][group][c1 * 4 + part],
                    sh_a[0][warp][group + 8][c1 * 4 + part]
                };
                #pragma unroll
                for (u32 tg = 0; tg < NTG; ++tg) {
                    const u32 t = tg * 8 + group;
                    const u32 bf[2] = {sh_b[cur][t][c0 * 4 + part], sh_b[cur][t][c1 * 4 + part]};
                    mma_bf16_m16n8k16(g_acc[tg], ga, bf);
                }
            }
        }
        cp_async_wait0();
        warp_sync();

        if (nk0 < columns) {
            issue_w(0, gate_w, nk0);
            load_b(nxt, nk0);
        }
        #pragma unroll
        for (u32 sub = 0; sub < 4; ++sub) {
            if (ks_base + sub < k_steps) {
                const u32 c0 = (sub * 2) ^ group;
                const u32 c1 = (sub * 2 + 1) ^ group;
                const u32 ua[4] = {
                    sh_a[1][warp][group][c0 * 4 + part],
                    sh_a[1][warp][group + 8][c0 * 4 + part],
                    sh_a[1][warp][group][c1 * 4 + part],
                    sh_a[1][warp][group + 8][c1 * 4 + part]
                };
                #pragma unroll
                for (u32 tg = 0; tg < NTG; ++tg) {
                    const u32 t = tg * 8 + group;
                    const u32 bf[2] = {sh_b[cur][t][c0 * 4 + part], sh_b[cur][t][c1 * 4 + part]};
                    mma_bf16_m16n8k16(u_acc[tg], ua, bf);
                }
            }
        }
        if (nk0 < columns) {
            cp_async_wait0();
            barrier();
        }
    }

    const u32 r0 = row_base + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 tg = 0; tg < NTG; ++tg) {
        const u32 t0 = tg * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r0] = (g_acc[tg][0] * sigmoid(g_acc[tg][0])) * u_acc[tg][0];
        if (r0 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r0] = (g_acc[tg][1] * sigmoid(g_acc[tg][1])) * u_acc[tg][1];
        if (r1 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r1] = (g_acc[tg][2] * sigmoid(g_acc[tg][2])) * u_acc[tg][2];
        if (r1 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r1] = (g_acc[tg][3] * sigmoid(g_acc[tg][3])) * u_acc[tg][3];
    }
}

KERNEL __attribute__((launch_bounds(128, 4))) void mm_wide_bf16_swiglu_8(
                                   const u8 *gate_w, const u8 *up_w,
                                   const float *input, float *out,
                                   u32 columns, u32 rows, u32 count) {
    mm_wide_bf16_swiglu_impl<1>(gate_w, up_w, input, out, columns, rows, count);
}

KERNEL __attribute__((launch_bounds(128, 4))) void mm_wide_bf16_swiglu_16(
                                   const u8 *gate_w, const u8 *up_w,
                                   const float *input, float *out,
                                   u32 columns, u32 rows, u32 count) {
    mm_wide_bf16_swiglu_impl<2>(gate_w, up_w, input, out, columns, rows, count);
}
