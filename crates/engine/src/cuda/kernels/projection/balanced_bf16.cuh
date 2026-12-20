// Coalesced Q6_K panel packer and 256-thread BF16 Tensor-Core GEMM kernels
// (mma.sync.m16n8k16.f32.bf16) for Q6_K panels, BF16, F16, Q5_K, Q5_0, and F32.
#pragma once
#include "common/encoded.cuh"

constexpr u32 Q6_PANEL_BYTES = 576;      // 16 rows x 32 cols: 512 B i8 + 64 B f16 scales
constexpr u32 Q6_PANEL_ENCODING = 0x106;

DEVICE void mma_s8_m16n8k16(int d[4], u32 a0, u32 a1, u32 b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

DEVICE u32 cvt_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

DEVICE u16 cvt_f16_from_f32(float v) {
    u16 bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(v));
    return bits;
}

DEVICE void mma_bf16_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

DEVICE void cp_async_bf16_16(void *smem_ptr, const void *glob_ptr) {
    u64 s64;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(s64) : "l"(smem_ptr));
    const u32 s32 = static_cast<u32>(s64);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s32), "l"(glob_ptr) : "memory");
}

DEVICE void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

DEVICE void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Pack Q6_K GGUF rows into coalesced 16-row x 32-col panels in exact
// mma.m16n8k16.s8 x 2 fragment order: 32 lanes x 16 i8 (code - 32) + 2 x 16 f16 sub-scales.
// Grid: [(rows/16) * (columns/32), 1, 1], Block: 32.
KERNEL void pack_q6_tiles(const u8 *source, u8 *packed, u32 columns) {
    const u32 blocks32 = columns / 32;
    const u32 index = block_x();
    const u32 rg = index / blocks32;
    const u32 blk32 = index % blocks32;
    const u32 sb = blk32 / 8;
    const u32 group = blk32 % 8;      // 0..7 (32-col group in 256-col superblock)
    const u32 plane = group & 3u;
    const u32 lshift = (plane >> 1) * 4;
    const u32 hshift = plane * 2;
    const u32 row_stride = (columns / 256) * 210;

    const u32 lane = thread_x();
    const u32 g_row = lane >> 2;      // 0..7
    const u32 part = lane & 3;        // 0..3
    u8 *panel = packed + static_cast<u64>(index) * Q6_PANEL_BYTES;

    auto read_q6_code = [&](u32 r_local, u32 j) -> i8 {
        const u32 row = rg * 16 + r_local;
        const u8 *blk = source + static_cast<u64>(row) * row_stride + sb * 210;
        const u32 lo = (blk[(group >> 2) * 64 + (plane & 1u) * 32 + j] >> lshift) & 15u;
        const u32 hi = (blk[128 + (group >> 2) * 32 + j] >> hshift) & 3u;
        return static_cast<i8>(static_cast<int>(lo | (hi << 4)) - 32);
    };

    i8 dst16[16];
    const u32 k_lo = part * 4;
    const u32 k_hi = 16 + part * 4;
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        dst16[i]      = read_q6_code(g_row, k_lo + i);
        dst16[4 + i]  = read_q6_code(g_row + 8, k_lo + i);
        dst16[8 + i]  = read_q6_code(g_row, k_hi + i);
        dst16[12 + i] = read_q6_code(g_row + 8, k_hi + i);
    }
    const u32 *src4 = reinterpret_cast<const u32 *>(dst16);
    u32 *dst4 = reinterpret_cast<u32 *>(panel + lane * 16);
    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];

    if (lane < 16) {
        const u32 row = rg * 16 + lane;
        const u8 *blk = source + static_cast<u64>(row) * row_stride + sb * 210;
        const float d = half_value(encoded_u16(blk + 208));
        const float sc_lo = d * static_cast<float>(static_cast<i8>(blk[192 + group * 2]));
        const float sc_hi = d * static_cast<float>(static_cast<i8>(blk[192 + group * 2 + 1]));
        reinterpret_cast<u16 *>(panel + 512)[lane] = cvt_f16_from_f32(sc_lo);
        reinterpret_cast<u16 *>(panel + 544)[lane] = cvt_f16_from_f32(sc_hi);
    }
}

// 128x64 (8x1 warp layout) INT8 Tensor-Core GEMM for packed Q6_K panels x Q8_1.
// Zero A shared memory, 2-slot shared B ring buffer (4608 B -> 1 barrier/block!).
// Grid: [ceil(count/64), ceil(rows/128), 1], Block: 256.
KERNEL __attribute__((launch_bounds(256, 4))) void mm_q6_panel(
                        const u8 *q6_panels, const u8 *act_digits,
                        const float *act_scales, float *out,
                        u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_b[2][8][2][32];    // 4096 B, 0 bank conflicts
    SHARED float sh_b_sc[2][8][8];   // 512 B

    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    const u32 tg_cta = block_x() * 8;
    const u32 rg_cta = block_y() * 8;
    if (rg_cta * 16 >= rows || tg_cta * 8 >= count) return;

    const u32 total_rg = rows / 16;
    const u32 total_tg = (count + 7) / 8;
    const u32 rg_me = rg_cta + warp;
    const u32 rg_ld = rg_me < total_rg ? rg_me : rg_cta;
    const u32 tg_ld = tg_cta + warp < total_tg ? (tg_cta + warp) : tg_cta;

    float acc[8][4] = {};

    for (u32 b = 0; b < blocks; ++b) {
        const u32 s = b & 1;
        const u64 item = static_cast<u64>(tg_ld) * blocks + b;
        u32 tmpb[2];
        int8_load2(act_digits + item * 256 + lane * 8, tmpb);
        sh_b[s][warp][0][lane] = tmpb[0];
        sh_b[s][warp][1][lane] = tmpb[1];
        if (lane < 8) sh_b_sc[s][warp][lane] = act_scales[item * 8 + lane];

        const u8 *panel = q6_panels
            + (static_cast<u64>(rg_ld) * blocks + b) * Q6_PANEL_BYTES;
        u32 a[4];
        int8_load4(panel + lane * 16, a);
        const u16 *sc_lo = reinterpret_cast<const u16 *>(panel + 512);
        const u16 *sc_hi = reinterpret_cast<const u16 *>(panel + 544);
        const float s_lo0 = half_value(sc_lo[group]);
        const float s_lo1 = half_value(sc_lo[group + 8]);
        const float s_hi0 = half_value(sc_hi[group]);
        const float s_hi1 = half_value(sc_hi[group + 8]);
        barrier();

        #pragma unroll
        for (u32 ni = 0; ni < 8; ++ni) {
            const u32 b_lo = sh_b[s][ni][0][lane];
            const u32 b_hi = sh_b[s][ni][1][lane];
            const float bs0 = sh_b_sc[s][ni][part * 2];
            const float bs1 = sh_b_sc[s][ni][part * 2 + 1];
            int d_lo[4], d_hi[4];
            mma_s8_m16n8k16(d_lo, a[0], a[1], b_lo);
            mma_s8_m16n8k16(d_hi, a[2], a[3], b_hi);
            acc[ni][0] += (static_cast<float>(d_lo[0]) * s_lo0 + static_cast<float>(d_hi[0]) * s_hi0) * bs0;
            acc[ni][1] += (static_cast<float>(d_lo[1]) * s_lo0 + static_cast<float>(d_hi[1]) * s_hi0) * bs1;
            acc[ni][2] += (static_cast<float>(d_lo[2]) * s_lo1 + static_cast<float>(d_hi[2]) * s_hi1) * bs0;
            acc[ni][3] += (static_cast<float>(d_lo[3]) * s_lo1 + static_cast<float>(d_hi[3]) * s_hi1) * bs1;
        }
    }

    const u32 r0 = rg_me * 16 + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 8; ++ni) {
        const u32 t0 = (tg_cta + ni) * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r0] = acc[ni][0];
        if (r0 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r0] = acc[ni][1];
        if (r1 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r1] = acc[ni][2];
        if (r1 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r1] = acc[ni][3];
    }
}

// Fast 8-element BF16 load/dequant for BF16/F16/F32/Q5_K/Q5_0/raw Q6_K.
DEVICE void load_weight_bf16x8(const u8 *weights, u32 row, u32 columns,
                               u32 k, u32 kind, u32 out_u32[4]) {
    if (kind == 1) {
        int8_load4(weights + (static_cast<u64>(row) * columns + k) * 2, out_u32);
        return;
    }
    if (kind == 0) {
        const float *p = reinterpret_cast<const float *>(weights)
            + static_cast<u64>(row) * columns + k;
        const F32x4 v0 = *reinterpret_cast<const F32x4 *>(p);
        const F32x4 v1 = *reinterpret_cast<const F32x4 *>(p + 4);
        out_u32[0] = cvt_bf16x2(v0[0], v0[1]);
        out_u32[1] = cvt_bf16x2(v0[2], v0[3]);
        out_u32[2] = cvt_bf16x2(v1[0], v1[1]);
        out_u32[3] = cvt_bf16x2(v1[2], v1[3]);
        return;
    }
    if (kind == 2) {
        const u16 *p = reinterpret_cast<const u16 *>(weights)
            + static_cast<u64>(row) * columns + k;
        #pragma unroll
        for (u32 i = 0; i < 4; ++i)
            out_u32[i] = cvt_bf16x2(half_value(p[i * 2]), half_value(p[i * 2 + 1]));
        return;
    }
    const u8 *row_ptr = weights + static_cast<u64>(row) * encoded_row_bytes(kind, columns);
    float vals[8];
    #pragma unroll
    for (u32 e = 0; e < 8; ++e) vals[e] = encoded_weight(row_ptr, k + e, kind);
    #pragma unroll
    for (u32 p = 0; p < 4; ++p)
        out_u32[p] = cvt_bf16x2(vals[p * 2], vals[p * 2 + 1]);
}

// 256-thread (8-warp 4x2) shared-memory tiled BF16 Tensor-Core GEMM with BK=32
// (2 MMA k-steps per barrier) for native BF16, F16, Q5_K, Q5_0, and F32.
// Grid: [ceil(rows/64), ceil(count/64), 1], Block: 256.
KERNEL void mm_bf16_encoded(const u8 *weights, const float *input, float *out,
                            u32 columns, u32 rows, u32 count, u32 kind) {
    SHARED u32 sh_a[64][18];       // 64 rows x 32 bf16 (16 u32 + 2 pad) = 4608 B
    SHARED u32 sh_b[64][18];       // 64 toks x 32 bf16 = 4608 B

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 wy = warp >> 1;
    const u32 wx = warp & 1;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;

    const u32 tok_base = block_x() * 64;
    const u32 row_base = block_y() * 64;
    if (row_base >= rows || tok_base >= count) return;

    const u32 ld_row = tid >> 2;        // 0..63
    const u32 ld_q = tid & 3;           // 0..3 -> 8 bf16 (4 u32) each -> 32 bf16/row!

    float acc[4][4] = {};

    for (u32 k0 = 0; k0 < columns; k0 += 32) {
        const u32 gr = row_base + ld_row;
        const u32 k_off = k0 + ld_q * 8;
        if (gr < rows && k_off < columns) {
            u32 w4[4];
            load_weight_bf16x8(weights, gr, columns, k_off, kind, w4);
            sh_a[ld_row][ld_q * 4 + 0] = w4[0];
            sh_a[ld_row][ld_q * 4 + 1] = w4[1];
            sh_a[ld_row][ld_q * 4 + 2] = w4[2];
            sh_a[ld_row][ld_q * 4 + 3] = w4[3];
        } else {
            sh_a[ld_row][ld_q * 4 + 0] = 0;
            sh_a[ld_row][ld_q * 4 + 1] = 0;
            sh_a[ld_row][ld_q * 4 + 2] = 0;
            sh_a[ld_row][ld_q * 4 + 3] = 0;
        }

        const u32 gt = tok_base + ld_row;
        if (gt < count && k_off < columns) {
            const float *xp = input + static_cast<u64>(gt) * columns + k_off;
            const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            sh_b[ld_row][ld_q * 4 + 0] = cvt_bf16x2(v0[0], v0[1]);
            sh_b[ld_row][ld_q * 4 + 1] = cvt_bf16x2(v0[2], v0[3]);
            sh_b[ld_row][ld_q * 4 + 2] = cvt_bf16x2(v1[0], v1[1]);
            sh_b[ld_row][ld_q * 4 + 3] = cvt_bf16x2(v1[2], v1[3]);
        } else {
            sh_b[ld_row][ld_q * 4 + 0] = 0;
            sh_b[ld_row][ld_q * 4 + 1] = 0;
            sh_b[ld_row][ld_q * 4 + 2] = 0;
            sh_b[ld_row][ld_q * 4 + 3] = 0;
        }
        barrier();

        const u32 r0 = wy * 16 + group;
        const u32 r1 = r0 + 8;
        #pragma unroll
        for (u32 ks = 0; ks < 2; ++ks) {
            const u32 kb = ks * 8;
            u32 a_frag[4] = {
                sh_a[r0][kb + part],
                sh_a[r1][kb + part],
                sh_a[r0][kb + part + 4],
                sh_a[r1][kb + part + 4]
            };
            #pragma unroll
            for (u32 ni = 0; ni < 4; ++ni) {
                const u32 t = wx * 32 + ni * 8 + group;
                u32 b_frag[2] = {sh_b[t][kb + part], sh_b[t][kb + part + 4]};
                mma_bf16_m16n8k16(acc[ni], a_frag, b_frag);
            }
        }
        barrier();
    }

    const u32 r0 = row_base + wy * 16 + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 4; ++ni) {
        const u32 t0 = tok_base + wx * 32 + ni * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r0] = acc[ni][0];
        if (r0 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r0] = acc[ni][1];
        if (r1 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r1] = acc[ni][2];
        if (r1 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r1] = acc[ni][3];
    }
}

// Coalesced F32x4 small-row GEMM for small F32/BF16/F16 tensors (rows <= 32,
// e.g. F32 beta/alpha projections): 32 rows x 8 tokens per CTA (256 threads =
// 8 warps x 4 rows), 100% coalesced 128-bit loads over 128 columns/iteration!
// Grid: [ceil(count/8), ceil(rows/32), 1], Block: 256.
KERNEL void mm_bf16_small(const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count, u32 kind) {
    SHARED float sh_x[8][128];       // 4096 B: 8 tokens x 128 floats

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;       // 0..7 -> 4 rows each = 32 rows/CTA
    const u32 lane = tid & 31;       // 0..31 -> 4 contiguous floats = 128 cols!
    const u32 tok_base = block_x() * 8;
    const u32 row_base = block_y() * 32;
    if (row_base >= rows || tok_base >= count) return;

    const u32 ld_t = tid >> 5;       // 0..7
    const u32 ld_q = tid & 31;       // 0..31 -> F32x4!
    float acc[4][8] = {};

    for (u32 k0 = 0; k0 < columns; k0 += 128) {
        const u32 gt = tok_base + ld_t;
        const u32 k_off = k0 + ld_q * 4;
        if (gt < count && k_off + 4 <= columns) {
            const F32x4 xv = *reinterpret_cast<const F32x4 *>(
                input + static_cast<u64>(gt) * columns + k_off);
            *reinterpret_cast<F32x4 *>(&sh_x[ld_t][ld_q * 4]) = xv;
        } else {
            #pragma unroll
            for (u32 e = 0; e < 4; ++e) {
                sh_x[ld_t][ld_q * 4 + e] = (gt < count && k_off + e < columns)
                    ? input[static_cast<u64>(gt) * columns + k_off + e] : 0.0f;
            }
        }
        barrier();

        const u32 kw = k0 + lane * 4;
        #pragma unroll
        for (u32 ri = 0; ri < 4; ++ri) {
            const u32 gr = row_base + warp * 4 + ri;
            if (gr >= rows || kw >= columns) continue;
            float w[4];
            if (kind == 0 && kw + 4 <= columns) {
                const F32x4 wv = *reinterpret_cast<const F32x4 *>(
                    reinterpret_cast<const float *>(weights) + static_cast<u64>(gr) * columns + kw);
                w[0] = wv[0]; w[1] = wv[1]; w[2] = wv[2]; w[3] = wv[3];
            } else {
                const u8 *rp = weights + static_cast<u64>(gr) * encoded_row_bytes(kind, columns);
                #pragma unroll
                for (u32 e = 0; e < 4; ++e) {
                    w[e] = (kw + e < columns) ? encoded_weight(rp, kw + e, kind) : 0.0f;
                }
            }
            #pragma unroll
            for (u32 ti = 0; ti < 8; ++ti) {
                const F32x4 xv = *reinterpret_cast<const F32x4 *>(&sh_x[ti][lane * 4]);
                acc[ri][ti] += w[0] * xv[0] + w[1] * xv[1] + w[2] * xv[2] + w[3] * xv[3];
            }
        }
        barrier();
    }

    #pragma unroll
    for (u32 ri = 0; ri < 4; ++ri) {
        const u32 gr = row_base + warp * 4 + ri;
        if (gr >= rows) continue;
        #pragma unroll
        for (u32 ti = 0; ti < 8; ++ti) {
            const float sum = warp_sum(acc[ri][ti]);
            if (lane == 0 && tok_base + ti < count) {
                out[static_cast<u64>(tok_base + ti) * rows + gr] = sum;
            }
        }
    }
}
