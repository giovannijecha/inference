// High-throughput cp.async software-pipelined BF16 Tensor-Core prefill (count >= 17)
// and wide-matrix fused SwiGLU small-M (C = 5..=16) kernels with zero `pack_bf16_b`.
#pragma once
#include "projection/balanced_bf16.cuh"

// 128x64 (8-warp 4x2) cp.async 2-stage pipelined XOR-swizzled native BF16
// Tensor-Core GEMM (24 KB smem, 0 bank conflicts, overlapped weight DMA + MMA).
// Grid: [ceil(count / 64), ceil(rows / 128), 1], Block: 256.
KERNEL __attribute__((launch_bounds(256, 3))) void mm_bf16_128x64(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_a[2][128][16];     // 16384 B (XOR-swizzled, 16-byte aligned)
    SHARED u32 sh_b[2][64][16];      // 8192 B  (total 24576 B)

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 wy = warp >> 1;
    const u32 wx = warp & 1;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;

    const u32 tok_base = block_x() * 64;
    const u32 row_base = block_y() * 128;
    if (row_base >= rows || tok_base >= count || columns == 0) return;

    const u32 ld_row = tid >> 2;     // 0..63
    const u32 ld_q = tid & 3;        // 0..3 -> 8 bf16 (16 B) each
    const u32 swz0 = (ld_q ^ ((ld_row >> 1) & 3u)) * 4;
    const u32 swz1 = (ld_q ^ (((64 + ld_row) >> 1) & 3u)) * 4;
    const u32 gr0 = row_base + ld_row;
    const u32 gr1 = row_base + 64 + ld_row;
    const u32 gt = tok_base + ld_row;

    auto issue_a = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_q * 8;
        if (gr0 < rows && k_off < columns) {
            cp_async_bf16_16(&sh_a[slot][ld_row][swz0], weights + (static_cast<u64>(gr0) * columns + k_off) * 2);
        } else {
            sh_a[slot][ld_row][swz0 + 0] = 0u; sh_a[slot][ld_row][swz0 + 1] = 0u;
            sh_a[slot][ld_row][swz0 + 2] = 0u; sh_a[slot][ld_row][swz0 + 3] = 0u;
        }
        if (gr1 < rows && k_off < columns) {
            cp_async_bf16_16(&sh_a[slot][64 + ld_row][swz1], weights + (static_cast<u64>(gr1) * columns + k_off) * 2);
        } else {
            sh_a[slot][64 + ld_row][swz1 + 0] = 0u; sh_a[slot][64 + ld_row][swz1 + 1] = 0u;
            sh_a[slot][64 + ld_row][swz1 + 2] = 0u; sh_a[slot][64 + ld_row][swz1 + 3] = 0u;
        }
        cp_async_commit();
    };
    auto load_b = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_q * 8;
        if (gt < count && k_off < columns) {
            const float *xp = input + static_cast<u64>(gt) * columns + k_off;
            const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            sh_b[slot][ld_row][swz0 + 0] = cvt_bf16x2(v0[0], v0[1]);
            sh_b[slot][ld_row][swz0 + 1] = cvt_bf16x2(v0[2], v0[3]);
            sh_b[slot][ld_row][swz0 + 2] = cvt_bf16x2(v1[0], v1[1]);
            sh_b[slot][ld_row][swz0 + 3] = cvt_bf16x2(v1[2], v1[3]);
        } else {
            sh_b[slot][ld_row][swz0 + 0] = 0u; sh_b[slot][ld_row][swz0 + 1] = 0u;
            sh_b[slot][ld_row][swz0 + 2] = 0u; sh_b[slot][ld_row][swz0 + 3] = 0u;
        }
    };

    issue_a(0, 0);
    load_b(0, 0);
    cp_async_wait0();
    barrier();

    float acc[2][4][4] = {};
    u32 step = 0;
    for (u32 k0 = 0; k0 < columns; k0 += 32, ++step) {
        const u32 cur = step & 1;
        const u32 nxt = cur ^ 1;
        const u32 nk0 = k0 + 32;
        if (nk0 < columns) issue_a(nxt, nk0);

        #pragma unroll
        for (u32 ks = 0; ks < 2; ++ks) {
            const u32 q0 = ks * 2;
            const u32 q1 = q0 + 1;
            u32 b_frag[4][2];
            #pragma unroll
            for (u32 ni = 0; ni < 4; ++ni) {
                const u32 t = wx * 32 + ni * 8 + group;
                const u32 ts = (t >> 1) & 3u;
                b_frag[ni][0] = sh_b[cur][t][(q0 ^ ts) * 4 + part];
                b_frag[ni][1] = sh_b[cur][t][(q1 ^ ts) * 4 + part];
            }
            #pragma unroll
            for (u32 mi = 0; mi < 2; ++mi) {
                const u32 r0 = wy * 32 + mi * 16 + group;
                const u32 r1 = r0 + 8;
                const u32 rs0 = (r0 >> 1) & 3u;
                const u32 rs1 = (r1 >> 1) & 3u;
                const u32 a_frag[4] = {
                    sh_a[cur][r0][(q0 ^ rs0) * 4 + part], sh_a[cur][r1][(q0 ^ rs1) * 4 + part],
                    sh_a[cur][r0][(q1 ^ rs0) * 4 + part], sh_a[cur][r1][(q1 ^ rs1) * 4 + part]
                };
                #pragma unroll
                for (u32 ni = 0; ni < 4; ++ni) mma_bf16_m16n8k16(acc[mi][ni], a_frag, b_frag[ni]);
            }
        }

        if (nk0 < columns) {
            load_b(nxt, nk0);
            cp_async_wait0();
            barrier();
        }
    }

    #pragma unroll
    for (u32 mi = 0; mi < 2; ++mi) {
        const u32 r0 = row_base + wy * 32 + mi * 16 + group;
        const u32 r1 = r0 + 8;
        #pragma unroll
        for (u32 ni = 0; ni < 4; ++ni) {
            const u32 t0 = tok_base + wx * 32 + ni * 8 + part * 2;
            const u32 t1 = t0 + 1;
            if (r0 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r0] = acc[mi][ni][0];
            if (r0 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r0] = acc[mi][ni][1];
            if (r1 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r1] = acc[mi][ni][2];
            if (r1 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r1] = acc[mi][ni][3];
        }
    }
}

// 32x64 (4-warp 2x2) cp.async 2-stage BF16 prefill GEMM for narrow matrices /
// short prompts (12 KB smem, 4x more CTAs than 128x64 to saturate all SMs).
// Grid: [ceil(count / 64), ceil(rows / 32), 1], Block: 128.
KERNEL __attribute__((launch_bounds(128, 6))) void mm_bf16_32x64(
                          const u8 *weights, const float *input, float *out,
                          u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_a[2][32][16];      // 4096 B
    SHARED u32 sh_b[2][64][16];      // 8192 B (total 12288 B)

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 wy = warp >> 1;        // 0..1 -> 16 rows
    const u32 wx = warp & 1;         // 0..1 -> 32 tokens
    const u32 group = lane >> 2;
    const u32 part = lane & 3;

    const u32 tok_base = block_x() * 64;
    const u32 row_base = block_y() * 32;
    if (row_base >= rows || tok_base >= count || columns == 0) return;

    const u32 ld_row = tid >> 2;     // 0..31
    const u32 ld_q = tid & 3;        // 0..3 -> 8 bf16 (16 B)
    const u32 swz_a = (ld_q ^ ((ld_row >> 1) & 3u)) * 4;
    const u32 swz_b1 = (ld_q ^ (((32 + ld_row) >> 1) & 3u)) * 4;
    const u32 gr = row_base + ld_row;
    const u32 gt0 = tok_base + ld_row;
    const u32 gt1 = tok_base + 32 + ld_row;

    auto issue_a = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_q * 8;
        if (gr < rows && k_off < columns) {
            cp_async_bf16_16(&sh_a[slot][ld_row][swz_a], weights + (static_cast<u64>(gr) * columns + k_off) * 2);
        } else {
            sh_a[slot][ld_row][swz_a + 0] = 0u; sh_a[slot][ld_row][swz_a + 1] = 0u;
            sh_a[slot][ld_row][swz_a + 2] = 0u; sh_a[slot][ld_row][swz_a + 3] = 0u;
        }
        cp_async_commit();
    };
    auto load_b = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_q * 8;
        if (gt0 < count && k_off < columns) {
            const float *xp = input + static_cast<u64>(gt0) * columns + k_off;
            const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            sh_b[slot][ld_row][swz_a + 0] = cvt_bf16x2(v0[0], v0[1]);
            sh_b[slot][ld_row][swz_a + 1] = cvt_bf16x2(v0[2], v0[3]);
            sh_b[slot][ld_row][swz_a + 2] = cvt_bf16x2(v1[0], v1[1]);
            sh_b[slot][ld_row][swz_a + 3] = cvt_bf16x2(v1[2], v1[3]);
        } else {
            sh_b[slot][ld_row][swz_a + 0] = 0u; sh_b[slot][ld_row][swz_a + 1] = 0u;
            sh_b[slot][ld_row][swz_a + 2] = 0u; sh_b[slot][ld_row][swz_a + 3] = 0u;
        }
        if (gt1 < count && k_off < columns) {
            const float *xp = input + static_cast<u64>(gt1) * columns + k_off;
            const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            sh_b[slot][32 + ld_row][swz_b1 + 0] = cvt_bf16x2(v0[0], v0[1]);
            sh_b[slot][32 + ld_row][swz_b1 + 1] = cvt_bf16x2(v0[2], v0[3]);
            sh_b[slot][32 + ld_row][swz_b1 + 2] = cvt_bf16x2(v1[0], v1[1]);
            sh_b[slot][32 + ld_row][swz_b1 + 3] = cvt_bf16x2(v1[2], v1[3]);
        } else {
            sh_b[slot][32 + ld_row][swz_b1 + 0] = 0u; sh_b[slot][32 + ld_row][swz_b1 + 1] = 0u;
            sh_b[slot][32 + ld_row][swz_b1 + 2] = 0u; sh_b[slot][32 + ld_row][swz_b1 + 3] = 0u;
        }
    };

    issue_a(0, 0);
    load_b(0, 0);
    cp_async_wait0();
    barrier();

    float acc[4][4] = {};
    const u32 r0_s = wy * 16 + group;
    const u32 r1_s = r0_s + 8;
    const u32 rs = (r0_s >> 1) & 3u;
    u32 step = 0;
    for (u32 k0 = 0; k0 < columns; k0 += 32, ++step) {
        const u32 cur = step & 1;
        const u32 nxt = cur ^ 1;
        const u32 nk0 = k0 + 32;
        if (nk0 < columns) { issue_a(nxt, nk0); load_b(nxt, nk0); }
        #pragma unroll
        for (u32 ks = 0; ks < 2; ++ks) {
            const u32 q0 = ks * 2;
            const u32 q1 = q0 + 1;
            const u32 a_frag[4] = {
                sh_a[cur][r0_s][(q0 ^ rs) * 4 + part], sh_a[cur][r1_s][(q0 ^ rs) * 4 + part],
                sh_a[cur][r0_s][(q1 ^ rs) * 4 + part], sh_a[cur][r1_s][(q1 ^ rs) * 4 + part]
            };
            #pragma unroll
            for (u32 ni = 0; ni < 4; ++ni) {
                const u32 t = wx * 32 + ni * 8 + group;
                const u32 ts = (t >> 1) & 3u;
                const u32 bf[2] = {sh_b[cur][t][(q0 ^ ts) * 4 + part], sh_b[cur][t][(q1 ^ ts) * 4 + part]};
                mma_bf16_m16n8k16(acc[ni], a_frag, bf);
            }
        }
        if (nk0 < columns) { cp_async_wait0(); barrier(); }
    }

    const u32 r0 = row_base + r0_s;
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

// 64x64 (8-warp 4x2) cp.async 2-stage pipelined fused BF16 SwiGLU prefill GEMM.
// Grid: [ceil(count / 64), ceil(rows / 64), 1], Block: 256. 24 KB smem, 0 conflicts.
KERNEL __attribute__((launch_bounds(256, 3))) void mm_bf16_swiglu(
                          const u8 *gate_w, const u8 *up_w, const float *input,
                          float *out, u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_g[2][64][16];      // 8192 B
    SHARED u32 sh_u[2][64][16];      // 8192 B
    SHARED u32 sh_b[2][64][16];      // 8192 B  (total 24576 B)

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 wy = warp >> 1;
    const u32 wx = warp & 1;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;

    const u32 tok_base = block_x() * 64;
    const u32 row_base = block_y() * 64;
    if (row_base >= rows || tok_base >= count || columns == 0) return;

    const u32 ld_row = tid >> 2;
    const u32 ld_q = tid & 3;
    const u32 swz0 = (ld_q ^ ((ld_row >> 1) & 3u)) * 4;
    const u32 gr = row_base + ld_row;
    const u32 gt = tok_base + ld_row;

    auto issue_gu = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_q * 8;
        if (gr < rows && k_off < columns) {
            const u64 boff = (static_cast<u64>(gr) * columns + k_off) * 2;
            cp_async_bf16_16(&sh_g[slot][ld_row][swz0], gate_w + boff);
            cp_async_bf16_16(&sh_u[slot][ld_row][swz0], up_w + boff);
        } else {
            sh_g[slot][ld_row][swz0 + 0] = 0u; sh_g[slot][ld_row][swz0 + 1] = 0u;
            sh_g[slot][ld_row][swz0 + 2] = 0u; sh_g[slot][ld_row][swz0 + 3] = 0u;
            sh_u[slot][ld_row][swz0 + 0] = 0u; sh_u[slot][ld_row][swz0 + 1] = 0u;
            sh_u[slot][ld_row][swz0 + 2] = 0u; sh_u[slot][ld_row][swz0 + 3] = 0u;
        }
        cp_async_commit();
    };
    auto load_b = [&](u32 slot, u32 k0) {
        const u32 k_off = k0 + ld_q * 8;
        if (gt < count && k_off < columns) {
            const float *xp = input + static_cast<u64>(gt) * columns + k_off;
            const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4);
            sh_b[slot][ld_row][swz0 + 0] = cvt_bf16x2(v0[0], v0[1]);
            sh_b[slot][ld_row][swz0 + 1] = cvt_bf16x2(v0[2], v0[3]);
            sh_b[slot][ld_row][swz0 + 2] = cvt_bf16x2(v1[0], v1[1]);
            sh_b[slot][ld_row][swz0 + 3] = cvt_bf16x2(v1[2], v1[3]);
        } else {
            sh_b[slot][ld_row][swz0 + 0] = 0u; sh_b[slot][ld_row][swz0 + 1] = 0u;
            sh_b[slot][ld_row][swz0 + 2] = 0u; sh_b[slot][ld_row][swz0 + 3] = 0u;
        }
    };

    issue_gu(0, 0);
    load_b(0, 0);
    cp_async_wait0();
    barrier();

    float g_acc[4][4] = {}, u_acc[4][4] = {};
    u32 step = 0;
    for (u32 k0 = 0; k0 < columns; k0 += 32, ++step) {
        const u32 cur = step & 1;
        const u32 nxt = cur ^ 1;
        const u32 nk0 = k0 + 32;
        if (nk0 < columns) issue_gu(nxt, nk0);

        const u32 r0 = wy * 16 + group;
        const u32 r1 = r0 + 8;
        const u32 rs0 = (r0 >> 1) & 3u;
        const u32 rs1 = (r1 >> 1) & 3u;
        #pragma unroll
        for (u32 ks = 0; ks < 2; ++ks) {
            const u32 q0 = ks * 2;
            const u32 q1 = q0 + 1;
            const u32 ga[4] = {
                sh_g[cur][r0][(q0 ^ rs0) * 4 + part], sh_g[cur][r1][(q0 ^ rs1) * 4 + part],
                sh_g[cur][r0][(q1 ^ rs0) * 4 + part], sh_g[cur][r1][(q1 ^ rs1) * 4 + part]
            };
            const u32 ua[4] = {
                sh_u[cur][r0][(q0 ^ rs0) * 4 + part], sh_u[cur][r1][(q0 ^ rs1) * 4 + part],
                sh_u[cur][r0][(q1 ^ rs0) * 4 + part], sh_u[cur][r1][(q1 ^ rs1) * 4 + part]
            };
            #pragma unroll
            for (u32 ni = 0; ni < 4; ++ni) {
                const u32 t = wx * 32 + ni * 8 + group;
                const u32 ts = (t >> 1) & 3u;
                const u32 bf[2] = {sh_b[cur][t][(q0 ^ ts) * 4 + part], sh_b[cur][t][(q1 ^ ts) * 4 + part]};
                mma_bf16_m16n8k16(g_acc[ni], ga, bf);
                mma_bf16_m16n8k16(u_acc[ni], ua, bf);
            }
        }

        if (nk0 < columns) {
            load_b(nxt, nk0);
            cp_async_wait0();
            barrier();
        }
    }

    const u32 r0 = row_base + wy * 16 + group;
    const u32 r1 = r0 + 8;
    #pragma unroll
    for (u32 ni = 0; ni < 4; ++ni) {
        const u32 t0 = tok_base + wx * 32 + ni * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r0] = (g_acc[ni][0] * sigmoid(g_acc[ni][0])) * u_acc[ni][0];
        if (r0 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r0] = (g_acc[ni][1] * sigmoid(g_acc[ni][1])) * u_acc[ni][1];
        if (r1 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r1] = (g_acc[ni][2] * sigmoid(g_acc[ni][2])) * u_acc[ni][2];
        if (r1 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r1] = (g_acc[ni][3] * sigmoid(g_acc[ni][3])) * u_acc[ni][3];
    }
}
