// Small-batch (2 <= count <= 4) high-occupancy dp4a GEMV kernels for packed
// Q8_0, fused Q8_0 gate+up+SwiGLU, and packed Q6_K panels using linear
// `pack_q8_1_rows` activations and dynamic 128..512 thread blocks.
#pragma once
#include "projection/balanced_decode.cuh"

// Packed Q8_0 small-batch dp4a GEMV (16 rows/CTA, 4..16 warps/CTA, count <= 4).
// Grid: [ceil(rows / 16), 1, 1], Block: 128 / 256 / 512.
KERNEL void batch_decode_q8_0_dp4a(const u8 *weights, const u16 *w_scales,
                                   const u8 *act_digits, const float *act_scales,
                                   float *out, u32 columns, u32 rows, u32 count) {
    SHARED float sh_red[16][4][16];
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = warp; b < blocks; b += warps) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        const u32 ws = reinterpret_cast<const u32 *>(w_scales)[tile * 8 + group];
        const float ws0 = half_value(static_cast<u16>(ws & 0xffffu));
        const float ws1 = half_value(static_cast<u16>(ws >> 16));

        #pragma unroll
        for (u32 t = 0; t < 4; ++t) {
            if (t < count) {
                const u8 *ad = act_digits + static_cast<u64>(t) * columns + b * 32;
                const u32 x0 = *reinterpret_cast<const u32 *>(ad + part * 4);
                const u32 x1 = *reinterpret_cast<const u32 *>(ad + 16 + part * 4);
                const int p0 = dp4a_s8(a[0], x0, dp4a_s8(a[2], x1, 0));
                const int p1 = dp4a_s8(a[1], x0, dp4a_s8(a[3], x1, 0));
                const float bs = act_scales[static_cast<u64>(t) * blocks + b];
                acc0[t] += static_cast<float>(p0) * (ws0 * bs);
                acc1[t] += static_cast<float>(p1) * (ws1 * bs);
            }
        }
    }

    #pragma unroll
    for (u32 t = 0; t < 4; ++t) {
        if (t < count) {
            const float r0 = reduce_group4_f32(acc0[t]);
            const float r1 = reduce_group4_f32(acc1[t]);
            if (part == 0) {
                sh_red[warp][t][group] = r0;
                sh_red[warp][t][group + 8] = r1;
            }
        }
    }
    barrier();
    const u32 total_out = count * 16;
    if (tid < total_out) {
        const u32 t = tid >> 4;
        const u32 r = tid & 15;
        if (rg * 16 + r < rows) {
            float sum = 0.0f;
            for (u32 w = 0; w < warps; ++w) sum += sh_red[w][t][r];
            out[static_cast<u64>(t) * rows + rg * 16 + r] = sum;
        }
    }
}

// Fused packed Q8_0 gate + up + SwiGLU small-batch dp4a GEMV (count <= 4).
// Grid: [ceil(rows / 16), 1, 1], Block: 128 / 256 / 512.
KERNEL void batch_decode_q8_0_swiglu_dp4a(const u8 *gate_w, const u16 *gate_s,
                                          const u8 *up_w, const u16 *up_s,
                                          const u8 *act_digits, const float *act_scales,
                                          float *out, u32 columns, u32 rows, u32 count) {
    SHARED float sh_g[16][4][16];
    SHARED float sh_u[16][4][16];
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = warp; b < blocks; b += warps) {
        const u64 tile = static_cast<u64>(rg) * blocks + b;
        u32 ga[4], ua[4];
        int8_load4(gate_w + tile * 512 + lane * 16, ga);
        int8_load4(up_w + tile * 512 + lane * 16, ua);
        const u32 gs = reinterpret_cast<const u32 *>(gate_s)[tile * 8 + group];
        const u32 us = reinterpret_cast<const u32 *>(up_s)[tile * 8 + group];
        const float gs0 = half_value(static_cast<u16>(gs & 0xffffu));
        const float gs1 = half_value(static_cast<u16>(gs >> 16));
        const float us0 = half_value(static_cast<u16>(us & 0xffffu));
        const float us1 = half_value(static_cast<u16>(us >> 16));

        #pragma unroll
        for (u32 t = 0; t < 4; ++t) {
            if (t < count) {
                const u8 *ad = act_digits + static_cast<u64>(t) * columns + b * 32;
                const u32 x0 = *reinterpret_cast<const u32 *>(ad + part * 4);
                const u32 x1 = *reinterpret_cast<const u32 *>(ad + 16 + part * 4);
                const float bs = act_scales[static_cast<u64>(t) * blocks + b];
                const int gp0 = dp4a_s8(ga[0], x0, dp4a_s8(ga[2], x1, 0));
                const int gp1 = dp4a_s8(ga[1], x0, dp4a_s8(ga[3], x1, 0));
                const int up0 = dp4a_s8(ua[0], x0, dp4a_s8(ua[2], x1, 0));
                const int up1 = dp4a_s8(ua[1], x0, dp4a_s8(ua[3], x1, 0));
                g0[t] += static_cast<float>(gp0) * (gs0 * bs);
                g1[t] += static_cast<float>(gp1) * (gs1 * bs);
                u0[t] += static_cast<float>(up0) * (us0 * bs);
                u1[t] += static_cast<float>(up1) * (us1 * bs);
            }
        }
    }

    #pragma unroll
    for (u32 t = 0; t < 4; ++t) {
        if (t < count) {
            const float rg0 = reduce_group4_f32(g0[t]);
            const float rg1 = reduce_group4_f32(g1[t]);
            const float ru0 = reduce_group4_f32(u0[t]);
            const float ru1 = reduce_group4_f32(u1[t]);
            if (part == 0) {
                sh_g[warp][t][group] = rg0;
                sh_g[warp][t][group + 8] = rg1;
                sh_u[warp][t][group] = ru0;
                sh_u[warp][t][group + 8] = ru1;
            }
        }
    }
    barrier();
    const u32 total_out = count * 16;
    if (tid < total_out) {
        const u32 t = tid >> 4;
        const u32 r = tid & 15;
        if (rg * 16 + r < rows) {
            float gv = 0.0f, uv = 0.0f;
            for (u32 w = 0; w < warps; ++w) {
                gv += sh_g[w][t][r];
                uv += sh_u[w][t][r];
            }
            out[static_cast<u64>(t) * rows + rg * 16 + r] = (gv / (1.0f + exponential(-gv))) * uv;
        }
    }
}

// Packed Q6_K panel small-batch dp4a GEMV (16 rows/CTA, 4..16 warps/CTA, count <= 4).
// Grid: [ceil(rows / 16), 1, 1], Block: 128 / 256 / 512.
KERNEL void batch_decode_q6_panel_dp4a(const u8 *q6_panels, const u8 *act_digits,
                                       const float *act_scales, float *out,
                                       u32 columns, u32 rows, u32 count) {
    SHARED float sh_red[16][4][16];
    const u32 rg = block_x();
    if (rg * 16 >= rows) return;

    const u32 tid = thread_x();
    const u32 warps = block_size() >> 5;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 blocks = columns / 32;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 b = warp; b < blocks; b += warps) {
        const u8 *panel = q6_panels + (static_cast<u64>(rg) * blocks + b) * Q6_PANEL_BYTES;
        u32 a[4];
        int8_load4(panel + lane * 16, a);
        const u16 *sc_lo = reinterpret_cast<const u16 *>(panel + 512);
        const u16 *sc_hi = reinterpret_cast<const u16 *>(panel + 544);
        const float slo0 = half_value(sc_lo[group]);
        const float shi0 = half_value(sc_hi[group]);
        const float slo1 = half_value(sc_lo[group + 8]);
        const float shi1 = half_value(sc_hi[group + 8]);

        #pragma unroll
        for (u32 t = 0; t < 4; ++t) {
            if (t < count) {
                const u8 *ad = act_digits + static_cast<u64>(t) * columns + b * 32;
                const u32 x0 = *reinterpret_cast<const u32 *>(ad + part * 4);
                const u32 x1 = *reinterpret_cast<const u32 *>(ad + 16 + part * 4);
                const int p0_lo = dp4a_s8(a[0], x0, 0);
                const int p1_lo = dp4a_s8(a[1], x0, 0);
                const int p0_hi = dp4a_s8(a[2], x1, 0);
                const int p1_hi = dp4a_s8(a[3], x1, 0);
                const float bs = act_scales[static_cast<u64>(t) * blocks + b];
                acc0[t] += (static_cast<float>(p0_lo) * slo0 + static_cast<float>(p0_hi) * shi0) * bs;
                acc1[t] += (static_cast<float>(p1_lo) * slo1 + static_cast<float>(p1_hi) * shi1) * bs;
            }
        }
    }

    #pragma unroll
    for (u32 t = 0; t < 4; ++t) {
        if (t < count) {
            const float r0 = reduce_group4_f32(acc0[t]);
            const float r1 = reduce_group4_f32(acc1[t]);
            if (part == 0) {
                sh_red[warp][t][group] = r0;
                sh_red[warp][t][group + 8] = r1;
            }
        }
    }
    barrier();
    const u32 total_out = count * 16;
    if (tid < total_out) {
        const u32 t = tid >> 4;
        const u32 r = tid & 15;
        if (rg * 16 + r < rows) {
            float sum = 0.0f;
            for (u32 w = 0; w < warps; ++w) sum += sh_red[w][t][r];
            out[static_cast<u64>(t) * rows + rg * 16 + r] = sum;
        }
    }
}
