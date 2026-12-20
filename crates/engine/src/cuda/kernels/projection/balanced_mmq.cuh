// Single-pass Q8_1 activation packing and L2-swizzled 128x64 (8x1 warp layout)
// INT8 Tensor-Core GEMM (mmq) for Q8_0 and Q4_K on sm_120.
// Each of the 8 warps owns 1 distinct A row-group (16 rows) kept directly in
// registers (zero A shared memory!), while all 8 warps share 64 B tokens via a
// 2-slot ring buffer (only 5 KB shared, 1 CTA barrier per k-block!).
#pragma once
#include "projection/projection_int8.cuh"
#include "common/q4_tiles.cuh"

DEVICE void mma_s8_m16n8k32(int d[4], const u32 a[4], const u32 b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

DEVICE u32 cvt_tf32(float v) {
    u32 out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
    return out;
}

DEVICE void mma_tf32_m16n8k8(float d[4], const u32 a[4], const u32 b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

DEVICE u32 pack_i8x4(int v0, int v1, int v2, int v3) {
    return (static_cast<u32>(v0) & 0xffu)
        | ((static_cast<u32>(v1) & 0xffu) << 8)
        | ((static_cast<u32>(v2) & 0xffu) << 16)
        | ((static_cast<u32>(v3) & 0xffu) << 24);
}

// Single-pass Q8_1 activation quantizer in exact mma.m16n8k32 B-fragment layout.
KERNEL void pack_q8_1(const float *input, u8 *digits, float *scales, float *sums,
                      u32 columns, u32 count) {
    const u32 blocks = columns / 32;
    const u32 item = block_x() * (block_size() / 32) + thread_x() / 32;
    if (item >= ((count + 7) / 8) * blocks) return;

    const u32 tg = item / blocks;
    const u32 block = item % blocks;
    const u32 lane = thread_x() & 31;
    const u32 local_t = lane >> 2;
    const u32 within = lane & 3;
    const u32 token = tg * 8 + local_t;

    float v[8];
    float amax = 0.0f;
    if (token < count) {
        const float *src = input + static_cast<u64>(token) * columns + block * 32;
        const F32x4 lo = *reinterpret_cast<const F32x4 *>(src + within * 4);
        const F32x4 hi = *reinterpret_cast<const F32x4 *>(src + 16 + within * 4);
        v[0] = lo[0]; v[1] = lo[1]; v[2] = lo[2]; v[3] = lo[3];
        v[4] = hi[0]; v[5] = hi[1]; v[6] = hi[2]; v[7] = hi[3];
        #pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            const float a = v[i] < 0.0f ? -v[i] : v[i];
            amax = a > amax ? a : amax;
        }
    } else {
        #pragma unroll
        for (u32 i = 0; i < 8; ++i) v[i] = 0.0f;
    }

    #pragma unroll
    for (u32 bit = 2; bit != 0; bit >>= 1) {
        const float oa = shuffle_xor(amax, bit);
        amax = oa > amax ? oa : amax;
    }

    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q[8];
    int q_sum = 0;
    #pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        int r = int8_round_small(v[i] * inv);
        if (r > 127) r = 127;
        if (r < -127) r = -127;
        q[i] = r;
        q_sum += r;
    }
    #pragma unroll
    for (u32 bit = 2; bit != 0; bit >>= 1) {
        q_sum += static_cast<int>(int8_shuffle_xor(static_cast<u32>(q_sum), bit));
    }
    const u32 w0 = pack_i8x4(q[0], q[1], q[2], q[3]);
    const u32 w1 = pack_i8x4(q[4], q[5], q[6], q[7]);
    *reinterpret_cast<u64 *>(digits + static_cast<u64>(item) * 256 + lane * 8) =
        static_cast<u64>(w0) | (static_cast<u64>(w1) << 32);

    if (within == 0) {
        scales[item * 8 + local_t] = scale;
        sums[item * 8 + local_t] = scale * static_cast<float>(q_sum);
    }
}

// 128x64 (8x1 warp layout) INT8 Tensor-Core GEMM for Q8_0 x Q8_1.
// A stays in warp-private registers (zero sh_a!), B uses a 2-slot shared ring
// buffer (4608 B total -> 1 barrier per k-block, ~64 regs -> 3-4 CTAs/SM!).
// Grid: [ceil(count/64), ceil(rows/128), 1], Block: 256.
KERNEL void mmq_q8_0(const u8 *weights, const u16 *w_scales,
                     const u8 *act_digits, const float *act_scales,
                     float *out, u32 columns, u32 rows, u32 count) {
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

    const u32 total_rg = (rows + 15) / 16;
    const u32 total_tg = (count + 7) / 8;
    const u32 rg_me = rg_cta + warp;
    const u32 rg_ld = rg_me < total_rg ? rg_me : rg_cta;
    const u32 tg_ld = tg_cta + warp < total_tg ? (tg_cta + warp) : tg_cta;

    float acc[8][4] = {};

    for (u32 b = 0; b < blocks; ++b) {
        const u32 s = b & 1;
        // Load B[tg_ld] into ring slot `s` while loading warp-private A into registers!
        const u64 item = static_cast<u64>(tg_ld) * blocks + b;
        u32 tmpb[2];
        int8_load2(act_digits + item * 256 + lane * 8, tmpb);
        sh_b[s][warp][0][lane] = tmpb[0];
        sh_b[s][warp][1][lane] = tmpb[1];
        if (lane < 8) sh_b_sc[s][warp][lane] = act_scales[item * 8 + lane];

        const u64 tile = static_cast<u64>(rg_ld) * blocks + b;
        u32 a[4];
        int8_load4(weights + tile * 512 + lane * 16, a);
        const float as0 = half_value(w_scales[tile * 16 + group * 2]);
        const float as1 = half_value(w_scales[tile * 16 + group * 2 + 1]);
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
        const u32 t0 = (tg_cta + ni) * 8 + part * 2;
        const u32 t1 = t0 + 1;
        if (r0 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r0] = acc[ni][0];
        if (r0 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r0] = acc[ni][1];
        if (r1 < rows && t0 < count) out[static_cast<u64>(t0) * rows + r1] = acc[ni][2];
        if (r1 < rows && t1 < count) out[static_cast<u64>(t1) * rows + r1] = acc[ni][3];
    }
}

// 128x64 (8x1 warp layout) INT8 Tensor-Core GEMM for packed Q4_K panels x Q8_1.
// Zero A shared memory; each warp unpacks 1 A row-group (16 rows) once and
// reuses it across 8 MMA tiles (64 tokens) with 1 barrier per k-block.
// Per-superblock min terms use one TF32 m16n8k8 MMA pass per 8 k-blocks,
// removing 256 FFMAs/superblock and fitting in <=64 registers (4 CTAs/SM).
// Grid: [ceil(count/64), ceil(rows/128), 1], Block: 256.
KERNEL __attribute__((launch_bounds(256, 3))) void mmq_q4_k(
                     const u8 *q4_tiles, const u8 *act_digits,
                     const float *act_scales, const float *act_sums,
                     float *out, u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_b[2][8][2][32];     // 4096 B, 0 bank conflicts
    SHARED float sh_b_sc[2][8][8];    // 512 B
    SHARED u32 sh_b_sum_lo[8][32];    // 1024 B: [ni][tok*4 + g] (g=0..3)
    SHARED u32 sh_b_sum_hi[8][32];    // 1024 B: [ni][tok*4 + g] (g=4..7)

    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;

    const u32 tg_cta = block_x() * 8;
    const u32 rg_cta = block_y() * 8;
    if (rg_cta * 16 >= rows || tg_cta * 8 >= count) return;

    const u32 total_rg = (rows + 15) / 16;
    const u32 total_tg = (count + 7) / 8;
    const u32 rg_me = rg_cta + warp;
    const u32 rg_ld = rg_me < total_rg ? rg_me : rg_cta;
    const u32 tg_ld = tg_cta + warp < total_tg ? (tg_cta + warp) : tg_cta;

    float acc[8][4] = {};

    for (u32 sb = 0; sb < superblocks; ++sb) {
        const u8 *tile = q4_tiles
            + (static_cast<u64>(rg_ld) * superblocks + sb) * Q4_TILE_BYTES;
        {
            const float *sb_sums = act_sums + (static_cast<u64>(tg_ld) * blocks + sb * 8) * 8;
            const u32 s_g = lane >> 3;
            const u32 s_t = lane & 7;
            sh_b_sum_lo[warp][s_t * 4 + s_g] = cvt_tf32(sb_sums[lane]);
            sh_b_sum_hi[warp][s_t * 4 + s_g] = cvt_tf32(sb_sums[lane + 32]);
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

                const u64 item = static_cast<u64>(tg_ld) * blocks + b;
                u32 tmpb[2];
                int8_load2(act_digits + item * 256 + lane * 8, tmpb);
                sh_b[s][warp][0][lane] = tmpb[0];
                sh_b[s][warp][1][lane] = tmpb[1];
                if (lane < 8) sh_b_sc[s][warp][lane] = act_scales[item * 8 + lane];

                const u32 a[4] = {
                    (raw[0] >> shift) & 0x0f0f0f0fu,
                    (raw[1] >> shift) & 0x0f0f0f0fu,
                    (raw[2] >> shift) & 0x0f0f0f0fu,
                    (raw[3] >> shift) & 0x0f0f0f0fu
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

// 128x64 (8x1 warp layout) INT8 Tensor-Core GEMM for raw GGUF Q5_K (176 B / 256 cols).
// Operates directly on native GGUF Q5_K blocks (zero host repacking, zero extra VRAM)
// while reusing the single-pass Q8_1 activations and TF32 superblock min pass.
// Grid: [ceil(count/64), ceil(rows/128), 1], Block: 256.
KERNEL __attribute__((launch_bounds(256, 3))) void mmq_q5_k_raw(
                     const u8 *weights, const u8 *act_digits,
                     const float *act_scales, const float *act_sums,
                     float *out, u32 columns, u32 rows, u32 count) {
    SHARED u32 sh_b[2][8][2][32];     // 4096 B, 0 bank conflicts
    SHARED float sh_b_sc[2][8][8];    // 512 B
    SHARED u32 sh_b_sum_lo[8][32];    // 1024 B
    SHARED u32 sh_b_sum_hi[8][32];    // 1024 B

    const u32 warp = thread_x() >> 5;
    const u32 lane = thread_x() & 31;
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 superblocks = columns / 256;
    const u32 blocks = columns / 32;

    const u32 tg_cta = block_x() * 8;
    const u32 rg_cta = block_y() * 8;
    if (rg_cta * 16 >= rows || tg_cta * 8 >= count) return;

    const u32 total_tg = (count + 7) / 8;
    const u32 rg_me = rg_cta + warp;
    const u32 r0 = rg_me * 16 + group;
    const u32 r1 = r0 + 8;
    const u32 r0_ld = r0 < rows ? r0 : 0;
    const u32 r1_ld = r1 < rows ? r1 : 0;
    const u32 tg_ld = tg_cta + warp < total_tg ? (tg_cta + warp) : tg_cta;

    const u8 *row0 = weights + static_cast<u64>(r0_ld) * superblocks * 176;
    const u8 *row1 = weights + static_cast<u64>(r1_ld) * superblocks * 176;

    float acc[8][4] = {};

    for (u32 sb = 0; sb < superblocks; ++sb) {
        const u8 *blk0 = row0 + static_cast<u64>(sb) * 176;
        const u8 *blk1 = row1 + static_cast<u64>(sb) * 176;
        {
            const float *sb_sums = act_sums + (static_cast<u64>(tg_ld) * blocks + sb * 8) * 8;
            const u32 s_g = lane >> 3;
            const u32 s_t = lane & 7;
            sh_b_sum_lo[warp][s_t * 4 + s_g] = cvt_tf32(sb_sums[lane]);
            sh_b_sum_hi[warp][s_t * 4 + s_g] = cvt_tf32(sb_sums[lane + 32]);
            const float m0 = half_value(*reinterpret_cast<const u16 *>(blk0 + 2));
            const float m1 = half_value(*reinterpret_cast<const u16 *>(blk1 + 2));
            u32 s0a, o0a, s1a, o1a, s0b, o0b, s1b, o1b;
            q4_group_factors(blk0 + 4, part, s0a, o0a);
            q4_group_factors(blk1 + 4, part, s1a, o1a);
            q4_group_factors(blk0 + 4, part + 4, s0b, o0b);
            q4_group_factors(blk1 + 4, part + 4, s1b, o1b);
            const u32 neg_am[4] = {
                cvt_tf32(-m0 * static_cast<float>(o0a)),
                cvt_tf32(-m1 * static_cast<float>(o1a)),
                cvt_tf32(-m0 * static_cast<float>(o0b)),
                cvt_tf32(-m1 * static_cast<float>(o1b)),
            };
            barrier();
            #pragma unroll
            for (u32 ni = 0; ni < 8; ++ni) {
                const u32 bs_tf[2] = {sh_b_sum_lo[ni][lane], sh_b_sum_hi[ni][lane]};
                mma_tf32_m16n8k8(acc[ni], neg_am, bs_tf);
            }
        }

        const float d0 = half_value(*reinterpret_cast<const u16 *>(blk0));
        const float d1 = half_value(*reinterpret_cast<const u16 *>(blk1));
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

            #pragma unroll 1
            for (u32 half = 0; half < 2; ++half) {
                const u32 g = pair * 2 + half;
                const u32 b = sb * 8 + g;
                const u32 s = b & 1;
                const u32 shift = half * 4;

                const u64 item = static_cast<u64>(tg_ld) * blocks + b;
                u32 tmpb[2];
                int8_load2(act_digits + item * 256 + lane * 8, tmpb);
                sh_b[s][warp][0][lane] = tmpb[0];
                sh_b[s][warp][1][lane] = tmpb[1];
                if (lane < 8) sh_b_sc[s][warp][lane] = act_scales[item * 8 + lane];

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

DEVICE void load_q5_0_pair(const u8 *blk, u32 part, u32 &lo_out, u32 &hi_out) {
    const u32 qh = encoded_u32(blk + 2);
    const u32 qs4 = encoded_u32(blk + 6 + part * 4);
    const u32 base = part * 4;
    const u32 qh_lo = (qh >> base) & 15u;
    const u32 qh_hi = (qh >> (16 + base)) & 15u;
    const u32 b0 = ((qs4 & 15u) | ((qh_lo & 1u) << 4)) - 16u;
    const u32 b1 = (((qs4 >> 8) & 15u) | (((qh_lo >> 1) & 1u) << 4)) - 16u;
    const u32 b2 = (((qs4 >> 16) & 15u) | (((qh_lo >> 2) & 1u) << 4)) - 16u;
    const u32 b3 = (((qs4 >> 24) & 15u) | (((qh_lo >> 3) & 1u) << 4)) - 16u;
    lo_out = (b0 & 0xffu) | ((b1 & 0xffu) << 8) | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
    const u32 h0 = (((qs4 >> 4) & 15u) | ((qh_hi & 1u) << 4)) - 16u;
    const u32 h1 = (((qs4 >> 12) & 15u) | (((qh_hi >> 1) & 1u) << 4)) - 16u;
    const u32 h2 = (((qs4 >> 20) & 15u) | (((qh_hi >> 2) & 1u) << 4)) - 16u;
    const u32 h3 = (((qs4 >> 28) & 15u) | (((qh_hi >> 3) & 1u) << 4)) - 16u;
    hi_out = (h0 & 0xffu) | ((h1 & 0xffu) << 8) | ((h2 & 0xffu) << 16) | ((h3 & 0xffu) << 24);
}

DEVICE u32 load_q5_0_i8x4(const u8 *blk, u32 k_start) {
    const u32 qh = encoded_u32(blk + 2);
    const u32 half_shift = (k_start >= 16) ? 4u : 0u;
    const u32 base = k_start & 15u;
    int q[4];
    #pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 k = k_start + i;
        const u32 lo = (blk[6 + base + i] >> half_shift) & 15u;
        const u32 hi = (qh >> k) & 1u;
        q[i] = static_cast<int>(lo | (hi << 4)) - 16;
    }
    return pack_i8x4(q[0], q[1], q[2], q[3]);
}
