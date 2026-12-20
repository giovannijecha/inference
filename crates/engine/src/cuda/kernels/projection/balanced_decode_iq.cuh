// Direct raw-GGUF dp4a GEMV kernels for IQ4_NL, IQ4_XS, IQ3_XXS, and IQ3_S.
// Supports both single-token decode (grid.y = 1) and small-batch token sets
// (grid.y = count) with zero weight panel inflation.
#pragma once
#include "projection/balanced_decode.cuh"
#include "projection/iq_tables.cuh"
#include "projection/nvfp4_hw.cuh"

DEVICE u32 prmt_b32(u32 a, u32 b, u32 sel) {
    u32 out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

// Register-only 4x IQ4_NL codebook lookup (zero .const / shared traffic).
// KVALUES_IQ4NL two's-complement bytes:
//   0..3:  0x81, 0x98, 0xad, 0xbf   4..7:  0xcf, 0xdd, 0xea, 0xf6
//   8..11: 0x01, 0x0d, 0x19, 0x26  12..15: 0x35, 0x45, 0x59, 0x71
DEVICE u32 pack_4xi8_from_lut(u32 nibbles4) {
    const u32 sel = (nibbles4 & 0x00000007u)
                  | ((nibbles4 >> 4) & 0x00000070u)
                  | ((nibbles4 >> 8) & 0x00000700u)
                  | ((nibbles4 >> 12) & 0x00007000u);
    const u32 lo = prmt_b32(0xbfad9881u, 0xf6eaddcfu, sel);
    const u32 hi = prmt_b32(0x26190d01u, 0x71594535u, sel);
    const u32 hi_mask = ((nibbles4 & 0x08080808u) >> 3) * 0xffu;
    return (lo & ~hi_mask) | (hi & hi_mask);
}

// Register-only 4x FP4 E2M1 (2x exact signed integer) lookup for dp4a.
//   0..7:   0,  1,  2,  3,  4,  6,  8,  12  -> 0x03020100u, 0x0c080604u
//   8..15:  0, -1, -2, -3, -4, -6, -8, -12  -> 0xfdfeff00u, 0xf4f8fafcu
DEVICE u32 pack_4xi8_fp4_2x(u32 nibbles4) {
    const u32 sel = (nibbles4 & 0x00000007u)
                  | ((nibbles4 >> 4) & 0x00000070u)
                  | ((nibbles4 >> 8) & 0x00000700u)
                  | ((nibbles4 >> 12) & 0x00007000u);
    const u32 lo = prmt_b32(0x03020100u, 0x0c080604u, sel);
    const u32 hi = prmt_b32(0xfdfeff00u, 0xf4f8fafcu, sel);
    const u32 hi_mask = ((nibbles4 & 0x08080808u) >> 3) * 0xffu;
    return (lo & ~hi_mask) | (hi & hi_mask);
}

// Branchless 4-lane two's-complement sign application for non-zero magnitudes in 1..62
// (`IQ3XXS_GRID` bytes are in 4..62, `IQ3S_GRID` bytes are in 1..15, so `(b ^ 0xff) + 1`
// never overflows into the next byte).
DEVICE u32 apply_4_signs_u8_to_s8(u32 grid4, u32 sign4) {
    const u32 ones = (sign4 * 0x00204081u) & 0x01010101u;
    const u32 mask = ones * 0xffu;
    return (grid4 ^ mask) + ones;
}

DEVICE __attribute__((always_inline)) void load_iq_grid_shared(
    u32 *s_grid, u32 kind, u32 tid, u32 nthreads) {
    if (kind == 18u) {
        for (u32 i = tid; i < 256u; i += nthreads) s_grid[i] = IQ3XXS_GRID[i];
        barrier();
    } else if (kind == 21u) {
        for (u32 i = tid; i < 512u; i += nthreads) s_grid[i] = IQ3S_GRID[i];
        barrier();
    }
}

// 1 warp per output row, 4 rows/CTA. 4 lanes per 32-element IQ4_NL block -> 8 blocks in parallel.
DEVICE float iq4_nl_row_dot_dp4a(const u8 *row_ptr, const u8 *act_digits,
                                 const float *act_scales, u32 columns, u32 lane) {
    const u32 blocks = columns / 32;
    const u32 blk_lane = lane >> 2; // 0..7
    const u32 part = lane & 3u;     // 0..3 -> 4 bytes of qs = 4 low + 4 high weights
    float acc = 0.0f;
    for (u32 b = blk_lane; b < blocks; b += 8) {
        const u8 *blk = row_ptr + static_cast<u64>(b) * 18;
        const u32 q4 = encoded_u32(blk + 2 + part * 4);
        const u32 w_lo = pack_4xi8_from_lut(q4 & 0x0f0f0f0fu);
        const u32 w_hi = pack_4xi8_from_lut((q4 >> 4) & 0x0f0f0f0fu);
        const u32 x_lo = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
        const u32 x_hi = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
        const int dot = dp4a_s8(w_lo, x_lo, dp4a_s8(w_hi, x_hi, 0));
        const float d = half_value(encoded_u16(blk));
        acc += static_cast<float>(dot) * (d * act_scales[b]);
    }
    return warp_sum(acc);
}

// 1 warp per output row, 4 rows/CTA. 8 subblocks x 4 lanes = 32 lanes per 256-col IQ4_XS superblock.
DEVICE float iq4_xs_row_dot_dp4a(const u8 *row_ptr, const u8 *act_digits,
                                 const float *act_scales, u32 columns, u32 lane) {
    const u32 sbs = columns / 256;
    const u32 sub = lane >> 2; // 0..7
    const u32 part = lane & 3u; // 0..3
    float acc = 0.0f;
    for (u32 sb = 0; sb < sbs; ++sb) {
        const u8 *blk = row_ptr + static_cast<u64>(sb) * 136;
        const u32 q4 = *reinterpret_cast<const u32 *>(blk + 8 + sub * 16 + part * 4);
        const u32 w_lo = pack_4xi8_from_lut(q4 & 0x0f0f0f0fu);
        const u32 w_hi = pack_4xi8_from_lut((q4 >> 4) & 0x0f0f0f0fu);
        const u32 b = sb * 8 + sub;
        const u32 x_lo = *reinterpret_cast<const u32 *>(act_digits + b * 32 + part * 4);
        const u32 x_hi = *reinterpret_cast<const u32 *>(act_digits + b * 32 + 16 + part * 4);
        const int dot = dp4a_s8(w_lo, x_lo, dp4a_s8(w_hi, x_hi, 0));
        const u32 low = (blk[4 + (sub >> 1)] >> (4 * (sub & 1u))) & 15u;
        const u32 high = (encoded_u16(blk + 2) >> (2 * sub)) & 3u;
        const float scale = half_value(encoded_u16(blk))
            * static_cast<float>(static_cast<int>(low | (high << 4)) - 32);
        acc += static_cast<float>(dot) * (scale * act_scales[b]);
    }
    return warp_sum(acc);
}

// 1 warp per output row, 4 rows/CTA. 8 groups x 4 lanes (l=0..3) = 32 lanes per IQ3_XXS superblock.
DEVICE __attribute__((always_inline)) float iq3_xxs_row_dot_dp4a(
    const u8 *row_ptr, const u8 *act_digits, const float *act_scales,
    const u32 *grid, u32 columns, u32 lane) {
    const u32 sbs = columns / 256;
    const u32 group = lane >> 2; // 0..7
    const u32 l = lane & 3u;     // 0..3 -> 8 elements (two 4-element grids)
    float acc = 0.0f;
    for (u32 sb = 0; sb < sbs; ++sb) {
        const u8 *blk = row_ptr + static_cast<u64>(sb) * 98;
        const u32 aux = encoded_u32(blk + 66 + group * 4);
        const u8 signs = iq3xxs_sign_mask_dev(static_cast<u8>((aux >> (7 * l)) & 0x7fu));
        const u32 g0 = grid[blk[2 + group * 8 + 2 * l]];
        const u32 g1 = grid[blk[2 + group * 8 + 2 * l + 1]];
        const u32 w0 = apply_4_signs_u8_to_s8(g0, signs & 0xfu);
        const u32 w1 = apply_4_signs_u8_to_s8(g1, signs >> 4);
        const u32 b = sb * 8 + group;
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + l * 8);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + l * 8 + 4);
        const int dot = dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0));
        const float scale = half_value(encoded_u16(blk))
            * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        acc += static_cast<float>(dot) * (scale * act_scales[b]);
    }
    return warp_sum(acc);
}

// 1 warp per output row, 4 rows/CTA. 8 groups x 4 lanes (l=0..3) = 32 lanes per IQ3_S superblock.
DEVICE __attribute__((always_inline)) float iq3_s_row_dot_dp4a(
    const u8 *row_ptr, const u8 *act_digits, const float *act_scales,
    const u32 *grid, u32 columns, u32 lane) {
    const u32 sbs = columns / 256;
    const u32 group = lane >> 2; // 0..7
    const u32 l = lane & 3u;     // 0..3 -> 8 elements
    float acc = 0.0f;
    for (u32 sb = 0; sb < sbs; ++sb) {
        const u8 *blk = row_ptr + static_cast<u64>(sb) * 110;
        const u8 qh = blk[66 + group];
        const u32 i0 = static_cast<u32>(blk[2 + group * 8 + 2 * l])
            | ((static_cast<u32>((qh >> (2 * l)) & 1u)) << 8);
        const u32 i1 = static_cast<u32>(blk[2 + group * 8 + 2 * l + 1])
            | ((static_cast<u32>((qh >> (2 * l + 1)) & 1u)) << 8);
        const u8 signs = blk[74 + group * 4 + l];
        const u32 w0 = apply_4_signs_u8_to_s8(grid[i0], signs & 0xfu);
        const u32 w1 = apply_4_signs_u8_to_s8(grid[i1], signs >> 4);
        const u32 b = sb * 8 + group;
        const u32 x0 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + l * 8);
        const u32 x1 = *reinterpret_cast<const u32 *>(act_digits + b * 32 + l * 8 + 4);
        const int dot = dp4a_s8(w0, x0, dp4a_s8(w1, x1, 0));
        const u32 nibble = (blk[106 + (group >> 1)] >> (4 * (group & 1u))) & 15u;
        const float scale = half_value(encoded_u16(blk)) * static_cast<float>(1 + 2 * nibble);
        acc += static_cast<float>(dot) * (scale * act_scales[b]);
    }
    return warp_sum(acc);
}

KERNEL void decode_iq4_nl_dp4a(const u8 *weights, const u8 *act_digits,
                               const float *act_scales, float *out,
                               u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 row = block_x() * 4 + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= rows) return;
    const u32 tok = block_y();
    const u32 blocks = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * blocks * 18;
    const float sum = iq4_nl_row_dot_dp4a(
        row_ptr, act_digits + static_cast<u64>(tok) * columns,
        act_scales + static_cast<u64>(tok) * blocks, columns, lane);
    if (lane == 0) out[static_cast<u64>(tok) * rows + row] = sum;
}

KERNEL void decode_iq4_xs_dp4a(const u8 *weights, const u8 *act_digits,
                               const float *act_scales, float *out,
                               u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 row = block_x() * 4 + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= rows) return;
    const u32 tok = block_y();
    const u32 blocks = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * (columns / 256) * 136;
    const float sum = iq4_xs_row_dot_dp4a(
        row_ptr, act_digits + static_cast<u64>(tok) * columns,
        act_scales + static_cast<u64>(tok) * blocks, columns, lane);
    if (lane == 0) out[static_cast<u64>(tok) * rows + row] = sum;
}

KERNEL void decode_iq3_xxs_dp4a(const u8 *weights, const u8 *act_digits,
                                const float *act_scales, float *out,
                                u32 columns, u32 rows) {
    SHARED u32 s_grid[256];
    const u32 tid = thread_x();
    s_grid[tid] = IQ3XXS_GRID[tid];
    s_grid[tid + 128u] = IQ3XXS_GRID[tid + 128u];
    barrier();
    const u32 row = block_x() * 4 + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= rows) return;
    const u32 tok = block_y();
    const u32 blocks = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * (columns / 256) * 98;
    const float sum = iq3_xxs_row_dot_dp4a(
        row_ptr, act_digits + static_cast<u64>(tok) * columns,
        act_scales + static_cast<u64>(tok) * blocks, s_grid, columns, lane);
    if (lane == 0) out[static_cast<u64>(tok) * rows + row] = sum;
}

KERNEL void decode_iq3_s_dp4a(const u8 *weights, const u8 *act_digits,
                              const float *act_scales, float *out,
                              u32 columns, u32 rows) {
    SHARED u32 s_grid[512];
    const u32 tid = thread_x();
    for (u32 i = tid; i < 512u; i += 128u) s_grid[i] = IQ3S_GRID[i];
    barrier();
    const u32 row = block_x() * 4 + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= rows) return;
    const u32 tok = block_y();
    const u32 blocks = columns / 32;
    const u8 *row_ptr = weights + static_cast<u64>(row) * (columns / 256) * 110;
    const float sum = iq3_s_row_dot_dp4a(
        row_ptr, act_digits + static_cast<u64>(tok) * columns,
        act_scales + static_cast<u64>(tok) * blocks, s_grid, columns, lane);
    if (lane == 0) out[static_cast<u64>(tok) * rows + row] = sum;
}

// 1 warp per output row, 4 rows/CTA.
// 4 blocks in parallel (blk_lane=0..3) x 4 sub-blocks of 16 (sub=0..3) x 2 parts (4 bytes = 8 elems).
DEVICE float nvfp4_row_dot_dp4a(const u8 *row_ptr, const u8 *act_digits,
                                const float *act_scales, u32 columns, u32 lane) {
    const u32 blocks64 = columns / 64u;
    const u32 blk_lane = lane >> 3;        // 0..3
    const u32 sub = (lane >> 1) & 3u;      // 0..3 (16-elem sub-block)
    const u32 part = lane & 1u;            // 0..1 (4 bytes = 4 lo + 4 hi elems)
    float acc = 0.0f;
    for (u32 b = blk_lane; b < blocks64; b += 4u) {
        const u8 *blk = row_ptr + static_cast<u64>(b) * 36u;
        const u32 q4 = encoded_u32(blk + 4u + sub * 8u + part * 4u);
        const u32 w_lo = pack_4xi8_fp4_2x(q4 & 0x0f0f0f0fu);
        const u32 w_hi = pack_4xi8_fp4_2x((q4 >> 4) & 0x0f0f0f0fu);
        const u32 x_off = b * 64u + sub * 16u + part * 4u;
        const u32 x_lo = *reinterpret_cast<const u32 *>(act_digits + x_off);
        const u32 x_hi = *reinterpret_cast<const u32 *>(act_digits + x_off + 8u);
        const int dot = dp4a_s8(w_lo, x_lo, dp4a_s8(w_hi, x_hi, 0));
        const float d = 0.5f * nvfp4_ue4m3_to_f32(blk[sub]);
        acc += static_cast<float>(dot) * (d * act_scales[b * 2u + (sub >> 1)]);
    }
    return warp_sum(acc);
}

KERNEL void decode_nvfp4_dp4a(const u8 *weights, const u8 *act_digits,
                              const float *act_scales, float *out,
                              u32 columns, u32 rows) {
    const u32 tid = thread_x();
    const u32 row = block_x() * 4u + (tid >> 5);
    const u32 lane = tid & 31u;
    if (row >= rows) return;
    const u32 tok = block_y();
    const u32 blocks32 = columns / 32u;
    const u8 *row_ptr = weights + static_cast<u64>(row) * (columns / 64u) * 36u;
    const float sum = nvfp4_row_dot_dp4a(
        row_ptr, act_digits + static_cast<u64>(tok) * columns,
        act_scales + static_cast<u64>(tok) * blocks32, columns, lane);
    if (lane == 0u) out[static_cast<u64>(tok) * rows + row] = sum;
}
