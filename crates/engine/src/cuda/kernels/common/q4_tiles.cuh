// Lossless 16-row by 256-column Q4_K panels. Each is 2,368 bytes
// versus 2,304 GGUF bytes. Original scale units and all nibbles are kept.
#pragma once
#include "common/gguf_bits.cuh"

struct Q4Affine {
    float scale;
    float minimum;
    bool exact;
};

// Each binary16 unit is an integer significand times a power of two.
// Certify that all sixteen affine coefficients are exactly representable
// as F32 before moving the scale and minimum outside the inner product.
DEVICE Q4Affine q4_affine(const u8 *block, u32 group) {
    const u16 d = encoded_u16(block), m = encoded_u16(block + 2);
    u32 slope, offset;
    q4_group_factors(block + 4, group, slope, offset);
    const u32 de = (d >> 10) & 31, me = (m >> 10) & 31;
    const u32 a = ((d & 1023) + (de ? 1024 : 0)) * slope * 15;
    const u32 b = ((m & 1023) + (me ? 1024 : 0)) * offset;
    const int shift = static_cast<int>(de ? de : 1) - static_cast<int>(me ? me : 1);
    bool exact = !a || !b;
    if (!exact && shift >= -7 && shift <= 7) {
        const u32 bound = shift >= 0 ? (a << shift) + b : a + (b << (-shift));
        exact = bound <= (1u << 24);
    }
    return {half_value(d) * static_cast<float>(slope),
            half_value(m) * static_cast<float>(offset), exact};
}

constexpr u32 Q4_TILE_BYTES = 2368;
constexpr u32 Q4_PANEL_ENCODING = 0x104; // Q4_K with the device panel-layout bit.

DEVICE const u8 *q4_panel(const u8 *weights, u32 columns, u32 row, u32 block) {
    return weights + (static_cast<unsigned long long>(row / 16) * (columns / 256) + block) * Q4_TILE_BYTES;
}

DEVICE Q4Affine q4_tile_affine(const u8 *tile, u32 row, u32 group) {
    const u16 *units = reinterpret_cast<const u16 *>(tile + 2048) + row * 2;
    const u16 params = reinterpret_cast<const u16 *>(tile + 2112)[group * 16 + row];
    return {half_value(units[0]) * static_cast<float>(params & 63),
            half_value(units[1]) * static_cast<float>((params >> 6) & 63),
            (params & 4096) != 0};
}

DEVICE u32 q4_tile_code(const u8 *tile, u32 row, u32 group, u32 k) {
    const u32 lane = (row % 8) * 4 + (k % 16) / 4;
    const u32 word = row / 8 + (k / 16) * 2;
    const u8 code = tile[(group / 2) * 512 + lane * 16 + word * 4 + k % 4];
    return (code >> (4 * (group % 2))) & 15;
}

DEVICE float q4_panel_weight(const u8 *tile, u32 row, u32 group, u32 k) {
    const Q4Affine f = q4_tile_affine(tile, row, group);
    return f.scale * static_cast<float>(q4_tile_code(tile, row, group, k)) - f.minimum;
}

KERNEL void pack_q4_tiles(const u8 *source, u8 *packed, u32 columns) {
    const u32 tid = thread_x();
    const u32 groups = columns / 256, stride = groups * 144;
    const u32 index = block_x(), superblock = index % groups;
    const u32 row_base = (index / groups) * 16;
    u8 *tile = packed + static_cast<unsigned long long>(index) * Q4_TILE_BYTES;
    if (tid < 128) {
        // Keep paired nibbles together as in GGUF, in MMA fragment order.
        // Both K groups can reuse one coalesced 512-byte weight panel.
        const u32 pair = tid / 32, lane = tid % 32;
        u32 *dest = reinterpret_cast<u32 *>(tile + pair * 512 + lane * 16);
        #pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            const u32 row = row_base + lane / 4 + 8 * (j & 1);
            const u8 *block = source + static_cast<unsigned long long>(row) * stride + superblock * 144;
            const u32 k = (lane % 4) * 4 + (j / 2) * 16;
            dest[j] = encoded_u32(block + 16 + pair * 32 + k);
        }
    }
    const u32 row = tid % 16;
    const u8 *block = source + static_cast<unsigned long long>(row_base + row) * stride + superblock * 144;
    if (tid < 16) {
        reinterpret_cast<u32 *>(tile + 2048)[row] = encoded_u32(block);
    }
    if (tid < 128) {
        const u32 group = tid / 16;
        u32 slope, offset;
        q4_group_factors(block + 4, group, slope, offset);
        reinterpret_cast<u16 *>(tile + 2112)[tid] = static_cast<u16>(
            slope | (offset << 6) | (q4_affine(block,group).exact ? 4096u : 0u));
    }
}
