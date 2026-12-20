// Byte-aligned metadata shared by the GGUF coefficient readers and panel packer.
#pragma once
#include "common/common.cuh"

DEVICE u16 encoded_u16(const u8 *bytes) {
    return static_cast<u16>(bytes[0]) | (static_cast<u16>(bytes[1]) << 8);
}

DEVICE u32 encoded_u32(const u8 *bytes) {
    return static_cast<u32>(bytes[0]) | (static_cast<u32>(bytes[1]) << 8)
        | (static_cast<u32>(bytes[2]) << 16) | (static_cast<u32>(bytes[3]) << 24);
}

DEVICE void q4_group_factors(const u8 *factors, u32 group, u32 &slope, u32 &offset) {
    const u32 lane = group % 4;
    if (group < 4) {
        slope = factors[lane] & 63;
        offset = factors[4 + lane] & 63;
    } else {
        const u8 extra = factors[8 + lane];
        slope = ((factors[lane] >> 6) << 4) | (extra & 15);
        offset = ((factors[4 + lane] >> 6) << 4) | (extra >> 4);
    }
}
