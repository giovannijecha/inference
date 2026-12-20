// Blackwell sm_120a hardware FP4 E2M1 and UE4M3 primitives for GGML_TYPE_NVFP4
// (type 40: 64 elements / 36 bytes = 4 x UE4M3 scales + 32 x packed E2M1 bytes).
#pragma once
#include "common/common.cuh"

// Exact UE4M3 scale byte -> F32 conversion matching GGML block_nvfp4 across all 256 values.
DEVICE __attribute__((always_inline)) float nvfp4_ue4m3_to_f32(u8 x) {
    if (x == 0u || x == 0x7fu) return 0.0f;
    const u32 e = (static_cast<u32>(x) >> 3) & 0x0fu;
    const u32 m = static_cast<u32>(x) & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    const u32 bits = ((e + 120u) << 23) | (m << 20);
    float out;
    asm("mov.b32 %0, %1;" : "=f"(out) : "r"(bits));
    return out;
}

// Blackwell sm_120a hardware E2M1x2 -> F16x2 conversion (low nibble -> low F16, high nibble -> high F16).
DEVICE __attribute__((always_inline)) u32 cvt_e2m1x2_to_f16x2(u32 pair_u8) {
    u32 out;
    asm("{\n\t"
        ".reg .b8 p;\n\t"
        "cvt.u8.u32 p, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, p;\n\t"
        "}"
        : "=r"(out)
        : "r"(pair_u8));
    return out;
}

// Exact F32 decode of one 4-bit FP4 E2M1 nibble via Blackwell hardware conversion.
DEVICE __attribute__((always_inline)) float nvfp4_e2m1_to_f32(u32 nib) {
    const u32 h2 = cvt_e2m1x2_to_f16x2(nib & 0x0fu);
    return half_value(static_cast<u16>(h2 & 0xffffu));
}
