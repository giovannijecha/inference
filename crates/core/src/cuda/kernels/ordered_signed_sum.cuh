// Certify a serial F32 addition segment by its integer ULP increments.
#pragma once
#include "common.cuh"

DEVICE int signed_prefix_up(int value, u32 offset) {
    int out;
    asm("shfl.sync.up.b32 %0, %1, %2, 0, -1;" : "=r"(out) : "r"(value), "r"(offset));
    return out;
}

DEVICE int signed_prefix_at(int value, u32 lane) {
    int out;
    asm("shfl.sync.idx.b32 %0, %1, %2, 31, -1;" : "=r"(out) : "r"(value), "r"(lane));
    return out;
}

DEVICE u32 signed_ballot(bool predicate) {
    u32 out;
    asm("{ .reg .pred p; setp.ne.u32 p, %1, 0; vote.ballot.sync.b32 %0, p, -1; }"
        : "=r"(out) : "r"(static_cast<u32>(predicate)));
    return out;
}

DEVICE int signed_prefix(int term, u32 lane) {
    #pragma unroll
    for (u32 offset = 1; offset < 32; offset <<= 1) {
        const int other = signed_prefix_up(term,offset);
        if (lane >= offset) term += other;
    }
    return term;
}

// Every lane owns one already rounded product. The starting F32 value is
// identical across the warp. In one sign/exponent bin the representable
// numbers lie on an integer grid. Round-to-even half-ULP ties reset parity
// to even; a scan of the non-tie increments since the preceding tie gives
// the exact tie correction. Certify *every* prefix, not just the final sum.
// Reject the lower boundary because the preceding bin has a different ULP.
DEVICE float ordered_signed32(float sum, float value, float *scratch, u32 &hits) {
    const u32 lane = thread_x() & 31;
    const u32 prior = sum_bits(sum), sign = prior & 0x80000000u;
    const u32 exponent = (prior >> 23) & 255;
    const int mantissa = static_cast<int>(prior & 0x007fffffu);
    const bool normal = exponent >= 24 && exponent < 255;
    const float inverse = normal ? sum_float((277 - exponent) << 23) : 1.0f;
    const float scaled = (sign ? -value : value) * inverse;
    const bool bounded = normal && scaled >= -8388608.0f && scaled <= 8388607.0f;
    int rounded = 0;
    if (bounded) asm("cvt.rni.s32.f32 %0, %1;" : "=r"(rounded) : "f"(scaled));
    const float distance = bounded ? scaled - static_cast<float>(rounded) : 0.0f;
    const bool tie = (sum_bits(distance) & 0x7fffffffu) == 0x3f000000u;
    const int base = rounded - static_cast<int>(tie && distance < 0.0f);
    int prefix = signed_prefix(base,lane);

    const u32 ties = signed_ballot(tie);
    if (ties) {
        const u32 below = (1u << lane) - 1;
        const u32 preceding = ties & below;
        const u32 previous_lane = preceding ? 31 - __builtin_clz(preceding) : 0;
        const int previous_prefix = signed_prefix_at(prefix,previous_lane);
        const int before = prefix - base;
        const int parity = preceding ? before - previous_prefix : before + mantissa;
        const u32 corrections = signed_ballot(tie && ((parity + base) & 1));
        prefix += __builtin_popcount(corrections & (below | (1u << lane)));
    }
    const int result = mantissa + prefix;
    const u32 unsafe = signed_ballot(!bounded || result <= 0 || result > 0x007fffff);
    if (!unsafe) {
        ++hits;
        const int final_mantissa = signed_prefix_at(result,31);
        return sum_float(sign | (exponent << 23) | static_cast<u32>(final_mantissa));
    }

    // Boundary crossings and extreme values use the original addition order.
    scratch[lane] = value;
    asm volatile("bar.warp.sync -1;" ::: "memory");
    if (lane == 0) {
        #pragma unroll
        for (u32 i = 0; i < 32; ++i) sum += scratch[i];
    }
    asm volatile("bar.warp.sync -1;" ::: "memory");
    return sum_float(static_cast<u32>(signed_prefix_at(static_cast<int>(sum_bits(sum)),0)));
}

KERNEL void ordered_signed_probe(const float *values, float *out, float *certified,
                                  u32 columns, u32 rows, u32 use_certificate) {
    SHARED float terms[128];
    const u32 warp = thread_x() / 32, lane = thread_x() & 31;
    const u32 row = block_x() * (block_size() / 32) + warp;
    if (row >= rows) return;
    const float *x = values + static_cast<unsigned long long>(row) * columns;
    float sum = 0.0f;
    u32 hits = 0;
    if (use_certificate) {
        for (u32 k = 0; k < columns; k += 32)
            sum = ordered_signed32(sum,x[k+lane],terms + warp * 32,hits);
    } else if (lane == 0) {
        for (u32 k = 0; k < columns; ++k) sum += x[k];
    }
    if (lane == 0) {
        out[row] = sum;
        certified[row] = static_cast<float>(hits);
    }
}
