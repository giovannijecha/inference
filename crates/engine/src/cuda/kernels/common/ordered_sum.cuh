// Parallelize additions of nonnegative F32 terms only when their original
// round-to-nearest results are independent of the current significand parity.
#pragma once

DEVICE u32 sum_bits(float x) {
    u32 out;
    asm("mov.b32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
}

DEVICE float sum_float(u32 bits) {
    float out;
    asm("mov.b32 %0, %1;" : "=f"(out) : "r"(bits));
    return out;
}

// All 32 lanes participate. Inputs are RMS squares in their original order.
DEVICE float ordered_positive_sum(const float *values, u32 width) {
    const u32 lane = thread_x() & 31;
    float sum = 0.0f;
    for (u32 first = 0; first < width; first += 32) {
        const u32 prior = sum_bits(sum);
        const u32 exponent = prior & 0x7f800000u;
        const float x = first + lane < width ? values[first + lane] : 0.0f;
        // Within one normal exponent bin, F32 numbers are equally spaced.
        // Probe both parities to detect any tie whose direction depends on
        // the earlier additions. Subtract the base in significand units.
        const u32 even = sum_bits(sum_float(exponent) + x);
        const u32 odd = sum_bits(sum_float(exponent + 1) + x);
        const u32 increment = even - exponent;
        const u32 bad = exponent == 0 || exponent == 0x7f800000u ||
            (even & 0xff800000u) != exponent || (odd & 0xff800000u) != exponent ||
            odd - (exponent + 1) != increment;
        u32 any, total;
        asm("redux.sync.or.b32 %0, %1, -1;" : "=r"(any) : "r"(bad));
        asm("redux.sync.add.u32 %0, %1, -1;" : "=r"(total) : "r"(increment));
        // Monotonicity ensures all intermediate sums stay in the bin when
        // the last one does. Valid increments sum to less than 2^28.
        if (!any && total <= 0x007fffffu - (prior & 0x007fffffu)) {
            sum = sum_float(prior + total);
        } else {
            if (lane == 0) {
                const u32 end = first + 32 < width ? first + 32 : width;
                for (u32 i = first; i < end; ++i) sum += values[i];
            }
            asm("shfl.sync.idx.b32 %0, %1, 0, 31, -1;" : "=f"(sum) : "f"(sum));
        }
    }
    return sum;
}

KERNEL void positive_sum_probe(const float *terms, float *out, u32 width) {
    const u32 row = block_x();
    const float *values = terms + row * width;
    const float fast = ordered_positive_sum(values, width);
    if (thread_x() == 0) {
        float serial = 0.0f;
        for (u32 i = 0; i < width; ++i) serial += values[i];
        out[2 * row] = fast;
        out[2 * row + 1] = serial;
    }
}
