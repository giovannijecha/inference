// Deterministic F32 greedy selection, including non-finite validation.
#pragma once
#include "common/common.cuh"

struct Candidate {
    float value;
    u32 id;
    u32 invalid;
};

DEVICE u32 greedy_bits(float value) {
    u32 bits;
    asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
}

DEVICE float greedy_float(u32 bits) {
    float value;
    asm("mov.b32 %0, %1;" : "=f"(value) : "r"(bits));
    return value;
}

DEVICE u32 greedy_shuffle(u32 value, u32 bit) {
    u32 other;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
        : "=r"(other) : "r"(value), "r"(bit));
    return other;
}

DEVICE Candidate neutral() {
    return Candidate{negative_infinity(), 0xffffffffu, 0};
}

DEVICE Candidate choose(Candidate a, Candidate b) {
    const u32 invalid = a.invalid | b.invalid;
    if (b.value > a.value || (b.value == a.value && b.id < a.id))
        a = b;
    a.invalid = invalid;
    return a;
}

DEVICE Candidate warp_best(Candidate best) {
    #pragma unroll
    for (u32 bit = 16; bit != 0; bit >>= 1) {
        Candidate other{
            shuffle_xor(best.value, bit),
            greedy_shuffle(best.id, bit),
            greedy_shuffle(best.invalid, bit)
        };
        best = choose(best, other);
    }
    return best;
}

DEVICE Candidate block_best(Candidate value, Candidate *scratch) {
    const u32 tid = thread_x();
    value = warp_best(value);
    if (tid % 32 == 0) scratch[tid / 32] = value;
    barrier();
    if (tid < 32) {
        value = tid < block_size() / 32 ? scratch[tid] : neutral();
        value = warp_best(value);
    }
    return value;
}

KERNEL void select_partial(const float *logits, u32 vocab, u32 *partials) {
    SHARED Candidate scratch[32];
    Candidate best = neutral();
    for (u32 i = block_x() * block_size() + thread_x(); i < vocab;
         i += grid_size() * block_size()) {
        const float score = logits[i];
        if ((greedy_bits(score) & 0x7f800000u) == 0x7f800000u)
            best.invalid = 1;
        else
            best = choose(best, Candidate{score, i, 0});
    }
    best = block_best(best, scratch);
    if (thread_x() == 0) {
        partials[block_x() * 3] = greedy_bits(best.value);
        partials[block_x() * 3 + 1] = best.id;
        partials[block_x() * 3 + 2] = best.invalid;
    }
}

KERNEL void select_final(const u32 *partials, u32 count, u32 *output) {
    SHARED Candidate scratch[32];
    Candidate best = neutral();
    for (u32 i = thread_x(); i < count; i += block_size()) {
        best = choose(best, Candidate{
            greedy_float(partials[i * 3]), partials[i * 3 + 1], partials[i * 3 + 2]
        });
    }
    best = block_best(best, scratch);
    if (thread_x() == 0) {
        output[0] = best.id;
        output[1] = best.invalid;
        output[2] = greedy_bits(best.value);
    }
}
