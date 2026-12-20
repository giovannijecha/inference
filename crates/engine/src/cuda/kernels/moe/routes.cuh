// Deterministic top-8 MoE router softmax and expert selection (serial + warp).
#pragma once
#include "common/common.cuh"

// The public route contract returns eight host-visible pairs. Keep all
// selection and normalized mass arithmetic on-device; download only 16 F32s.
KERNEL void moe_routes(float *scores) {
    if (thread_x() != 0) return;
    scores += 64 * block_x();
    float probability[64];
    float maximum = negative_infinity();
    for (u32 i = 0; i < 64; ++i) {
        const float value = scores[i];
        u32 bits;
        asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(value));
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            for (u32 slot = 0; slot < 8; ++slot) scores[slot] = -1.0f;
            return;
        }
        maximum = maximum > value ? maximum : value;
    }
    float total = 0.0f;
    for (u32 i = 0; i < 64; ++i) {
        probability[i] = exponential(scores[i] - maximum);
        total += probability[i];
    }
    u32 ranked_id[8];
    float ranked_probability[8];
    for (u32 i = 0; i < 8; ++i) {
        ranked_id[i] = 0xffffffffu;
        ranked_probability[i] = negative_infinity();
    }
    for (u32 id = 0; id < 64; ++id) {
        const float value = probability[id] / total;
        for (u32 slot = 0; slot < 8; ++slot) {
            if (value > ranked_probability[slot]) {
                for (u32 tail = 7; tail > slot; --tail) {
                    ranked_id[tail] = ranked_id[tail - 1];
                    ranked_probability[tail] = ranked_probability[tail - 1];
                }
                ranked_id[slot] = id;
                ranked_probability[slot] = value;
                break;
            }
        }
    }
    float mass = 0.0f;
    for (u32 i = 0; i < 8; ++i) mass += ranked_probability[i];
    for (u32 i = 0; i < 8; ++i) {
        scores[i] = static_cast<float>(ranked_id[i]);
        scores[i + 8] = ranked_probability[i] / mass;
    }
}

// One warp per token. Both probability sums retain their serial F32 order.
KERNEL void moe_routes_warp(float *scores) {
    const u32 lane = thread_x();
    scores += 64 * block_x();
    float data[2] = {scores[lane], scores[lane + 32]};
    const u32 invalid = ((sum_bits(data[0]) & 0x7f800000u) == 0x7f800000u) ||
                        ((sum_bits(data[1]) & 0x7f800000u) == 0x7f800000u);
    u32 any;
    asm("redux.sync.or.b32 %0, %1, -1;" : "=r"(any) : "r"(invalid));
    if (any) {
        if (lane < 8) scores[lane] = -1.0f;
        return;
    }
    const float maximum = warp_max(data[0] > data[1] ? data[0] : data[1]);
    SHARED float exponents[64];
    for (u32 j = 0; j < 2; ++j) {
        data[j] = exponential(data[j] - maximum);
        exponents[lane + j * 32] = data[j];
    }
    barrier();
    float total = 0.0f;
    if (lane == 0) {
        for (u32 i = 0; i < 64; ++i) total += exponents[i];
    }
    asm("shfl.sync.idx.b32 %0, %1, 0, 31, -1;" : "=f"(total) : "f"(total));
    u32 rank[2] = {sum_bits(data[0] / total) + 1, sum_bits(data[1] / total) + 1};
    u32 selected = 0;
    float probability = 0.0f, mass = 0.0f;
    for (u32 slot = 0; slot < 8; ++slot) {
        const u32 best = rank[0] >= rank[1] ? rank[0] : rank[1];
        u32 value, winner;
        asm("redux.sync.max.u32 %0, %1, -1;" : "=r"(value) : "r"(best));
        const u32 candidate = rank[0] == value ? lane : (rank[1] == value ? lane + 32 : 64u);
        asm("redux.sync.min.u32 %0, %1, -1;" : "=r"(winner) : "r"(candidate));
        const float p = sum_float(value - 1);
        mass += p;
        if (lane == slot) { selected = winner; probability = p; }
        if (winner == lane) rank[0] = 0;
        if (winner == lane + 32) rank[1] = 0;
    }
    if (lane < 8) {
        scores[lane] = static_cast<float>(selected);
        scores[lane + 8] = probability / mass;
    }
}
