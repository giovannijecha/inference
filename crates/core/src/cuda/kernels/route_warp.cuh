// One warp per token. Both probability sums retain their serial F32 order.
#pragma once
#include "common.cuh"

KERNEL void mellum_routes_warp(float *scores) {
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
    // Nonnegative finite float bits sort by magnitude. Reserve zero for
    // an already selected expert so that real zero-probability ties survive.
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
