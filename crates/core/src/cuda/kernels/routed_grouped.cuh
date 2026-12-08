// Device-resident groups of routes for one expert and original output slots.
#pragma once
#include "routed.cuh"

template<u32 GroupSize>
DEVICE void routed_descriptors(const u32 *counts, u32 *offsets, u32 *plan,
                               u32 routes, u32 max_groups) {
    u32 cursor = 0, groups = 0;
    for (u32 id = 0; id < 64; ++id) {
        offsets[id] = cursor;
        for (u32 first = 0; first < counts[id]; first += GroupSize) {
            plan[routes + 3 * groups] = id;
            plan[routes + 3 * groups + 1] = cursor + first;
            const u32 remaining = counts[id] - first;
            plan[routes + 3 * groups + 2] = remaining < GroupSize ? remaining : GroupSize;
            ++groups;
        }
        cursor += counts[id];
    }
    offsets[64] = cursor;
    plan[routes + 3 * max_groups] = groups;
}

template<u32 GroupSize>
DEVICE void make_routed_plan(const float *router, u32 *plan, float *gate, float *up,
                             u32 count, u32 inner, u32 max_groups) {
    SHARED u32 counts[64];
    SHARED u32 offsets[65];
    const u32 expert = thread_x();
    const u32 routes = count * 8;
    u32 matches = 0;
    for (u32 route = 0; route < routes; ++route) {
        const float id = router[(route / 8) * 64 + route % 8];
        matches += static_cast<u32>(id == static_cast<float>(expert));
    }
    counts[expert] = matches;
    barrier();
    if (expert == 0) routed_descriptors<GroupSize>(counts,offsets,plan,routes,max_groups);
    barrier();
    u32 cursor = offsets[expert];
    for (u32 route = 0; route < routes; ++route) {
        const float id = router[(route / 8) * 64 + route % 8];
        if (id == static_cast<float>(expert)) {
            plan[cursor++] = route;
        } else if (!(id >= 0.0f && id < 64.0f && id == static_cast<float>(static_cast<u32>(id)))) {
            const float invalid = __builtin_nanf("");
            for (u32 row = expert; row < inner; row += 64) {
                gate[route * inner + row] = invalid;
                up[route * inner + row] = invalid;
            }
        }
    }
}

KERNEL void plan_routed_groups(const float *router, u32 *plan, float *gate, float *up,
                               u32 count, u32 inner, u32 max_groups) {
    make_routed_plan<4>(router, plan, gate, up, count, inner, max_groups);
}

KERNEL void plan_routed_octets(const float *router, u32 *plan, float *gate, float *up,
                               u32 count, u32 inner, u32 max_groups) {
    make_routed_plan<8>(router, plan, gate, up, count, inner, max_groups);
}

// Eight lanes read the eight selected expert IDs of one token together.
// The second pass scatters each match at its stable rank in original order.
template<u32 GroupSize>
DEVICE void make_parallel_plan(const float *router, u32 *plan, float *gate, float *up,
                               u32 count, u32 inner, u32 max_groups) {
    SHARED u32 counts[64], offsets[65];
    const u32 tid = thread_x(), expert = tid / 8, within = tid % 8;
    const u32 routes = count * 8;
    u32 matches = 0;
    for (u32 token = 0; token < count; ++token)
        matches += static_cast<u32>(router[token * 64 + within] == static_cast<float>(expert));
    #pragma unroll
    for (u32 bit = 4; bit; bit >>= 1) {
        u32 other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(other) : "r"(matches), "r"(bit));
        matches += other;
    }
    if (!within) counts[expert] = matches;
    barrier();
    if (!tid) routed_descriptors<GroupSize>(counts,offsets,plan,routes,max_groups);
    barrier();

    u32 cursor = offsets[expert];
    const u32 subgroup = (tid % 32) & ~7u;
    for (u32 token = 0; token < count; ++token) {
        const float id = router[token * 64 + within];
        const bool selected = id == static_cast<float>(expert);
        u32 mask;
        asm("{ .reg .pred p; setp.ne.u32 p, %1, 0; vote.ballot.sync.b32 %0, p, -1; }"
            : "=r"(mask) : "r"(static_cast<u32>(selected)));
        mask = (mask >> subgroup) & 255u;
        if (selected) plan[cursor + __builtin_popcount(mask & ((1u << within) - 1))] = token * 8 + within;
        cursor += __builtin_popcount(mask);
        if (!expert && !(id >= 0.0f && id < 64.0f && id == static_cast<float>(static_cast<u32>(id)))) {
            for (u32 row = 0; row < inner; ++row) {
                gate[(token * 8 + within) * inner + row] = __builtin_nanf("");
                up[(token * 8 + within) * inner + row] = __builtin_nanf("");
            }
        }
    }
}

KERNEL void plan_routed_parallel_groups(const float *router, u32 *plan, float *gate, float *up,
                                        u32 count, u32 inner, u32 max_groups) {
    make_parallel_plan<4>(router,plan,gate,up,count,inner,max_groups);
}

KERNEL void plan_routed_parallel_octets(const float *router, u32 *plan, float *gate, float *up,
                                        u32 count, u32 inner, u32 max_groups) {
    make_parallel_plan<8>(router,plan,gate,up,count,inner,max_groups);
}

// A reused exact same octet plan does not touch skipped invalid down rows.
KERNEL void invalidate_routed_rows(const float *router, float *projected, u32 count, u32 rows) {
    const u32 route = block_x() * (block_size() / 32) + thread_x() / 32;
    const u32 lane = thread_x() % 32;
    if (route >= count * 8) return;
    const float id = router[(route / 8) * 64 + route % 8];
    if (!(id >= 0.0f && id < 64.0f && id == static_cast<float>(static_cast<u32>(id)))) {
        for (u32 row = lane; row < rows; row += 32)
            projected[route * rows + row] = __builtin_nanf("");
    }
}

KERNEL void routed_project_grouped(const unsigned long long *table,
                                   const float *input, float *gate, float *up,
                                   const u32 *plan, u32 columns, u32 rows,
                                   u32 count, u32 max_groups) {
    const u32 routes = count * 8;
    const u32 active = plan[routes + 3 * max_groups];
    const u32 cohort = block_y();
    if (cohort >= active) return;
    const u32 expert = plan[routes + 3 * cohort];
    const u32 first = plan[routes + 3 * cohort + 1];
    const u32 n = plan[routes + 3 * cohort + 2];
    const u32 row_groups = (rows + 3) / 4;
    const u32 role = block_x() / row_groups;
    const u32 row = (block_x() % row_groups) * 4 + thread_x() / 32;
    if (row >= rows) return;
    const u32 lane = thread_x() % 32;
    const u8 *weights = reinterpret_cast<const u8 *>(table[role * 64 + expert]);
    const u8 *encoded = weights
        + static_cast<unsigned long long>(row) * encoded_row_bytes(4, columns);
    const float *x[4] = {input, input, input, input};
    u32 slots[4] = {0, 0, 0, 0};
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 item = 0; item < n; ++item) {
        slots[item] = plan[first + item];
        x[item] = input + (slots[item] / 8) * columns;
    }
    for (u32 column = lane; column < columns; column += 32) {
        const float weight = encoded_weight(encoded, column, 4);
        for (u32 item = 0; item < n; ++item)
            sums[item] += weight * x[item][column];
    }
    float *output = role == 0 ? gate : up;
    for (u32 item = 0; item < n; ++item) {
        const float sum = warp_sum(sums[item]);
        if (lane == 0) output[slots[item] * rows + row] = sum;
    }
}
