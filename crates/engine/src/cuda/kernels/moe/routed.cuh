// Each CTA receives one selected expert through a resident pointer table.
// The same projection arithmetic is used for individual and routed matrices.
#pragma once

KERNEL void routed_project(const unsigned long long *table, const float *router,
                           const float *input, float *first_out, float *second_out,
                           u32 columns, u32 rows, u32 kind, u32 down) {
    const u32 route = block_y();
    const u32 token = route / 8;
    const u32 slot = route % 8;
    const float selected = router[token * 64 + slot];
    const u32 group_size = kind == 8 ? 16 : 4;
    const u32 groups = (rows + group_size - 1) / group_size;
    const u32 role = down ? 2 : block_x() / groups;
    const u32 group = block_x() % groups;
    float *out = (role == 1 ? second_out : first_out) + route * rows;
    if (!(selected >= 0.0f && selected < 64.0f)) {
        // Guard the table lookup and propagate an invalid distribution.
        const u32 row = group * group_size + thread_x();
        if (thread_x() < group_size && row < rows) out[row] = __builtin_nanf("");
        return;
    }
    const u8 *weights = reinterpret_cast<const u8 *>(table[role * 64 + static_cast<u32>(selected)]);
    const float *x = input + (down ? route : token) * columns;
    if (kind == 8) project_q8_tile(weights, x, out, columns, rows, group);
    else project_encoded_tile(weights, x, out, columns, rows, kind, group);
}

KERNEL void routed_reduce(const float *values, const float *router, float *out,
                          u32 width, u32 count) {
    const u32 i = block_x() * block_size() + thread_x();
    if (i >= width * count) return;
    const u32 token = i / width;
    const u32 column = i % width;
    const float *p = router + 64 * token + 8;
    const float *row = values + token * 8 * width + column;
    float sum = row[0] * p[0];
    for (u32 slot = 1; slot < 8; ++slot) sum += row[slot * width] * p[slot];
    out[i] = sum;
}
