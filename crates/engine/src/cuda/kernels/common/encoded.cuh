// Direct GGUF coefficient reads for routed expert matrices.
#pragma once
#include "common/q4_tiles.cuh"
#include "projection/iq_tables.cuh"
#include "projection/nvfp4_hw.cuh"

DEVICE u8 iq3xxs_sign_mask_dev(u8 code7) {
    const u32 low = code7 & 0x7fu;
    const u32 parity = static_cast<u32>(__builtin_popcount(low) & 1);
    return static_cast<u8>(low | (parity << 7));
}

DEVICE float encoded_bfloat(u16 bits) {
    float result;
    const u32 expanded = static_cast<u32>(bits) << 16;
    asm("mov.b32 %0, %1;" : "=f"(result) : "r"(expanded));
    return result;
}

DEVICE u32 encoded_row_bytes(u32 kind, u32 columns) {
    if (kind == 1 || kind == 2) return columns * 2;
    if (kind == 5) return (columns / 32) * 22;
    if (kind == 4) return (columns / 256) * 144;
    if (kind == 7) return (columns / 256) * 176;
    if (kind == 20) return (columns / 32) * 18;
    if (kind == 23) return (columns / 256) * 136;
    if (kind == 18) return (columns / 256) * 98;
    if (kind == 21) return (columns / 256) * 110;
    if (kind == 40) return (columns / 64) * 36;
    return (columns / 256) * 210;
}

DEVICE float encoded_weight(const u8 *row, u32 column, u32 kind) {
    if (kind == 1) return encoded_bfloat(encoded_u16(row + column * 2));
    if (kind == 2) return half_value(encoded_u16(row + column * 2));
    if (kind == 5) {
        const u8 *block = row + (column / 32) * 22;
        const u32 i = column % 32;
        const u32 low = (block[6 + i % 16] >> (4 * (i / 16))) & 15;
        const u32 high = (encoded_u32(block + 2) >> i) & 1;
        return half_value(encoded_u16(block))
            * static_cast<float>(static_cast<int>(low | (high << 4)) - 16);
    }
    if (kind == 4) {
        const u8 *block = row + (column / 256) * 144;
        const u32 i = column % 256;
        const u32 group = i / 32;
        u32 slope, offset;
        q4_group_factors(block + 4, group, slope, offset);
        const u8 pair = block[16 + (group / 2) * 32 + i % 32];
        const u32 code = (pair >> (4 * (group % 2))) & 15;
        const float scale = half_value(encoded_u16(block)) * static_cast<float>(slope);
        const float minimum = half_value(encoded_u16(block + 2)) * static_cast<float>(offset);
        return scale * static_cast<float>(code) - minimum;
    }
    if (kind == 7) {
        const u8 *block = row + (column / 256) * 176;
        const u32 i = column % 256;
        const u32 group = i / 32;
        const u32 j = i % 32;
        u32 slope, offset;
        q4_group_factors(block + 4, group, slope, offset);
        const u8 pair = block[48 + (group / 2) * 32 + j];
        const u32 low = (pair >> (4 * (group % 2))) & 15;
        const u32 high = (block[16 + j] >> group) & 1;
        const u32 code = low | (high << 4);
        const float scale = half_value(encoded_u16(block)) * static_cast<float>(slope);
        const float minimum = half_value(encoded_u16(block + 2)) * static_cast<float>(offset);
        return scale * static_cast<float>(code) - minimum;
    }
    if (kind == 20) {
        const u8 *block = row + (column / 32) * 18;
        const u32 i = column % 32;
        const u8 byte = block[2 + (i & 15u)];
        const u32 idx = (i < 16u) ? (byte & 15u) : (byte >> 4);
        return half_value(encoded_u16(block)) * static_cast<float>(KVALUES_IQ4NL[idx]);
    }
    if (kind == 23) {
        const u8 *block = row + (column / 256) * 136;
        const u32 i = column % 256;
        const u32 sub = i >> 5;
        const u32 j = i & 31u;
        const u32 low = (block[4 + (sub >> 1)] >> (4 * (sub & 1u))) & 15u;
        const u32 high = (encoded_u16(block + 2) >> (2 * sub)) & 3u;
        const float scale = half_value(encoded_u16(block))
            * static_cast<float>(static_cast<int>(low | (high << 4)) - 32);
        const u8 byte = block[8 + sub * 16 + (j & 15u)];
        const u32 idx = (j < 16u) ? (byte & 15u) : (byte >> 4);
        return scale * static_cast<float>(KVALUES_IQ4NL[idx]);
    }
    if (kind == 18) {
        const u8 *block = row + (column / 256) * 98;
        const u32 i = column % 256;
        const u32 group = i >> 5;
        const u32 l = (i >> 3) & 3u;
        const u32 sub4 = (i >> 2) & 1u;
        const u32 lane4 = i & 3u;
        const u32 aux = encoded_u32(block + 66 + group * 4);
        const float scale = half_value(encoded_u16(block))
            * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const u8 signs = iq3xxs_sign_mask_dev(static_cast<u8>((aux >> (7 * l)) & 0x7fu));
        const u32 grid = IQ3XXS_GRID[block[2 + group * 8 + 2 * l + sub4]];
        const u32 mag = (grid >> (8 * lane4)) & 0xffu;
        const float s = ((signs >> (sub4 * 4 + lane4)) & 1u) ? -1.0f : 1.0f;
        return scale * static_cast<float>(mag) * s;
    }
    if (kind == 21) {
        const u8 *block = row + (column / 256) * 110;
        const u32 i = column % 256;
        const u32 group = i >> 5;
        const u32 l = (i >> 3) & 3u;
        const u32 sub4 = (i >> 2) & 1u;
        const u32 lane4 = i & 3u;
        const u32 nibble = (block[106 + (group >> 1)] >> (4 * (group & 1u))) & 15u;
        const float scale = half_value(encoded_u16(block)) * static_cast<float>(1 + 2 * nibble);
        const u32 qidx = 2 * l + sub4;
        const u32 gidx = static_cast<u32>(block[2 + group * 8 + qidx])
            | ((static_cast<u32>((block[66 + group] >> qidx) & 1u)) << 8);
        const u32 mag = (IQ3S_GRID[gidx] >> (8 * lane4)) & 0xffu;
        const u8 sign_byte = block[74 + group * 4 + l];
        const float s = ((sign_byte >> (sub4 * 4 + lane4)) & 1u) ? -1.0f : 1.0f;
        return scale * static_cast<float>(mag) * s;
    }
    if (kind == 40) {
        const u8 *block = row + (column / 64u) * 36u;
        const u32 i = column & 63u;
        const u32 sub = i >> 4;
        const u32 j = i & 15u;
        const u8 byte = block[4u + sub * 8u + (j & 7u)];
        const u32 h2 = cvt_e2m1x2_to_f16x2(byte);
        const u16 h = static_cast<u16>((j < 8u) ? (h2 & 0xffffu) : (h2 >> 16));
        return nvfp4_ue4m3_to_f32(block[sub]) * half_value(h);
    }
    const u8 *block = row + (column / 256) * 210;
    const u32 i = column % 256;
    const u32 group = i / 32;
    const u32 plane = group % 4;
    const u32 j = i % 32;
    const u32 low = (block[(group / 4) * 64 + (plane % 2) * 32 + j]
        >> (4 * (plane / 2))) & 15;
    const u32 high = (block[128 + (group / 4) * 32 + j] >> (2 * plane)) & 3;
    const float scale = half_value(encoded_u16(block + 208))
        * static_cast<float>(static_cast<i8>(block[192 + group * 2 + j / 16]));
    return scale * static_cast<float>(static_cast<int>(low | (high << 4)) - 32);
}

// Four independent warps own four output rows for one token.
DEVICE void project_encoded_tile_generic(const u8 *weights, const float *x, float *out,
                                         u32 columns, u32 rows, u32 kind, u32 group) {
    const u32 row = group * 4 + thread_x() / 32;
    if (row >= rows) return;
    const u32 lane = thread_x() % 32;
    const u8 *encoded = weights
        + static_cast<unsigned long long>(row) * encoded_row_bytes(kind, columns);
    float sum = 0.0f;
    for (u32 column = lane; column < columns; column += 32)
        sum += encoded_weight(encoded, column, kind) * x[column];
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}

// Reuse the two low-nibble planes, high-bit byte and original half scale
// across each 128-column half block. Every lane visits the same ascending
// K columns and uses the same scalar products and warp reduction as before.
DEVICE float q6_lane_dot(const u8 *encoded, const float *x, u32 columns, u32 lane) {
    float sum = 0.0f;
    for (u32 b = 0; b < columns / 256; ++b) {
        const u8 *block = encoded + b * 210;
        const float unit = half_value(encoded_u16(block + 208));
        #pragma unroll
        for (u32 h = 0; h < 2; ++h) {
            const u32 low[2] = {block[h * 64 + lane], block[h * 64 + 32 + lane]};
            const u32 high = block[128 + h * 32 + lane];
            const u8 *scale = block + 192 + h * 8 + lane / 16;
            const float *input = x + b * 256 + h * 128 + lane;
            #pragma unroll
            for (u32 group = 0; group < 4; ++group) {
                const u32 code = ((low[group % 2] >> (4 * (group / 2))) & 15)
                    | (((high >> (group * 2)) & 3) << 4);
                const float factor = unit * static_cast<float>(static_cast<i8>(scale[group * 2]));
                const float weight = factor * static_cast<float>(static_cast<int>(code) - 32);
                sum += weight * input[group * 32];
            }
        }
    }
    return sum;
}

DEVICE void project_q6_tile(const u8 *weights, const float *x, float *out,
                            u32 columns, u32 rows, u32 group) {
    const u32 row = group * 4 + thread_x() / 32;
    if (row >= rows) return;
    const u32 lane = thread_x() % 32;
    const u8 *encoded = weights + static_cast<unsigned long long>(row) * (columns / 256) * 210;
    const float sum = warp_sum(q6_lane_dot(encoded, x, columns, lane));
    if (lane == 0) out[row] = sum;
}

// Q4_K uses the same K order and warp reduction while sharing each byte's
// low/high coefficients and each block's scale units across both visits.
DEVICE void project_encoded_tile(const u8 *weights, const float *x, float *out,
                                 u32 columns, u32 rows, u32 kind, u32 group) {
    if (kind == 0x106) {
        const u32 row = group * 4 + thread_x() / 32;
        if (row >= rows) return;
        const u32 lane = thread_x() % 32;
        const u32 blocks32 = columns / 32;
        const u32 rg = row / 16;
        const u32 r_local = row % 16;
        const u32 half = lane / 16;
        const u32 k16 = lane % 16;
        const u32 p_lane = (r_local % 8) * 4 + (k16 / 4);
        const u32 word = half * 2 + (r_local / 8);
        const u32 byte_off = p_lane * 16 + word * 4 + (k16 % 4);
        float dot = 0.0f;
        for (u32 b = 0; b < blocks32; ++b) {
            const u8 *p = weights + (static_cast<unsigned long long>(rg) * blocks32 + b) * 576;
            const float sc = half_value(reinterpret_cast<const u16 *>(p + 512)[half * 16 + r_local]);
            const float w = sc * static_cast<float>(static_cast<i8>(p[byte_off]));
            dot += w * x[b * 32 + lane];
        }
        dot = warp_sum(dot);
        if (lane == 0) out[row] = dot;
        return;
    }
    if (kind == Q4_PANEL_ENCODING) {
        const u32 row = group * 4 + thread_x() / 32;
        if (row >= rows) return;
        const u32 lane = thread_x() % 32;
        float dot = 0.0f;
        for (u32 b = 0; b < columns / 256; ++b) {
            const u8 *p = q4_panel(weights, columns, row, b);
            const u32 panel_row = row % 16;
            const u16 *units = reinterpret_cast<const u16 *>(p + 2048) + panel_row * 2;
            const float scale_unit = half_value(units[0]), minimum_unit = half_value(units[1]);
            const u16 *factors = reinterpret_cast<const u16 *>(p + 2112) + panel_row;
            const u32 data_lane = (panel_row % 8) * 4 + (lane % 16) / 4;
            const u32 word = panel_row / 8 + (lane / 16) * 2;
            for (u32 pair = 0; pair < 4; ++pair) {
                const u32 codes = p[pair * 512 + data_lane * 16 + word * 4 + lane % 4];
                #pragma unroll
                for (u32 half = 0; half < 2; ++half) {
                    const u32 g = pair * 2 + half;
                    const u32 params = factors[g * 16];
                    const float slope = scale_unit * static_cast<float>(params & 63);
                    const float offset = minimum_unit * static_cast<float>((params >> 6) & 63);
                    const float weight = slope * static_cast<float>((codes >> (4 * half)) & 15) - offset;
                    dot += weight * x[b * 256 + g * 32 + lane];
                }
            }
        }
        dot = warp_sum(dot);
        if (lane == 0) out[row] = dot;
        return;
    }
    if (kind == 6) {
        project_q6_tile(weights, x, out, columns, rows, group);
        return;
    }
    if (kind != 4) {
        project_encoded_tile_generic(weights, x, out, columns, rows, kind, group);
        return;
    }
    const u32 row = group * 4 + thread_x() / 32;
    if (row >= rows) return;
    const u32 lane = thread_x() % 32;
    const u8 *encoded = weights
        + static_cast<unsigned long long>(row) * encoded_row_bytes(kind, columns);
    float sum = 0.0f;
    for (u32 b = 0; b < columns / 256; ++b) {
        const u8 *block = encoded + b * 144;
        const u8 *factors = block + 4;
        const float unit = half_value(encoded_u16(block));
        const float min_unit = half_value(encoded_u16(block + 2));
        for (u32 pair = 0; pair < 4; ++pair) {
            const u8 codes = block[16 + pair * 32 + lane];
            for (u32 half = 0; half < 2; ++half) {
                const u32 g = pair * 2 + half;
                u32 slope, offset;
                q4_group_factors(factors, g, slope, offset);
                const u32 code = (codes >> (4 * half)) & 15;
                const float scale = unit * static_cast<float>(slope);
                const float minimum = min_unit * static_cast<float>(offset);
                const float weight = scale * static_cast<float>(code) - minimum;
                sum += weight * x[b * 256 + g * 32 + lane];
            }
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}

KERNEL void project_encoded(const u8 *weights, const float *input, float *out,
                            u32 columns, u32 rows, u32 kind) {
    const unsigned long long token = block_y();
    project_encoded_tile(weights, input + token * columns, out + token * rows,
                         columns, rows, kind, block_x());
}

KERNEL void project_encoded_generic_probe(const u8 *weights, const float *input, float *out,
                                          u32 columns, u32 rows, u32 kind) {
    const unsigned long long token = block_y();
    project_encoded_tile_generic(weights, input + token * columns, out + token * rows,
                                 columns, rows, kind, block_x());
}

DEVICE float encoded_at(const u8 *weights, u32 row, u32 columns, u32 column, u32 kind) {
    if (kind == 0x106) {
        const u32 blocks32 = columns / 32;
        const u32 rg = row / 16;
        const u32 r_local = row % 16;
        const u32 b = column / 32;
        const u32 k = column % 32;
        const u32 half = k / 16;
        const u32 k16 = k % 16;
        const u8 *p = weights + (static_cast<unsigned long long>(rg) * blocks32 + b) * 576;
        const u32 p_lane = (r_local % 8) * 4 + (k16 / 4);
        const u32 word = half * 2 + (r_local / 8);
        const float sc = half_value(reinterpret_cast<const u16 *>(p + 512)[half * 16 + r_local]);
        return sc * static_cast<float>(static_cast<i8>(p[p_lane * 16 + word * 4 + (k16 % 4)]));
    }
    if (kind == Q4_PANEL_ENCODING) {
        return q4_panel_weight(q4_panel(weights, columns, row, column / 256),
                               row % 16, (column / 32) % 8, column % 32);
    }
    return encoded_weight(weights + static_cast<unsigned long long>(row) * encoded_row_bytes(kind, columns),
                          column, kind);
}

// Diagnostic reductions. They keep the same encoded bytes and F32 products
// while changing only the order of addition within each output row.
KERNEL void project_encoded_block_ordered(const u8 *weights, const float *input,
                                          float *out, u32 columns, u32 rows, u32 kind) {
    const unsigned long long token = block_y();
    const float *x = input + token * columns;
    float *y = out + token * rows;
    const u32 row = block_x() * 4 + thread_x() / 32;
    if (row >= rows) return;
    const u32 lane = thread_x() % 32;
    float sum = 0.0f;
    for (u32 base = 0; base < columns; base += 32) {
        const u32 column = base + lane;
        const float term = column < columns
            ? encoded_at(weights, row, columns, column, kind) * x[column] : 0.0f;
        const float block = warp_sum(term);
        if (lane == 0) sum += block;
    }
    if (lane == 0) y[row] = sum;
}

DEVICE void project_encoded_tile_serial(const u8 *weights, const float *x,
                                        float *y, u32 columns, u32 rows,
                                        u32 kind, u32 group) {
    const u32 row = group * 4 + thread_x() / 32;
    if (row >= rows || thread_x() % 32 != 0) return;
    float sum = 0.0f;
    for (u32 column = 0; column < columns; ++column)
        sum += encoded_at(weights, row, columns, column, kind) * x[column];
    y[row] = sum;
}

KERNEL void project_encoded_serial(const u8 *weights, const float *input,
                                   float *out, u32 columns, u32 rows, u32 kind) {
    const unsigned long long token = block_y();
    project_encoded_tile_serial(weights, input + token * columns,
                                out + token * rows, columns, rows, kind, block_x());
}

DEVICE void project_encoded_tile_row_serial(const u8 *weights, const float *x,
                                            float *y, u32 columns, u32 rows,
                                            u32 kind, u32 group) {
    const u32 row = group * block_size() + thread_x();
    if (row >= rows) return;
    float sum = 0.0f;
    for (u32 column = 0; column < columns; ++column)
        sum += encoded_at(weights, row, columns, column, kind) * x[column];
    y[row] = sum;
}

KERNEL void project_encoded_row_serial(const u8 *weights, const float *input,
                                       float *out, u32 columns, u32 rows, u32 kind) {
    const unsigned long long token = block_y();
    project_encoded_tile_row_serial(weights, input + token * columns,
                                    out + token * rows, columns, rows, kind, block_x());
}
