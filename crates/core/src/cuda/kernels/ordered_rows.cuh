// Strict CPU-order projections: decode each original coefficient once per
// output row and reuse it across independent token rows, without reassociation.
#pragma once
#include "projection.cuh"

template<u32 N>
struct OrderedRows {
    const float *x[N];
    float sums[N];

    DEVICE void add(float weight, u32 column) {
        #pragma unroll
        for (u32 i = 0; i < N; ++i) sums[i] += weight * x[i][column];
    }
};

// Access the original four-byte nibble words from either GGUF or the
// reversible panel layout. All eight words are reused for both K groups.
DEVICE u32 ordered_q4_word(const u8 *block, bool packed, u32 row, u32 pair, u32 k) {
    if (!packed) return encoded_u32(block + 16 + pair * 32 + k * 4);
    const u32 lane = (row % 8) * 4 + k % 4;
    const u32 word = row / 8 + (k / 4) * 2;
    return *reinterpret_cast<const u32 *>(block + pair * 512 + lane * 16 + word * 4);
}

template<u32 N>
DEVICE void ordered_q4_rows(const u8 *weights, u32 row, u32 columns, bool packed, OrderedRows<N> &out) {
    const u32 groups = columns / 256, panel_row = row % 16;
    const u8 *raw = packed ? nullptr : weights + static_cast<unsigned long long>(row) * groups * 144;
    for (u32 b = 0; b < groups; ++b) {
        const u8 *block = packed ? q4_panel(weights,columns,row,b) : raw + b * 144;
        const u16 *units = packed ? reinterpret_cast<const u16 *>(block + 2048) + panel_row * 2 : nullptr;
        const float d = half_value(packed ? units[0] : encoded_u16(block));
        const float m = half_value(packed ? units[1] : encoded_u16(block + 2));
        for (u32 pair = 0; pair < 4; ++pair) {
            u32 codes[8];
            #pragma unroll
            for (u32 k = 0; k < 8; ++k) codes[k] = ordered_q4_word(block,packed,panel_row,pair,k);
            #pragma unroll
            for (u32 h = 0; h < 2; ++h) {
                const u32 g = pair * 2 + h;
                u32 slope, offset;
                if (packed) {
                    const u32 params = reinterpret_cast<const u16 *>(block + 2112)[g * 16 + panel_row];
                    slope = params & 63;
                    offset = (params >> 6) & 63;
                } else q4_group_factors(block + 4,g,slope,offset);
                const float scale = d * static_cast<float>(slope), minimum = m * static_cast<float>(offset);
                #pragma unroll
                for (u32 k = 0; k < 8; ++k) {
                    #pragma unroll
                    for (u32 j = 0; j < 4; ++j) {
                        const u32 code = (codes[k] >> (j*8 + h*4)) & 15;
                        out.add(scale * static_cast<float>(code) - minimum,b*256+g*32+k*4+j);
                    }
                }
            }
        }
    }
}

template<u32 N>
DEVICE void ordered_q5_rows(const u8 *weights, u32 row, u32 columns, OrderedRows<N> &out) {
    const u32 blocks = columns / 32;
    const u8 *raw = weights + static_cast<unsigned long long>(row) * blocks * 22;
    for (u32 b = 0; b < blocks; ++b) {
        const u8 *block = raw + b * 22;
        const float scale = half_value(encoded_u16(block));
        const u32 high = encoded_u32(block + 2);
        u32 codes[4];
        #pragma unroll
        for (u32 k = 0; k < 4; ++k) codes[k] = encoded_u32(block + 6 + k*4);
        #pragma unroll
        for (u32 h = 0; h < 2; ++h) {
            #pragma unroll
            for (u32 k = 0; k < 4; ++k) {
                #pragma unroll
                for (u32 j = 0; j < 4; ++j) {
                    const u32 i = h*16+k*4+j;
                    const u32 low = (codes[k] >> (j*8+h*4)) & 15;
                    const int code = static_cast<int>(low | (((high >> i) & 1) << 4)) - 16;
                    out.add(scale * static_cast<float>(code),b*32+i);
                }
            }
        }
    }
}

template<u32 N>
DEVICE void ordered_q6_rows(const u8 *weights, u32 row, u32 columns, OrderedRows<N> &out) {
    const u32 blocks = columns / 256;
    const u8 *raw = weights + static_cast<unsigned long long>(row) * blocks * 210;
    for (u32 b = 0; b < blocks; ++b) {
        const u8 *block = raw + b * 210;
        const float unit = half_value(encoded_u16(block + 208));
        for (u32 g = 0; g < 8; ++g) {
            const u32 plane = g % 4;
            const u8 *low = block + (g/4)*64 + (plane%2)*32;
            const u8 *high = block + 128 + (g/4)*32;
            #pragma unroll
            for (u32 p = 0; p < 2; ++p) {
                const float scale = unit * static_cast<float>(static_cast<i8>(block[192 + g*2 + p]));
                #pragma unroll
                for (u32 j = 0; j < 16; ++j) {
                    const u32 k = p*16+j;
                    const u32 code = ((low[k] >> (4*(plane/2))) & 15) | (((high[k] >> (2*plane)) & 3) << 4);
                    out.add(scale * static_cast<float>(static_cast<int>(code)-32),b*256+g*32+k);
                }
            }
        }
    }
}

template<u32 N>
DEVICE void ordered_q8_rows(const u8 *weights, u32 row, u32 columns, u32 rows, OrderedRows<N> &out) {
    for (u32 b = 0; b < columns / 32; ++b) {
        float dot[N] = {};
        #pragma unroll
        for (u32 k = 0; k < 32; ++k) {
            const float w = static_cast<float>(q8_coefficient(weights,columns,row,b*32+k));
            #pragma unroll
            for (u32 i = 0; i < N; ++i) dot[i] += w * out.x[i][b*32+k];
        }
        const float scale = q8_scale(weights,columns,rows,row,b);
        #pragma unroll
        for (u32 i = 0; i < N; ++i) out.sums[i] += scale * dot[i];
    }
}

template<u32 N>
DEVICE void ordered_weight_rows(const u8 *weights, u32 row, u32 columns, u32 rows,
                                u32 kind, OrderedRows<N> &out) {
    if (kind == 4 || kind == Q4_PANEL_ENCODING) {
        ordered_q4_rows(weights,row,columns,kind==Q4_PANEL_ENCODING,out);
    } else if (kind == 5) ordered_q5_rows(weights,row,columns,out);
    else if (kind == 6) ordered_q6_rows(weights,row,columns,out);
    else if (kind == 8) ordered_q8_rows(weights,row,columns,rows,out);
    else if (kind == 0) {
        const float *w = reinterpret_cast<const float *>(weights) + static_cast<unsigned long long>(row)*columns;
        for (u32 k = 0; k < columns; ++k) out.add(w[k],k);
    } else {
        const u8 *w = weights + static_cast<unsigned long long>(row)*columns*2;
        for (u32 k = 0; k < columns; ++k) out.add(encoded_bfloat(encoded_u16(w+k*2)),k);
    }
}

template<u32 N>
DEVICE void ordered_project_slots(const u8 *w, const float *input, float *output, u32 columns,
                                  u32 rows, u32 row, u32 kind, const u32 *slots,
                                  u32 count, u32 first, bool routed, bool down) {
    OrderedRows<N> work = {};
    u32 destination[N];
    #pragma unroll
    for (u32 i = 0; i < N; ++i) {
        const u32 slot = routed ? slots[i<count ? i : 0] : first+(i<count ? i : 0);
        const u32 token = routed && !down ? slot/8 : slot;
        destination[i] = slot;
        work.x[i] = input + static_cast<unsigned long long>(token)*columns;
    }
    ordered_weight_rows(w,row,columns,rows,kind,work);
    #pragma unroll
    for (u32 i = 0; i < N; ++i)
        if (i < count) output[static_cast<unsigned long long>(destination[i])*rows+row] = work.sums[i];
}

// Each thread has one output row; four independent tokens share its weights.
KERNEL void project_ordered_rows4(const u8 *weights, const float *input, float *output,
                                  u32 columns, u32 rows, u32 kind, u32 count) {
    const u32 row = block_x()*block_size()+thread_x();
    if (row >= rows) return;
    const u32 first = block_y()*4;
    const u32 n = count-first < 4 ? count-first : 4;
    if (n == 1) ordered_project_slots<1>(weights,input,output,columns,rows,row,kind,nullptr,n,first,false,false);
    else ordered_project_slots<4>(weights,input,output,columns,rows,row,kind,nullptr,n,first,false,false);
}

// The stable expert-four plan preserves the original slot and reduction
// order. Invalid routes have already been marked by the plan builder.
KERNEL void routed_project_ordered_rows4(const unsigned long long *table, const float *input,
                                         float *gate, float *up, const u32 *plan,
                                         u32 columns, u32 rows, u32 kind, u32 down,
                                         u32 count, u32 max_groups) {
    const u32 routes = count*8, group = block_y();
    if (group >= plan[routes+3*max_groups]) return;
    const u32 *desc = plan+routes+3*group;
    const u32 row_groups = (rows+block_size()-1)/block_size();
    const u32 role = down ? 2 : block_x()/row_groups;
    const u32 row = (block_x()%row_groups)*block_size()+thread_x();
    if (row >= rows) return;
    const u8 *weights = reinterpret_cast<const u8 *>(table[role*64+desc[0]]);
    float *output = role == 1 ? up : gate;
    const u32 *slots = plan+desc[1];
    if (desc[2] == 1) ordered_project_slots<1>(weights,input,output,columns,rows,row,kind,slots,1,0,true,down);
    else ordered_project_slots<4>(weights,input,output,columns,rows,row,kind,slots,desc[2],0,true,down);
}
