// Grouped multi-token (up to 64 routes per expert) TF32 Tensor-Core routed MoE
// kernels (`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`) over raw GGUF
// formats: IQ3_XXS (18), IQ3_S (21), IQ4_XS (23), IQ4_NL (20), Q4_K (4), Q8_0 (8).
// For all zero-offset formats (IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q8_0), integer codes
// (`i8`) are exact in 10-bit TF32 and per-block scales are applied in full F32
// after each K=32 block accumulation, halving quantization error and removing
// per-element scale multiplies from dequantization.
#pragma once
#include "moe/routed_generic.cuh"
#include "projection/balanced_mmq.cuh"

DEVICE float bits_to_float(u32 bits) {
    float out;
    asm("mov.b32 %0, %1;" : "=f"(out) : "r"(bits));
    return out;
}

DEVICE void pack_s8x4_exact_tf32(u32 w, u32 *dst) {
    dst[0] = float_bits(static_cast<float>(static_cast<i8>(w & 0xffu)));
    dst[1] = float_bits(static_cast<float>(static_cast<i8>((w >> 8) & 0xffu)));
    dst[2] = float_bits(static_cast<float>(static_cast<i8>((w >> 16) & 0xffu)));
    dst[3] = float_bits(static_cast<float>(static_cast<i8>((w >> 24) & 0xffu)));
}

DEVICE void pack_u4x4_affine_tf32(u32 w, float ds, float dm, u32 *dst) {
    dst[0] = cvt_tf32(static_cast<float>(w & 0xffu) * ds - dm);
    dst[1] = cvt_tf32(static_cast<float>((w >> 8) & 0xffu) * ds - dm);
    dst[2] = cvt_tf32(static_cast<float>((w >> 16) & 0xffu) * ds - dm);
    dst[3] = cvt_tf32(static_cast<float>((w >> 24) & 0xffu) * ds - dm);
}

// Dequantize 8 contiguous elements `[k0 + q*8 .. k0 + q*8 + 7]` (`k0 % 32 == 0`,
// `q in 0..3`) of `matrix[row]` into 8 TF32 words at `dst[0..7]` and return the
// 32-element block scale (1.0f for affine Q4_K where scale/min are baked in).
DEVICE __attribute__((always_inline)) float load_raw_gguf_tf32x8(
    const u8 *matrix, u32 row, u32 columns,
    u32 k0, u32 q, u32 kind, const u32 *s_grid, u32 *dst) {
    if (kind == 18u) {
        // IQ3_XXS: 98 bytes / 256 cols
        const u32 sb = k0 >> 8;
        const u32 group = (k0 >> 5) & 7u;
        const u8 *blk = matrix + (static_cast<u64>(row) * (columns >> 8) + sb) * 98u;
        const u32 aux = encoded_u32(blk + 66u + group * 4u);
        const u8 signs = iq3xxs_sign_mask_dev(static_cast<u8>((aux >> (7u * q)) & 0x7fu));
        const u32 *lut = s_grid != nullptr ? s_grid : IQ3XXS_GRID;
        const u32 w0 = apply_4_signs_u8_to_s8(lut[blk[2u + group * 8u + 2u * q]], signs & 0xfu);
        const u32 w1 = apply_4_signs_u8_to_s8(lut[blk[2u + group * 8u + 2u * q + 1u]], signs >> 4);
        pack_s8x4_exact_tf32(w0, dst);
        pack_s8x4_exact_tf32(w1, dst + 4u);
        return half_value(encoded_u16(blk)) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    }

    if (kind == 21u) {
        // IQ3_S: 110 bytes / 256 cols
        const u32 sb = k0 >> 8;
        const u32 group = (k0 >> 5) & 7u;
        const u8 *blk = matrix + (static_cast<u64>(row) * (columns >> 8) + sb) * 110u;
        const u8 qh = blk[66u + group];
        const u32 i0 = static_cast<u32>(blk[2u + group * 8u + 2u * q])
            | ((static_cast<u32>((qh >> (2u * q)) & 1u)) << 8);
        const u32 i1 = static_cast<u32>(blk[2u + group * 8u + 2u * q + 1u])
            | ((static_cast<u32>((qh >> (2u * q + 1u)) & 1u)) << 8);
        const u8 signs = blk[74u + group * 4u + q];
        const u32 *lut = s_grid != nullptr ? s_grid : IQ3S_GRID;
        const u32 w0 = apply_4_signs_u8_to_s8(lut[i0], signs & 0xfu);
        const u32 w1 = apply_4_signs_u8_to_s8(lut[i1], signs >> 4);
        const u32 nibble = (blk[106u + (group >> 1)] >> (4u * (group & 1u))) & 15u;
        pack_s8x4_exact_tf32(w0, dst);
        pack_s8x4_exact_tf32(w1, dst + 4u);
        return half_value(encoded_u16(blk)) * static_cast<float>(1u + 2u * nibble);
    }

    if (kind == 23u) {
        // IQ4_XS: 136 bytes / 256 cols
        const u32 sb = k0 >> 8;
        const u32 sub = (k0 >> 5) & 7u;
        const u8 *blk = matrix + (static_cast<u64>(row) * (columns >> 8) + sb) * 136u;
        const u32 shift = (q & 2u) << 1;
        const u8 *qs = blk + 8u + sub * 16u + (q & 1u) * 8u;
        const u32 w0 = pack_4xi8_from_lut((encoded_u32(qs) >> shift) & 0x0f0f0f0fu);
        const u32 w1 = pack_4xi8_from_lut((encoded_u32(qs + 4u) >> shift) & 0x0f0f0f0fu);
        const u32 low = (blk[4u + (sub >> 1)] >> (4u * (sub & 1u))) & 15u;
        const u32 high = (encoded_u16(blk + 2u) >> (2u * sub)) & 3u;
        pack_s8x4_exact_tf32(w0, dst);
        pack_s8x4_exact_tf32(w1, dst + 4u);
        return half_value(encoded_u16(blk))
            * static_cast<float>(static_cast<int>(low | (high << 4)) - 32);
    }

    if (kind == 20u) {
        // IQ4_NL: 18 bytes / 32 cols
        const u32 b = k0 >> 5;
        const u8 *blk = matrix + (static_cast<u64>(row) * (columns >> 5) + b) * 18u;
        const u32 shift = (q & 2u) << 1;
        const u8 *qs = blk + 2u + (q & 1u) * 8u;
        const u32 w0 = pack_4xi8_from_lut((encoded_u32(qs) >> shift) & 0x0f0f0f0fu);
        const u32 w1 = pack_4xi8_from_lut((encoded_u32(qs + 4u) >> shift) & 0x0f0f0f0fu);
        pack_s8x4_exact_tf32(w0, dst);
        pack_s8x4_exact_tf32(w1, dst + 4u);
        return half_value(encoded_u16(blk));
    }

    if (kind == 4u) {
        // Raw Q4_K: 144 bytes / 256 cols
        const u32 sb = k0 >> 8;
        const u32 sub = (k0 >> 5) & 7u;
        const u8 *blk = matrix + (static_cast<u64>(row) * (columns >> 8) + sb) * 144u;
        const float d = half_value(encoded_u16(blk));
        const float dmin = half_value(encoded_u16(blk + 2u));
        const u8 *sc_bytes = blk + 4u;
        u32 sc, mn;
        if (sub < 4u) {
            sc = sc_bytes[sub] & 63u;
            mn = sc_bytes[sub + 4u] & 63u;
        } else {
            sc = (sc_bytes[sub + 4u] & 0x0fu) | ((sc_bytes[sub - 4u] >> 6) << 4);
            mn = (sc_bytes[sub + 4u] >> 4) | ((sc_bytes[sub] >> 6) << 4);
        }
        const float ds = d * static_cast<float>(sc);
        const float dm = dmin * static_cast<float>(mn);
        const u32 chunk = sub >> 1;
        const u32 shift = (sub & 1u) << 2;
        const u8 *qs = blk + 16u + chunk * 32u + q * 8u;
        const u32 w0 = (encoded_u32(qs) >> shift) & 0x0f0f0f0fu;
        const u32 w1 = (encoded_u32(qs + 4u) >> shift) & 0x0f0f0f0fu;
        pack_u4x4_affine_tf32(w0, ds, dm, dst);
        pack_u4x4_affine_tf32(w1, ds, dm, dst + 4u);
        return 1.0f;
    }

    if (kind == 40u) {
        // NVFP4: 36 bytes / 64 cols (two 16-elem UE4M3 sub-blocks per 32-elem K tile).
        const u32 b = k0 >> 6;
        const u32 sub = ((k0 >> 4) & 3u) + (q >> 1);
        const u32 is_hi = q & 1u;
        const u8 *blk = matrix + (static_cast<u64>(row) * (columns >> 6) + b) * 36u;
        const float scale = nvfp4_ue4m3_to_f32(blk[sub]);
        const u8 *qs = blk + 4u + sub * 8u;
        #pragma unroll
        for (u32 j = 0; j < 8u; ++j) {
            const u32 h2 = cvt_e2m1x2_to_f16x2(qs[j]);
            const u16 h = static_cast<u16>(is_hi ? (h2 >> 16) : (h2 & 0xffffu));
            dst[j] = cvt_tf32(half_value(h) * scale);
        }
        return 1.0f;
    }

    // Raw Q8_0 (kind == 8): 34 bytes / 32 cols
    const u32 b = k0 >> 5;
    const u8 *blk = matrix + (static_cast<u64>(row) * (columns >> 5) + b) * 34u;
    const u32 w0 = encoded_u32(blk + 2u + q * 8u);
    const u32 w1 = encoded_u32(blk + 6u + q * 8u);
    pack_s8x4_exact_tf32(w0, dst);
    pack_s8x4_exact_tf32(w1, dst + 4u);
    return half_value(encoded_u16(blk));
}

// Grouped fused gate + up + SwiGLU TF32 Tensor-Core kernel (BM=32, BN=64, BK=32).
// Threads 0..127 dequant `gate` and 128..255 dequant `up` in parallel (8 elems/thread).
// Grid: [ceil(inner / 32), num_groups, 1], Block: [256, 1, 1].
KERNEL __attribute__((launch_bounds(256, 4))) void routed_expert_tc_gate_up_swiglu(
    const unsigned long long *gate_ptrs,
    const unsigned long long *up_ptrs,
    const u32 *group_meta,
    const u32 *route_map,
    const float *act, float *out,
    u32 columns, u32 inner, u32 top_k, u32 gate_kind, u32 up_kind) {
    SHARED u32 sh_g[32][36];   // 4608 B (stride 36 -> 0 bank conflicts on MMA reads)
    SHARED u32 sh_u[32][36];   // 4608 B
    SHARED float sh_b[64][36]; // 9216 B (full F32 -> 2-term 20-bit TF32 MMA on B)
    SHARED float sh_gs[32];    //  128 B
    SHARED float sh_us[32];    //  128 B
    SHARED u32 sh_tok[64];     //  256 B
    SHARED u32 s_grid[512];    // 2048 B

    const u32 grp = block_y();
    const u32 off = group_meta[grp * 2u];
    const u32 m = group_meta[grp * 2u + 1u];
    if (m == 0u) return;

    const u32 row_base = block_x() * 32u;
    if (row_base >= inner) return;

    const u32 tid = thread_x();
    if (tid < m) {
        sh_tok[tid] = route_map[off + tid] / top_k;
    }
    const bool shared_lut = (gate_kind == up_kind) && (gate_kind == 18u || gate_kind == 21u);
    if (shared_lut) {
        if (gate_kind == 18u) {
            s_grid[tid] = IQ3XXS_GRID[tid];
        } else {
            s_grid[tid] = IQ3S_GRID[tid];
            s_grid[tid + 256u] = IQ3S_GRID[tid + 256u];
        }
    }
    barrier();

    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wy = warp >> 2;      // 0..1 (16 rows each = 32 rows)
    const u32 wx = warp & 3u;      // 0..3 (interleaved 8-route strips -> 64 routes)
    const u32 group = lane >> 2;   // 0..7
    const u32 t4 = lane & 3u;      // 0..3

    const bool is_up = (tid >= 128u);
    const u32 w_row = (tid & 127u) >> 2; // 0..31
    const u32 ld_q = tid & 3u;           // 0..3 -> 8 elements
    const u32 w_gr = row_base + w_row;
    const bool valid_w = w_gr < inner;
    const u8 *w_mat = reinterpret_cast<const u8 *>(is_up ? up_ptrs[grp] : gate_ptrs[grp]);
    const u32 w_kind = is_up ? up_kind : gate_kind;

    const u32 b_row = tid >> 2;          // 0..63
    const bool valid_tok = b_row < m;
    const u32 tok_src = valid_tok ? sh_tok[b_row] : 0u;

    float g_acc[2][4] = {};
    float u_acc[2][4] = {};

    const u32 r0 = wy * 16u + group;
    const u32 r1 = r0 + 8u;

    for (u32 k0 = 0u; k0 < columns; k0 += 32u) {
        u32 *w_dst = (is_up ? sh_u[w_row] : sh_g[w_row]) + ld_q * 8u;
        float sc = 0.0f;
        if (valid_w) {
            sc = load_raw_gguf_tf32x8(
                w_mat, w_gr, columns, k0, ld_q, w_kind, shared_lut ? s_grid : nullptr, w_dst);
        } else {
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) w_dst[e] = 0u;
        }
        if (ld_q == 0u) {
            if (is_up) sh_us[w_row] = sc; else sh_gs[w_row] = sc;
        }

        float *b_dst = sh_b[b_row] + ld_q * 8u;
        if (valid_tok) {
            const float *xp = act + static_cast<u64>(tok_src) * columns + k0 + ld_q * 8u;
            const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4u);
            b_dst[0] = v0[0];
            b_dst[1] = v0[1];
            b_dst[2] = v0[2];
            b_dst[3] = v0[3];
            b_dst[4] = v1[0];
            b_dst[5] = v1[1];
            b_dst[6] = v1[2];
            b_dst[7] = v1[3];
        } else {
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) b_dst[e] = 0.0f;
        }
        barrier();

        const float sg0 = sh_gs[r0], sg1 = sh_gs[r1];
        const float su0 = sh_us[r0], su1 = sh_us[r1];
        #pragma unroll
        for (u32 ni = 0u; ni < 2u; ++ni) {
            const u32 t_base = (ni * 4u + wx) * 8u;
            if (t_base < m) {
                const u32 t = t_base + group;
                float tg[4] = {};
                float tu[4] = {};
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 8u) {
                    const u32 ag[4] = {
                        sh_g[r0][ks + t4], sh_g[r1][ks + t4],
                        sh_g[r0][ks + t4 + 4u], sh_g[r1][ks + t4 + 4u]
                    };
                    const u32 au[4] = {
                        sh_u[r0][ks + t4], sh_u[r1][ks + t4],
                        sh_u[r0][ks + t4 + 4u], sh_u[r1][ks + t4 + 4u]
                    };
                    const float b0 = sh_b[t][ks + t4];
                    const float b1 = sh_b[t][ks + t4 + 4u];
                    const u32 bhi[2] = {cvt_tf32(b0), cvt_tf32(b1)};
                    const u32 blo[2] = {
                        cvt_tf32(b0 - bits_to_float(bhi[0])),
                        cvt_tf32(b1 - bits_to_float(bhi[1]))
                    };
                    mma_tf32_m16n8k8(tg, ag, bhi);
                    mma_tf32_m16n8k8(tg, ag, blo);
                    mma_tf32_m16n8k8(tu, au, bhi);
                    mma_tf32_m16n8k8(tu, au, blo);
                }
                g_acc[ni][0] += tg[0] * sg0;
                g_acc[ni][1] += tg[1] * sg0;
                g_acc[ni][2] += tg[2] * sg1;
                g_acc[ni][3] += tg[3] * sg1;
                u_acc[ni][0] += tu[0] * su0;
                u_acc[ni][1] += tu[1] * su0;
                u_acc[ni][2] += tu[2] * su1;
                u_acc[ni][3] += tu[3] * su1;
            }
        }
        barrier();
    }

    const u32 gr0 = row_base + r0;
    const u32 gr1 = row_base + r1;
    #pragma unroll
    for (u32 ni = 0u; ni < 2u; ++ni) {
        const u32 t0 = (ni * 4u + wx) * 8u + t4 * 2u;
        const u32 t1 = t0 + 1u;
        if (gr0 < inner && t0 < m) {
            const float g = g_acc[ni][0];
            out[static_cast<u64>(off + t0) * inner + gr0] = (g / (1.0f + exponential(-g))) * u_acc[ni][0];
        }
        if (gr0 < inner && t1 < m) {
            const float g = g_acc[ni][1];
            out[static_cast<u64>(off + t1) * inner + gr0] = (g / (1.0f + exponential(-g))) * u_acc[ni][1];
        }
        if (gr1 < inner && t0 < m) {
            const float g = g_acc[ni][2];
            out[static_cast<u64>(off + t0) * inner + gr1] = (g / (1.0f + exponential(-g))) * u_acc[ni][2];
        }
        if (gr1 < inner && t1 < m) {
            const float g = g_acc[ni][3];
            out[static_cast<u64>(off + t1) * inner + gr1] = (g / (1.0f + exponential(-g))) * u_acc[ni][3];
        }
    }
}

// Grouped down projection TF32 Tensor-Core kernel (BM=64, BN=64, BK=32).
// Reads compact `act[(off + t) * inner]` and scatters to `out[route_map[off + t] * width]`.
// Grid: [ceil(width / 64), num_groups, 1], Block: [256, 1, 1].
KERNEL __attribute__((launch_bounds(256, 4))) void routed_expert_tc_down(
    const unsigned long long *down_ptrs,
    const u32 *group_meta,
    const u32 *route_map,
    const float *act, float *out,
    u32 inner, u32 width, u32 down_kind) {
    SHARED u32 sh_a[64][36];   // 9216 B (stride 36 -> 0 bank conflicts on MMA reads)
    SHARED float sh_b[64][36]; // 9216 B (full F32 -> 2-term 20-bit TF32 MMA on B)
    SHARED float sh_s[64];     //  256 B
    SHARED u32 sh_dst[64];     //  256 B
    SHARED u32 s_grid[512];    // 2048 B

    const u32 grp = block_y();
    const u32 off = group_meta[grp * 2u];
    const u32 m = group_meta[grp * 2u + 1u];
    if (m == 0u) return;

    const u32 row_base = block_x() * 64u;
    if (row_base >= width) return;

    const u32 tid = thread_x();
    if (tid < m) {
        sh_dst[tid] = route_map[off + tid];
    }
    if (down_kind == 18u) {
        s_grid[tid] = IQ3XXS_GRID[tid];
    } else if (down_kind == 21u) {
        s_grid[tid] = IQ3S_GRID[tid];
        s_grid[tid + 256u] = IQ3S_GRID[tid + 256u];
    }
    barrier();

    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wy = warp >> 1;      // 0..3 (16 rows each = 64 rows)
    const u32 wx = warp & 1u;      // 0..1 (interleaved 8-route strips -> 64 routes)
    const u32 group = lane >> 2;
    const u32 t4 = lane & 3u;

    const u32 ld_row = tid >> 2;   // 0..63
    const u32 ld_q = tid & 3u;     // 0..3 -> 8 elements
    const u32 gr = row_base + ld_row;
    const bool valid_row = gr < width;
    const bool valid_tok = ld_row < m;

    const u8 *d_mat = reinterpret_cast<const u8 *>(down_ptrs[grp]);
    float acc[4][4] = {};

    const u32 r0 = wy * 16u + group;
    const u32 r1 = r0 + 8u;

    for (u32 k0 = 0u; k0 < inner; k0 += 32u) {
        u32 *a_dst = sh_a[ld_row] + ld_q * 8u;
        float sc = 0.0f;
        if (valid_row) {
            sc = load_raw_gguf_tf32x8(d_mat, gr, inner, k0, ld_q, down_kind, s_grid, a_dst);
        } else {
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) a_dst[e] = 0u;
        }
        if (ld_q == 0u) sh_s[ld_row] = sc;

        float *b_dst = sh_b[ld_row] + ld_q * 8u;
        if (valid_tok) {
            const float *xp = act + static_cast<u64>(off + ld_row) * inner + k0 + ld_q * 8u;
            const F32x4 v0 = *reinterpret_cast<const F32x4 *>(xp);
            const F32x4 v1 = *reinterpret_cast<const F32x4 *>(xp + 4u);
            b_dst[0] = v0[0];
            b_dst[1] = v0[1];
            b_dst[2] = v0[2];
            b_dst[3] = v0[3];
            b_dst[4] = v1[0];
            b_dst[5] = v1[1];
            b_dst[6] = v1[2];
            b_dst[7] = v1[3];
        } else {
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) b_dst[e] = 0.0f;
        }
        barrier();

        const float s0 = sh_s[r0], s1 = sh_s[r1];
        #pragma unroll
        for (u32 ni = 0u; ni < 4u; ++ni) {
            const u32 t_base = (ni * 2u + wx) * 8u;
            if (t_base < m) {
                const u32 t = t_base + group;
                float tmp[4] = {};
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 8u) {
                    const u32 a_frag[4] = {
                        sh_a[r0][ks + t4], sh_a[r1][ks + t4],
                        sh_a[r0][ks + t4 + 4u], sh_a[r1][ks + t4 + 4u]
                    };
                    const float b0 = sh_b[t][ks + t4];
                    const float b1 = sh_b[t][ks + t4 + 4u];
                    const u32 bhi[2] = {cvt_tf32(b0), cvt_tf32(b1)};
                    const u32 blo[2] = {
                        cvt_tf32(b0 - bits_to_float(bhi[0])),
                        cvt_tf32(b1 - bits_to_float(bhi[1]))
                    };
                    mma_tf32_m16n8k8(tmp, a_frag, bhi);
                    mma_tf32_m16n8k8(tmp, a_frag, blo);
                }
                acc[ni][0] += tmp[0] * s0;
                acc[ni][1] += tmp[1] * s0;
                acc[ni][2] += tmp[2] * s1;
                acc[ni][3] += tmp[3] * s1;
            }
        }
        barrier();
    }

    const u32 gr0 = row_base + r0;
    const u32 gr1 = row_base + r1;
    #pragma unroll
    for (u32 ni = 0u; ni < 4u; ++ni) {
        const u32 t0 = (ni * 2u + wx) * 8u + t4 * 2u;
        const u32 t1 = t0 + 1u;
        if (t0 < m) {
            const u32 dst0 = sh_dst[t0];
            if (gr0 < width) out[static_cast<u64>(dst0) * width + gr0] = acc[ni][0];
            if (gr1 < width) out[static_cast<u64>(dst0) * width + gr1] = acc[ni][2];
        }
        if (t1 < m) {
            const u32 dst1 = sh_dst[t1];
            if (gr0 < width) out[static_cast<u64>(dst1) * width + gr0] = acc[ni][1];
            if (gr1 < width) out[static_cast<u64>(dst1) * width + gr1] = acc[ni][3];
        }
    }
}
