// Chunkwise WY Parallel Gated DeltaNet (chunk C = 32, kd = vd = 128) using F16
// Tensor-Core MMA (mma.sync.m16n8k16.f32.f16) with F32 recurrent state S.
// Reduces 512 serial token steps to 16 Tensor-Core chunk steps (32x fewer serial
// iterations) while preserving the exact algebraic Gated DeltaNet recurrence!
#pragma once
#include "common/common.cuh"

// Kernel 1: Parallel per-(chunk, head) WY preparation.
// Computes cumulative log-decay G, lower-triangular T = (I + A)^-1,
// W = T * diag(beta * exp(G)) * K, U_tilde = T * diag(beta) * V, and
// P_intra = tril((Q @ K^T) * exp(G_i - G_j)).
// Grid: [ceil(count/32) * num_v_heads, 1, 1], Block: 128 (4 warps).
KERNEL void deltanet_wy_prep(const float *qkv,
                                    const float *beta_buf, const float *alpha_buf,
                                    const float *ssm_a, const float *dt_bias,
                                    u16 *w_out, u16 *u_out, u16 *p_out, float *g_out,
                                    u32 count, u32 num_k_heads, u32 num_v_heads,
                                    u32 conv_dim, u32 beta_stride, u32 beta_offset,
                                    u32 alpha_stride, u32 alpha_offset, u32 cyclic_k,
                                    const u32 *offsets, const u32 *lens) {
    static constexpr u32 SD = 136;             // 128 + 8 u16 pad (bank-conflict-free)
    SHARED u16 sh_kv[32][SD];                  // 8704 B (K, then V)
    SHARED u16 sh_q[32][SD];                   // 8704 B (Q)
    SHARED float sh_a[32][32];                 // 4096 B (A, then T in F32)
    SHARED u16 sh_t[32][36];                   // 2304 B (scaled T in F16)
    SHARED float sh_beta[32];
    SHARED float sh_g[32];

    const u32 b_lane = block_y();
    const u32 tok_off = offsets ? offsets[b_lane] : 0u;
    const u32 lane_len = lens ? lens[b_lane] : count;
    const u32 ch_local = block_x();
    const u32 c = ch_local / num_v_heads;
    const u32 vh = ch_local % num_v_heads;
    const u32 t0 = c * 32;
    if (t0 >= lane_len) return;
    const u32 clen = (lane_len - t0) < 32 ? (lane_len - t0) : 32;
    const u32 ch_idx = b_lane * (((count + 31) / 32) * num_v_heads) + ch_local;
    qkv += static_cast<u64>(tok_off) * conv_dim;
    beta_buf += static_cast<u64>(tok_off) * beta_stride;
    alpha_buf += static_cast<u64>(tok_off) * alpha_stride;
    const u32 kh = cyclic_k != 0 ? (vh % num_k_heads) : (vh / (num_v_heads / num_k_heads));
    const u32 key_dim = num_k_heads * 128;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 wy = warp >> 1;                  // 0..1
    const u32 wx = warp & 1;                   // 0..1
    const u32 group = lane >> 2;               // 0..7
    const u32 part = lane & 3;                 // 0..3

    // 1. Load beta and log-decay gamma, compute cumulative G[0..31].
    if (tid < 32) {
        if (tid < clen) {
            const u32 t = t0 + tid;
            const float b_raw = beta_buf[static_cast<u64>(t) * beta_stride + beta_offset + vh];
            const float a_raw = alpha_buf[static_cast<u64>(t) * alpha_stride + alpha_offset + vh];
            sh_beta[tid] = sigmoid(b_raw);
            sh_g[tid] = ssm_a[vh] * softplus_f32(a_raw + dt_bias[vh]);
        } else {
            sh_beta[tid] = 0.0f;
            sh_g[tid] = 0.0f;
        }
    }
    barrier();
    if (tid == 0) {
        float run = 0.0f;
        for (u32 i = 0; i < 32; ++i) {
            run += sh_g[i];
            sh_g[i] = run;
        }
    }
    // Load K and Q [32 x 128] into shared memory as F16 in parallel!
    for (u32 idx = tid; idx < 32 * 128; idx += 128) {
        const u32 r = idx >> 7;
        const u32 d = idx & 127;
        if (r < clen) {
            const float *row = qkv + static_cast<u64>(t0 + r) * conv_dim;
            sh_q[r][d]  = f32_to_f16(row[kh * 128 + d]);
            sh_kv[r][d] = f32_to_f16(row[key_dim + kh * 128 + d]);
        } else {
            sh_q[r][d] = 0;
            sh_kv[r][d] = 0;
        }
    }
    barrier();
    if (tid < 32) g_out[static_cast<u64>(ch_idx) * 32 + tid] = sh_g[tid];

    // 2. Compute strictly lower-triangular A = tril_strict(beta_i * exp(G_i - G_j) * (K @ K^T))
    //    AND P_intra = tril(exp(G_i - G_j) * (Q @ K^T)) using Tensor Cores!
    const u32 r0 = wy * 16 + group;
    const u32 r1 = r0 + 8;
    float kk[2][4] = {};
    float qk[2][4] = {};
    for (u32 k0 = 0; k0 < 128; k0 += 16) {
        const u32 ak[4] = {
            *reinterpret_cast<const u32 *>(&sh_kv[r0][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_kv[r1][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_kv[r0][k0 + part * 2 + 8]),
            *reinterpret_cast<const u32 *>(&sh_kv[r1][k0 + part * 2 + 8])
        };
        const u32 aq[4] = {
            *reinterpret_cast<const u32 *>(&sh_q[r0][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_q[r1][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_q[r0][k0 + part * 2 + 8]),
            *reinterpret_cast<const u32 *>(&sh_q[r1][k0 + part * 2 + 8])
        };
        #pragma unroll
        for (u32 ni = 0; ni < 2; ++ni) {
            const u32 col_n = wx * 16 + ni * 8 + group;
            const u32 bk[2] = {
                *reinterpret_cast<const u32 *>(&sh_kv[col_n][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_kv[col_n][k0 + part * 2 + 8])
            };
            mma_f16_m16n8k16(kk[ni], ak, bk);
            mma_f16_m16n8k16(qk[ni], aq, bk);
        }
    }
    u16 *p_dst = p_out + static_cast<u64>(ch_idx) * 1024;
    #pragma unroll
    for (u32 ni = 0; ni < 2; ++ni) {
        const u32 c0 = wx * 16 + ni * 8 + part * 2;
        const u32 c1 = c0 + 1;
        auto store_pair = [&](u32 row, u32 col, float kk_val, float qk_val) {
            const bool strict_lt = (col < row) && (row < clen);
            const bool le = (col <= row) && (row < clen);
            const float dec = le ? exponential(sh_g[row] - sh_g[col]) : 0.0f;
            sh_a[row][col] = strict_lt ? (sh_beta[row] * dec * kk_val) : 0.0f;
            p_dst[row * 32 + col] = le ? f32_to_f16(dec * qk_val) : 0;
        };
        store_pair(r0, c0, kk[ni][0], qk[ni][0]);
        store_pair(r0, c1, kk[ni][1], qk[ni][1]);
        store_pair(r1, c0, kk[ni][2], qk[ni][2]);
        store_pair(r1, c1, kk[ni][3], qk[ni][3]);
    }
    barrier();

    // 3. Invert T = (I + A)^-1 in warp 0 (32 columns in parallel, 0 barriers, 0 local spill!).
    // Reuse sh_q (no longer needed after step 2) as float sh_inv[32][33] (4224 B < 8704 B).
    if (warp == 0) {
        float (*sh_inv)[33] = reinterpret_cast<float (*)[33]>(sh_q);
        const u32 s = lane;
        #pragma unroll
        for (u32 i = 0; i < 32; ++i) sh_inv[i][s] = (i == s) ? 1.0f : 0.0f;
        for (u32 i = s + 1; i < clen; ++i) {
            float sum = 0.0f;
            for (u32 j = s; j < i; ++j) sum += sh_a[i][j] * sh_inv[j][s];
            sh_inv[i][s] = -sum;
        }
        const float b_s = sh_beta[s];
        const float bg_s = b_s * exponential(sh_g[s]);
        for (u32 i = 0; i < 32; ++i) {
            const float tv = sh_inv[i][s];
            sh_a[i][s] = tv * b_s;               // save T * diag(beta) for U_tilde
            sh_t[i][s] = f32_to_f16(tv * bg_s);  // T * diag(beta * exp(G)) for W
        }
    }
    barrier();

    // 4. W[32 x 128] = sh_t @ K[32 x 128], written to w_out.
    u16 *w_dst = w_out + static_cast<u64>(ch_idx) * 4096;
    const u32 d_base = wx * 64;
    float w_acc[8][4] = {};
    #pragma unroll
    for (u32 ks = 0; ks < 2; ++ks) {
        const u32 k0 = ks * 16;
        const u32 at[4] = {
            *reinterpret_cast<const u32 *>(&sh_t[r0][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_t[r1][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_t[r0][k0 + part * 2 + 8]),
            *reinterpret_cast<const u32 *>(&sh_t[r1][k0 + part * 2 + 8])
        };
        #pragma unroll
        for (u32 ni = 0; ni < 8; ++ni) {
            const u32 col = d_base + ni * 8 + group;
            const u32 bk[2] = {
                static_cast<u32>(sh_kv[k0 + part * 2][col])
                    | (static_cast<u32>(sh_kv[k0 + part * 2 + 1][col]) << 16),
                static_cast<u32>(sh_kv[k0 + part * 2 + 8][col])
                    | (static_cast<u32>(sh_kv[k0 + part * 2 + 9][col]) << 16)
            };
            mma_f16_m16n8k16(w_acc[ni], at, bk);
        }
    }
    #pragma unroll
    for (u32 ni = 0; ni < 8; ++ni) {
        const u32 d0 = d_base + ni * 8 + part * 2;
        w_dst[r0 * 128 + d0]     = f32_to_f16(w_acc[ni][0]);
        w_dst[r0 * 128 + d0 + 1] = f32_to_f16(w_acc[ni][1]);
        w_dst[r1 * 128 + d0]     = f32_to_f16(w_acc[ni][2]);
        w_dst[r1 * 128 + d0 + 1] = f32_to_f16(w_acc[ni][3]);
    }
    barrier();

    // 5. Load V[32 x 128] into sh_kv and sh_t = f16(T * diag(beta)), then U_tilde = sh_t @ V!
    for (u32 idx = tid; idx < 32 * 128; idx += 128) {
        const u32 r = idx >> 7;
        const u32 d = idx & 127;
        if (r < clen) {
            const float *row = qkv + static_cast<u64>(t0 + r) * conv_dim;
            sh_kv[r][d] = f32_to_f16(row[2 * key_dim + vh * 128 + d]);
        } else {
            sh_kv[r][d] = 0;
        }
    }
    for (u32 idx = tid; idx < 32 * 32; idx += 128) {
        const u32 i = idx >> 5;
        const u32 s = idx & 31;
        sh_t[i][s] = f32_to_f16(sh_a[i][s]);
    }
    barrier();

    u16 *u_dst = u_out + static_cast<u64>(ch_idx) * 4096;
    float u_acc[8][4] = {};
    #pragma unroll
    for (u32 ks = 0; ks < 2; ++ks) {
        const u32 k0 = ks * 16;
        const u32 at[4] = {
            *reinterpret_cast<const u32 *>(&sh_t[r0][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_t[r1][k0 + part * 2]),
            *reinterpret_cast<const u32 *>(&sh_t[r0][k0 + part * 2 + 8]),
            *reinterpret_cast<const u32 *>(&sh_t[r1][k0 + part * 2 + 8])
        };
        #pragma unroll
        for (u32 ni = 0; ni < 8; ++ni) {
            const u32 col = d_base + ni * 8 + group;
            const u32 bv[2] = {
                static_cast<u32>(sh_kv[k0 + part * 2][col])
                    | (static_cast<u32>(sh_kv[k0 + part * 2 + 1][col]) << 16),
                static_cast<u32>(sh_kv[k0 + part * 2 + 8][col])
                    | (static_cast<u32>(sh_kv[k0 + part * 2 + 9][col]) << 16)
            };
            mma_f16_m16n8k16(u_acc[ni], at, bv);
        }
    }
    #pragma unroll
    for (u32 ni = 0; ni < 8; ++ni) {
        const u32 d0 = d_base + ni * 8 + part * 2;
        u_dst[r0 * 128 + d0]     = f32_to_f16(u_acc[ni][0]);
        u_dst[r0 * 128 + d0 + 1] = f32_to_f16(u_acc[ni][1]);
        u_dst[r1 * 128 + d0]     = f32_to_f16(u_acc[ni][2]);
        u_dst[r1 * 128 + d0 + 1] = f32_to_f16(u_acc[ni][3]);
    }
}

// Kernel 2: Inter-chunk Tensor-Core recurrence over 32-token chunks.
// 256 CTAs (grid = [num_v_heads, 8, 1]) each own 16 columns of state S[128 x 16]
// in F32 shared memory (~24 KB total -> 4 CTAs/SM!), running 16 chunk steps for pp512!
// Grid: [num_v_heads, 8, 1], Block: 128 (4 warps).
KERNEL void deltanet_wy_recur(u16 *state, const float *qkv,
                                     const u16 *w_in, const u16 *u_in,
                                     const u16 *p_in, const float *g_in,
                                     float *out, u32 count, u32 num_k_heads,
                                     u32 num_v_heads, u32 conv_dim, u32 cyclic_k,
                                     const unsigned long long *state_ptrs,
                                     const u32 *offsets, const u32 *lens) {
    static constexpr u32 S20 = 20;
    static constexpr u32 S36 = 36;
    static constexpr u32 S136 = 136;
    SHARED float sh_s[128][16];                // 8192 B F32 recurrent state
    SHARED u16 sh_s16[128][S20];               // 5120 B F16 copy of state
    SHARED u16 sh_buf[4608];                   // 9216 B: W[32][136], Q[32][136], K_T[128][36]
    SHARED u16 sh_uc[32][S20];                 // 1280 B U_corr[32 x 16]
    SHARED u16 sh_p[32][S36];                  // 2304 B P_intra[32 x 32]
    SHARED float sh_g[32];                     // 128 B

    const u32 vh = block_x();
    const u32 j_base = block_y() * 16;
    const u32 b_lane = block_z();
    const u32 tok_off = offsets ? offsets[b_lane] : 0u;
    const u32 lane_len = lens ? lens[b_lane] : count;
    const u64 lane_ch_base = static_cast<u64>(b_lane) * ((count + 31) / 32) * num_v_heads;
    const u32 kh = cyclic_k != 0 ? (vh % num_k_heads) : (vh / (num_v_heads / num_k_heads));
    const u32 key_dim = num_k_heads * 128;
    const u32 value_dim = num_v_heads * 128;
    const u32 num_chunks = (lane_len + 31) / 32;
    qkv += static_cast<u64>(tok_off) * conv_dim;
    out += static_cast<u64>(tok_off) * value_dim;

    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 wy = warp >> 1;                  // 0..1 -> 16 rows
    const u32 wx = warp & 1;                   // 0..1 -> 8 cols (1 MMA tile!)
    const u32 group = lane >> 2;
    const u32 part = lane & 3;
    const u32 r0 = wy * 16 + group;
    const u32 r1 = r0 + 8;

    u16 *lane_state = state_ptrs ? reinterpret_cast<u16 *>(state_ptrs[b_lane]) : state;
    u16 *s_mat = lane_state + static_cast<u64>(vh) * 128 * 128;
    for (u32 idx = tid; idx < 128 * 16; idx += 128) {
        const u32 i = idx >> 4;
        const u32 c = idx & 15;
        const u16 h = s_mat[i * 128 + j_base + c];
        sh_s[i][c] = half_value(h);
        sh_s16[i][c] = h;
    }
    barrier();

    for (u32 ch = 0; ch < num_chunks; ++ch) {
        const u32 t0 = ch * 32;
        const u32 clen = (lane_len - t0) < 32 ? (lane_len - t0) : 32;
        const u64 ch_idx = lane_ch_base + static_cast<u64>(ch) * num_v_heads + vh;

        // A. Load G[32] and W[32 x 128] (128-bit vectorized) -> U_corr = U_tilde - W @ S.
        if (tid < 32) sh_g[tid] = g_in[ch_idx * 32 + tid];
        const u16 *w_src = w_in + ch_idx * 4096;
        for (u32 idx = tid; idx < 32 * 16; idx += 128) {
            const u32 r = idx >> 4;
            const u32 v = idx & 15;
            u32 tmp[4];
            int8_load4(reinterpret_cast<const u8 *>(w_src + r * 128 + v * 8), tmp);
            u32 *dst = reinterpret_cast<u32 *>(&sh_buf[r * S136 + v * 8]);
            dst[0] = tmp[0]; dst[1] = tmp[1]; dst[2] = tmp[2]; dst[3] = tmp[3];
        }
        barrier();

        float ws[4] = {};
        const u32 col = wx * 8 + group;
        for (u32 k0 = 0; k0 < 128; k0 += 16) {
            const u32 aw[4] = {
                *reinterpret_cast<const u32 *>(&sh_buf[r0 * S136 + k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_buf[r1 * S136 + k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_buf[r0 * S136 + k0 + part * 2 + 8]),
                *reinterpret_cast<const u32 *>(&sh_buf[r1 * S136 + k0 + part * 2 + 8])
            };
            const u32 bs[2] = {
                static_cast<u32>(sh_s16[k0 + part * 2][col])
                    | (static_cast<u32>(sh_s16[k0 + part * 2 + 1][col]) << 16),
                static_cast<u32>(sh_s16[k0 + part * 2 + 8][col])
                    | (static_cast<u32>(sh_s16[k0 + part * 2 + 9][col]) << 16)
            };
            mma_f16_m16n8k16(ws, aw, bs);
        }
        const u16 *u_src = u_in + ch_idx * 4096;
        const u32 c0 = wx * 8 + part * 2;
        const u32 c1 = c0 + 1;
        sh_uc[r0][c0] = r0 < clen ? f32_to_f16(half_value(u_src[r0 * 128 + j_base + c0]) - ws[0]) : 0;
        sh_uc[r0][c1] = r0 < clen ? f32_to_f16(half_value(u_src[r0 * 128 + j_base + c1]) - ws[1]) : 0;
        sh_uc[r1][c0] = r1 < clen ? f32_to_f16(half_value(u_src[r1 * 128 + j_base + c0]) - ws[2]) : 0;
        sh_uc[r1][c1] = r1 < clen ? f32_to_f16(half_value(u_src[r1 * 128 + j_base + c1]) - ws[3]) : 0;
        barrier();

        // B. Load Q[32 x 128] (F32x4) and P_intra into sh_p -> Y = exp(G)*Q@S + P@U_corr.
        for (u32 idx = tid; idx < 32 * 32; idx += 128) {
            const u32 r = idx >> 5;
            const u32 q4 = idx & 31;
            if (r < clen) {
                const float *qp = qkv + static_cast<u64>(t0 + r) * conv_dim + kh * 128 + q4 * 4;
                const F32x4 v = *reinterpret_cast<const F32x4 *>(qp);
                sh_buf[r * S136 + q4 * 4 + 0] = f32_to_f16(v[0]);
                sh_buf[r * S136 + q4 * 4 + 1] = f32_to_f16(v[1]);
                sh_buf[r * S136 + q4 * 4 + 2] = f32_to_f16(v[2]);
                sh_buf[r * S136 + q4 * 4 + 3] = f32_to_f16(v[3]);
            } else {
                reinterpret_cast<u64 *>(&sh_buf[r * S136 + q4 * 4])[0] = 0;
            }
        }
        const u16 *p_src = p_in + ch_idx * 1024;
        for (u32 idx = tid; idx < 32 * 16; idx += 128) {
            const u32 r = idx >> 4;
            const u32 p = idx & 15;
            reinterpret_cast<u32 *>(sh_p[r])[p] =
                reinterpret_cast<const u32 *>(p_src + r * 32)[p];
        }
        barrier();

        float y[4] = {};
        for (u32 k0 = 0; k0 < 128; k0 += 16) {
            const u32 aq[4] = {
                *reinterpret_cast<const u32 *>(&sh_buf[r0 * S136 + k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_buf[r1 * S136 + k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_buf[r0 * S136 + k0 + part * 2 + 8]),
                *reinterpret_cast<const u32 *>(&sh_buf[r1 * S136 + k0 + part * 2 + 8])
            };
            const u32 bs[2] = {
                static_cast<u32>(sh_s16[k0 + part * 2][col])
                    | (static_cast<u32>(sh_s16[k0 + part * 2 + 1][col]) << 16),
                static_cast<u32>(sh_s16[k0 + part * 2 + 8][col])
                    | (static_cast<u32>(sh_s16[k0 + part * 2 + 9][col]) << 16)
            };
            mma_f16_m16n8k16(y, aq, bs);
        }
        const float eg0 = r0 < clen ? exponential(sh_g[r0]) : 0.0f;
        const float eg1 = r1 < clen ? exponential(sh_g[r1]) : 0.0f;
        y[0] *= eg0; y[1] *= eg0;
        y[2] *= eg1; y[3] *= eg1;
        #pragma unroll
        for (u32 ks = 0; ks < 2; ++ks) {
            const u32 k0 = ks * 16;
            const u32 ap[4] = {
                *reinterpret_cast<const u32 *>(&sh_p[r0][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_p[r1][k0 + part * 2]),
                *reinterpret_cast<const u32 *>(&sh_p[r0][k0 + part * 2 + 8]),
                *reinterpret_cast<const u32 *>(&sh_p[r1][k0 + part * 2 + 8])
            };
            const u32 bu[2] = {
                static_cast<u32>(sh_uc[k0 + part * 2][col])
                    | (static_cast<u32>(sh_uc[k0 + part * 2 + 1][col]) << 16),
                static_cast<u32>(sh_uc[k0 + part * 2 + 8][col])
                    | (static_cast<u32>(sh_uc[k0 + part * 2 + 9][col]) << 16)
            };
            mma_f16_m16n8k16(y, ap, bu);
        }
        if (r0 < clen) {
            const u64 o0 = static_cast<u64>(t0 + r0) * value_dim + vh * 128 + j_base;
            out[o0 + c0] = y[0];
            out[o0 + c1] = y[1];
        }
        if (r1 < clen) {
            const u64 o1 = static_cast<u64>(t0 + r1) * value_dim + vh * 128 + j_base;
            out[o1 + c0] = y[2];
            out[o1 + c1] = y[3];
        }
        barrier();

        // C. Load K_scaled^T[128 x 32] (F32x4) into sh_buf (stride 36) -> update S in F32!
        const float g_last = sh_g[clen - 1];
        const float chunk_decay = exponential(g_last);
        for (u32 idx = tid; idx < 32 * 32; idx += 128) {
            const u32 r = idx >> 5;
            const u32 q4 = idx & 31;
            const u32 d0 = q4 * 4;
            if (r < clen) {
                const float dec = exponential(g_last - sh_g[r]);
                const float *kp = qkv + static_cast<u64>(t0 + r) * conv_dim + key_dim + kh * 128 + d0;
                const F32x4 v = *reinterpret_cast<const F32x4 *>(kp);
                sh_buf[(d0 + 0) * S36 + r] = f32_to_f16(v[0] * dec);
                sh_buf[(d0 + 1) * S36 + r] = f32_to_f16(v[1] * dec);
                sh_buf[(d0 + 2) * S36 + r] = f32_to_f16(v[2] * dec);
                sh_buf[(d0 + 3) * S36 + r] = f32_to_f16(v[3] * dec);
            } else {
                sh_buf[(d0 + 0) * S36 + r] = 0;
                sh_buf[(d0 + 1) * S36 + r] = 0;
                sh_buf[(d0 + 2) * S36 + r] = 0;
                sh_buf[(d0 + 3) * S36 + r] = 0;
            }
        }
        barrier();

        const u32 sr_base = warp * 32;
        #pragma unroll
        for (u32 mi = 0; mi < 2; ++mi) {
            const u32 sr0 = sr_base + mi * 16 + group;
            const u32 sr1 = sr0 + 8;
            float ds[2][4] = {};
            #pragma unroll
            for (u32 ks = 0; ks < 2; ++ks) {
                const u32 k0 = ks * 16;
                const u32 akt[4] = {
                    *reinterpret_cast<const u32 *>(&sh_buf[sr0 * S36 + k0 + part * 2]),
                    *reinterpret_cast<const u32 *>(&sh_buf[sr1 * S36 + k0 + part * 2]),
                    *reinterpret_cast<const u32 *>(&sh_buf[sr0 * S36 + k0 + part * 2 + 8]),
                    *reinterpret_cast<const u32 *>(&sh_buf[sr1 * S36 + k0 + part * 2 + 8])
                };
                #pragma unroll
                for (u32 ni = 0; ni < 2; ++ni) {
                    const u32 col_s = ni * 8 + group;
                    const u32 bu[2] = {
                        static_cast<u32>(sh_uc[k0 + part * 2][col_s])
                            | (static_cast<u32>(sh_uc[k0 + part * 2 + 1][col_s]) << 16),
                        static_cast<u32>(sh_uc[k0 + part * 2 + 8][col_s])
                            | (static_cast<u32>(sh_uc[k0 + part * 2 + 9][col_s]) << 16)
                    };
                    mma_f16_m16n8k16(ds[ni], akt, bu);
                }
            }
            #pragma unroll
            for (u32 ni = 0; ni < 2; ++ni) {
                const u32 sc0 = ni * 8 + part * 2;
                const u32 sc1 = sc0 + 1;
                const float n00 = sh_s[sr0][sc0] * chunk_decay + ds[ni][0];
                const float n01 = sh_s[sr0][sc1] * chunk_decay + ds[ni][1];
                const float n10 = sh_s[sr1][sc0] * chunk_decay + ds[ni][2];
                const float n11 = sh_s[sr1][sc1] * chunk_decay + ds[ni][3];
                sh_s[sr0][sc0] = n00; sh_s16[sr0][sc0] = f32_to_f16(n00);
                sh_s[sr0][sc1] = n01; sh_s16[sr0][sc1] = f32_to_f16(n01);
                sh_s[sr1][sc0] = n10; sh_s16[sr1][sc0] = f32_to_f16(n10);
                sh_s[sr1][sc1] = n11; sh_s16[sr1][sc1] = f32_to_f16(n11);
            }
        }
        barrier();
    }

    for (u32 idx = tid; idx < 128 * 16; idx += 128) {
        const u32 i = idx >> 4;
        const u32 c = idx & 15;
        s_mat[i * 128 + j_base + c] = f32_to_f16(sh_s[i][c]);
    }
}
