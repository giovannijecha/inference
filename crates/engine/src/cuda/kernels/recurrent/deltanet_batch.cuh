// Batched 1-token Gated DeltaNet decode and arbitrary-position RoPE for
// continuous batching across C independent sequences in one kernel launch.
#pragma once
#include "common/common.cuh"

// Compute RoPE (sin, cos) pairs for `count` arbitrary sequence positions.
// Grid: [count, 1, 1], Block: [min(256, pairs), 1, 1].
KERNEL void batch_rotations(const float *freqs, const u32 *positions,
                            float *dst, u32 pairs, u32 count) {
    const u32 t = block_x();
    if (t >= count) return;
    const float pos = static_cast<float>(positions[t]);
    float *out = dst + static_cast<unsigned long long>(t) * (pairs * 2);
    for (u32 i = thread_x(); i < pairs; i += block_size()) {
        const float angle = pos * freqs[i];
        rotation_pair(angle, out + i * 2);
    }
}

// Batched depthwise conv1d + SiLU (conv_k == 4) for `batch` independent decode
// tokens, each updating its own `[conv_dim, 3]` state buffer via pointer table.
// Grid: [ceil(conv_dim / 256), batch, 1], Block: [256, 1, 1].
KERNEL void conv1d_silu_decode_batch(const unsigned long long *conv_state_ptrs,
                                     const float *qkv_in, const float *conv_w,
                                     float *qkv_out, u32 batch, u32 conv_dim,
                                     u32 in_stride) {
    const u32 c = block_x() * block_size() + thread_x();
    const u32 b = block_y();
    if (c >= conv_dim || b >= batch) return;
    float *state = reinterpret_cast<float *>(conv_state_ptrs[b]);
    float *st = state + static_cast<unsigned long long>(c) * 3;
    const float *wt = conv_w + static_cast<unsigned long long>(c) * 4;
    const float x = qkv_in[static_cast<unsigned long long>(b) * in_stride + c];
    const float h0 = st[0], h1 = st[1], h2 = st[2];
    const float acc = h0 * wt[0] + h1 * wt[1] + h2 * wt[2] + x * wt[3];
    st[0] = h1;
    st[1] = h2;
    st[2] = x;
    qkv_out[static_cast<unsigned long long>(b) * conv_dim + c] = acc * sigmoid(acc);
}

// Batched depthwise conv1d + SiLU (conv_k == 4) for `batch` variable-length
// prefill slices in one launch (updates conv_state in place, zero commit kernel).
// Grid: [ceil(conv_dim / 256), batch, 1], Block: [256, 1, 1].
KERNEL void conv1d_silu_prefill_batch(const unsigned long long *conv_state_ptrs,
                                      const float *qkv_in, const float *conv_w,
                                      float *qkv_out, const u32 *offsets,
                                      const u32 *lens, u32 batch, u32 conv_dim,
                                      u32 in_stride) {
    const u32 c = block_x() * block_size() + thread_x();
    const u32 b = block_y();
    if (c >= conv_dim || b >= batch) return;
    const u32 off = offsets[b];
    const u32 len = lens[b];
    float *st = reinterpret_cast<float *>(conv_state_ptrs[b]) + static_cast<u64>(c) * 3;
    const float *wt = conv_w + static_cast<u64>(c) * 4;
    const float w0 = wt[0], w1 = wt[1], w2 = wt[2], w3 = wt[3];
    float h0 = st[0], h1 = st[1], h2 = st[2];
    for (u32 t = 0; t < len; ++t) {
        const float x = qkv_in[static_cast<u64>(off + t) * in_stride + c];
        const float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        h0 = h1; h1 = h2; h2 = x;
        qkv_out[static_cast<u64>(off + t) * conv_dim + c] = acc * sigmoid(acc);
    }
    st[0] = h0; st[1] = h1; st[2] = h2;
}

// Batched 1-token Gated DeltaNet recurrence + gated RMSNorm across `batch`
// independent sequences (`kd == vd <= 128`).
// When launched with Block=512 on `kd == 128 && vd == 128`, keeps all 16,384
// state elements register-resident across 4 row quarters (1 read + 1 write of
// `s_mat`, zero second VRAM pass, fused gated RMSNorm).
// Grid: [num_v_heads, batch, 1], Block: [512 or 128, 1, 1].
KERNEL void deltanet_decode_batch(const unsigned long long *state_ptrs,
                                  const float *qkv, const float *z_buf,
                                  const float *beta_buf, const float *alpha_buf,
                                  const float *ssm_a, const float *dt_bias,
                                  const float *norm_w, float *out,
                                  u32 batch, u32 num_k_heads, u32 num_v_heads,
                                  u32 kd, u32 vd, u32 conv_dim,
                                  u32 z_stride, u32 z_offset,
                                  u32 beta_stride, u32 beta_offset,
                                  u32 alpha_stride, u32 alpha_offset,
                                  u32 cyclic_k, float eps, u32 state_f16) {
    SHARED float s_q[128];
    SHARED float s_k[128];
    SHARED float s_delta[128];
    SHARED float sh_red[16][128];
    SHARED float reduction[32];

    const u32 vh = block_x();
    const u32 b = block_y();
    if (b >= batch) return;
    const u32 tid = thread_x();
    const u32 kh = cyclic_k != 0 ? (vh % num_k_heads) : (vh / (num_v_heads / num_k_heads));
    const u32 key_dim = num_k_heads * kd;
    const u32 value_dim = num_v_heads * vd;
    const float q_scale = 1.0f / root(static_cast<float>(kd));
    const float *row = qkv + static_cast<unsigned long long>(b) * conv_dim;
    const float b_raw = beta_buf[static_cast<unsigned long long>(b) * beta_stride + beta_offset + vh];
    const float a_raw = alpha_buf[static_cast<unsigned long long>(b) * alpha_stride + alpha_offset + vh];
    const float beta = sigmoid(b_raw);
    const float decay = exponential(ssm_a[vh] * softplus_f32(a_raw + dt_bias[vh]));
    const unsigned long long head_off = static_cast<unsigned long long>(vh) * kd * vd;

    if (block_size() == 512 && kd == 128 && vd == 128) {
        const u32 quarter = tid >> 7;
        const u32 j = tid & 127;
        const u32 warp = tid >> 5;
        const u32 lane = tid & 31;
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (quarter == 0) {
            q_raw = row[kh * 128 + j];
            k_raw = row[key_dim + kh * 128 + j];
            const float qw = warp_sum(q_raw * q_raw);
            const float kw = warp_sum(k_raw * k_raw);
            if (lane == 0) {
                reduction[warp] = qw;
                reduction[4 + warp] = kw;
            }
        }
        barrier();
        if (quarter == 0) {
            const float q_sq = reduction[0] + reduction[1] + reduction[2] + reduction[3];
            const float k_sq = reduction[4] + reduction[5] + reduction[6] + reduction[7];
            s_q[j] = q_raw * (1.0f / root(q_sq + eps)) * q_scale;
            s_k[j] = k_raw * (1.0f / root(k_sq + eps));
        }
        barrier();

        if (state_f16 != 0) {
            // 16 warps x 8 rows x 4 F16 columns via 64-bit coalesced loads/stores
            // (256 B/warp/row, 4x fewer memory ops, same 32-float register footprint).
            u16 *s_mat16 = reinterpret_cast<u16 *>(state_ptrs[b]) + head_off;
            const u32 i0 = warp * 8;
            const u32 j0 = lane * 4;
            float s_reg[8][4];
            float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
            #pragma unroll
            for (u32 r = 0; r < 8; ++r) {
                const unsigned long long p =
                    reinterpret_cast<const unsigned long long *>(s_mat16 + (i0 + r) * 128)[lane];
                const float sv0 = half_value(static_cast<u16>(p & 0xffffull)) * decay;
                const float sv1 = half_value(static_cast<u16>((p >> 16) & 0xffffull)) * decay;
                const float sv2 = half_value(static_cast<u16>((p >> 32) & 0xffffull)) * decay;
                const float sv3 = half_value(static_cast<u16>(p >> 48)) * decay;
                s_reg[r][0] = sv0; s_reg[r][1] = sv1; s_reg[r][2] = sv2; s_reg[r][3] = sv3;
                const float kr = s_k[i0 + r];
                kv0 = f32_madd(sv0, kr, kv0);
                kv1 = f32_madd(sv1, kr, kv1);
                kv2 = f32_madd(sv2, kr, kv2);
                kv3 = f32_madd(sv3, kr, kv3);
            }
            sh_red[warp][j0 + 0] = kv0;
            sh_red[warp][j0 + 1] = kv1;
            sh_red[warp][j0 + 2] = kv2;
            sh_red[warp][j0 + 3] = kv3;
            barrier();

            if (quarter == 0) {
                float kv = 0.0f;
                #pragma unroll
                for (u32 w = 0; w < 16; ++w) kv += sh_red[w][j];
                s_delta[j] = (row[2 * key_dim + vh * 128 + j] - kv) * beta;
            }
            barrier();

            const float d0 = s_delta[j0 + 0];
            const float d1 = s_delta[j0 + 1];
            const float d2 = s_delta[j0 + 2];
            const float d3 = s_delta[j0 + 3];
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            #pragma unroll
            for (u32 r = 0; r < 8; ++r) {
                const float kr = s_k[i0 + r];
                const float qr = s_q[i0 + r];
                const float sv0 = f32_madd(kr, d0, s_reg[r][0]);
                const float sv1 = f32_madd(kr, d1, s_reg[r][1]);
                const float sv2 = f32_madd(kr, d2, s_reg[r][2]);
                const float sv3 = f32_madd(kr, d3, s_reg[r][3]);
                const unsigned long long p =
                    static_cast<unsigned long long>(f32_to_f16(sv0))
                    | (static_cast<unsigned long long>(f32_to_f16(sv1)) << 16)
                    | (static_cast<unsigned long long>(f32_to_f16(sv2)) << 32)
                    | (static_cast<unsigned long long>(f32_to_f16(sv3)) << 48);
                reinterpret_cast<unsigned long long *>(s_mat16 + (i0 + r) * 128)[lane] = p;
                y0 = f32_madd(sv0, qr, y0);
                y1 = f32_madd(sv1, qr, y1);
                y2 = f32_madd(sv2, qr, y2);
                y3 = f32_madd(sv3, qr, y3);
            }
            sh_red[warp][j0 + 0] = y0;
            sh_red[warp][j0 + 1] = y1;
            sh_red[warp][j0 + 2] = y2;
            sh_red[warp][j0 + 3] = y3;
            barrier();

            float y_j = 0.0f;
            if (quarter == 0) {
                #pragma unroll
                for (u32 w = 0; w < 16; ++w) y_j += sh_red[w][j];
                const float yw = warp_sum(y_j * y_j);
                if (lane == 0) reduction[warp] = yw;
            }
            barrier();
            if (quarter == 0) {
                const float y_sq = reduction[0] + reduction[1] + reduction[2] + reduction[3];
                const float y_rms = 1.0f / root(y_sq / 128.0f + eps);
                const float z_j = z_buf[static_cast<unsigned long long>(b) * z_stride + z_offset + vh * 128 + j];
                out[static_cast<unsigned long long>(b) * value_dim + vh * 128 + j] =
                    y_j * y_rms * norm_w[j] * (z_j * sigmoid(z_j));
            }
            return;
        }

        const u32 i0 = quarter * 32;
        float s_reg[32];
        float kv_part = 0.0f;
        float *s_mat = reinterpret_cast<float *>(state_ptrs[b]) + head_off;
        #pragma unroll
        for (u32 r = 0; r < 32; ++r) {
            const float sv = s_mat[(i0 + r) * 128 + j] * decay;
            s_reg[r] = sv;
            kv_part = f32_madd(sv, s_k[i0 + r], kv_part);
        }
        sh_red[quarter][j] = kv_part;
        barrier();

        const float kv = sh_red[0][j] + sh_red[1][j] + sh_red[2][j] + sh_red[3][j];
        const float v_j = row[2 * key_dim + vh * 128 + j];
        const float delta = (v_j - kv) * beta;

        float y_part = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 32; ++r) {
            const float sv = f32_madd(s_k[i0 + r], delta, s_reg[r]);
            s_mat[(i0 + r) * 128 + j] = sv;
            y_part = f32_madd(sv, s_q[i0 + r], y_part);
        }
        sh_red[quarter][j] = y_part;
        barrier();

        float y_j = 0.0f;
        if (quarter == 0) {
            y_j = sh_red[0][j] + sh_red[1][j] + sh_red[2][j] + sh_red[3][j];
            const float yw = warp_sum(y_j * y_j);
            if (lane == 0) reduction[warp] = yw;
        }
        barrier();
        if (quarter == 0) {
            const float y_sq = reduction[0] + reduction[1] + reduction[2] + reduction[3];
            const float y_rms = 1.0f / root(y_sq / 128.0f + eps);
            const float z_j = z_buf[static_cast<unsigned long long>(b) * z_stride + z_offset + vh * 128 + j];
            out[static_cast<unsigned long long>(b) * value_dim + vh * 128 + j] =
                y_j * y_rms * norm_w[j] * (z_j * sigmoid(z_j));
        }
        return;
    }

    const u32 j = tid;
    const float q_raw = j < kd ? row[kh * kd + j] : 0.0f;
    const float k_raw = j < kd ? row[key_dim + kh * kd + j] : 0.0f;
    const float q_sq = reduce_sum(q_raw * q_raw, reduction);
    const float k_sq = reduce_sum(k_raw * k_raw, reduction);
    if (j < kd) {
        s_q[j] = q_raw * (1.0f / root(q_sq + eps)) * q_scale;
        s_k[j] = k_raw * (1.0f / root(k_sq + eps));
    }
    barrier();

    float y_j = 0.0f;
    if (j < vd) {
        const float v_j = row[2 * key_dim + vh * vd + j];
        if (state_f16 != 0) {
            u16 *s_mat16 = reinterpret_cast<u16 *>(state_ptrs[b]) + head_off;
            float kv_mem = 0.0f;
            for (u32 i = 0; i < kd; ++i) {
                kv_mem = f32_madd(half_value(s_mat16[i * vd + j]), s_k[i], kv_mem);
            }
            const float delta = (v_j - kv_mem * decay) * beta;
            for (u32 i = 0; i < kd; ++i) {
                const float s_new = f32_madd(s_k[i], delta, half_value(s_mat16[i * vd + j]) * decay);
                s_mat16[i * vd + j] = f32_to_f16(s_new);
                y_j = f32_madd(s_new, s_q[i], y_j);
            }
        } else {
            float *s_mat = reinterpret_cast<float *>(state_ptrs[b]) + head_off;
            float kv_mem = 0.0f;
            for (u32 i = 0; i < kd; ++i) {
                kv_mem = f32_madd(s_mat[i * vd + j], s_k[i], kv_mem);
            }
            const float delta = (v_j - kv_mem * decay) * beta;
            for (u32 i = 0; i < kd; ++i) {
                const float s_new = f32_madd(s_k[i], delta, s_mat[i * vd + j] * decay);
                s_mat[i * vd + j] = s_new;
                y_j = f32_madd(s_new, s_q[i], y_j);
            }
        }
    }

    const float y_sq = reduce_sum(y_j * y_j, reduction);
    const float y_rms = 1.0f / root(y_sq / static_cast<float>(vd) + eps);
    if (j < vd) {
        const float z_j = z_buf[static_cast<unsigned long long>(b) * z_stride + z_offset + vh * vd + j];
        const float silu_z = z_j * sigmoid(z_j);
        out[static_cast<unsigned long long>(b) * value_dim + vh * vd + j] =
            y_j * y_rms * norm_w[j] * silu_z;
    }
}
