// Gated DeltaNet recurrent kernels: causal depthwise conv1d + SiLU,
// strict F32 recurrence, register-resident chunked/decode balanced kernels,
// and per-head gated RMSNorm.
#pragma once
#include "common/common.cuh"
#include "projection/projection.cuh"

// Causal depthwise conv1d + SiLU over conv_dim channels for `count` tokens.
// State layout: [conv_dim, conv_k - 1] storing [oldest .. newest].
// Optional `snap0_conv`/`snap1_conv` record post-token-0 and post-token-1 states.
KERNEL void conv1d_silu(float *conv_state, const float *qkv_in,
                        const float *conv_w, float *qkv_out,
                        u32 count, u32 conv_dim, u32 conv_k, u32 in_stride,
                        float *snap0_conv, float *snap1_conv) {
    const u32 c = block_x() * block_size() + thread_x();
    if (c >= conv_dim) return;
    const u32 hist_len = conv_k - 1;
    const unsigned long long st_off = static_cast<unsigned long long>(c) * hist_len;
    float *st = conv_state + st_off;
    const float *wt = conv_w + static_cast<unsigned long long>(c) * conv_k;

    if (conv_k == 4) {
        float h0 = st[0], h1 = st[1], h2 = st[2];
        const float w0 = wt[0], w1 = wt[1], w2 = wt[2], w3 = wt[3];
        for (u32 t = 0; t < count; ++t) {
            const float x = qkv_in[static_cast<unsigned long long>(t) * in_stride + c];
            float acc = f32_madd(h0, w0, 0.0f);
            acc = f32_madd(h1, w1, acc);
            acc = f32_madd(h2, w2, acc);
            acc = f32_madd(x, w3, acc);
            h0 = h1;
            h1 = h2;
            h2 = x;
            qkv_out[static_cast<unsigned long long>(t) * conv_dim + c] = acc * sigmoid(acc);
            if (t == 0u && snap0_conv != nullptr) {
                snap0_conv[st_off + 0u] = h0;
                snap0_conv[st_off + 1u] = h1;
                snap0_conv[st_off + 2u] = h2;
            } else if (t == 1u && snap1_conv != nullptr) {
                snap1_conv[st_off + 0u] = h0;
                snap1_conv[st_off + 1u] = h1;
                snap1_conv[st_off + 2u] = h2;
            }
        }
        st[0] = h0; st[1] = h1; st[2] = h2;
        return;
    }

    float h[8];
    float w[8];
    for (u32 k = 0; k < hist_len; ++k) h[k] = st[k];
    for (u32 k = 0; k < conv_k; ++k) w[k] = wt[k];

    for (u32 t = 0; t < count; ++t) {
        const float x = qkv_in[static_cast<unsigned long long>(t) * in_stride + c];
        float acc = 0.0f;
        for (u32 k = 0; k < hist_len; ++k) acc = f32_madd(h[k], w[k], acc);
        acc = f32_madd(x, w[hist_len], acc);
        for (u32 k = 0; k + 1 < hist_len; ++k) h[k] = h[k + 1];
        if (hist_len > 0) h[hist_len - 1] = x;
        qkv_out[static_cast<unsigned long long>(t) * conv_dim + c] = acc * sigmoid(acc);
        if (t == 0u && snap0_conv != nullptr) {
            for (u32 k = 0; k < hist_len; ++k) snap0_conv[st_off + k] = h[k];
        } else if (t == 1u && snap1_conv != nullptr) {
            for (u32 k = 0; k < hist_len; ++k) snap1_conv[st_off + k] = h[k];
        }
    }
    for (u32 k = 0; k < hist_len; ++k) st[k] = h[k];
}

// Parallel causal conv1d + SiLU for conv_k == 4 over (c, t) in one pass.
KERNEL void conv1d_silu_batch(const float *conv_state, const float *qkv_in,
                              const float *conv_w, float *qkv_out,
                              u32 count, u32 conv_dim, u32 in_stride) {
    const u32 tid = thread_x();
    const u32 c = block_x() * 64 + (tid & 63);
    const u32 t = block_y() * 4 + (tid >> 6);
    if (c >= conv_dim || t >= count) return;

    const float *st = conv_state + static_cast<unsigned long long>(c) * 3;
    const float *wt = conv_w + static_cast<unsigned long long>(c) * 4;
    const float x3 = qkv_in[static_cast<unsigned long long>(t) * in_stride + c];
    const float x2 = t >= 1 ? qkv_in[static_cast<unsigned long long>(t - 1) * in_stride + c] : st[2];
    const float x1 = t >= 2 ? qkv_in[static_cast<unsigned long long>(t - 2) * in_stride + c] : st[t + 1];
    const float x0 = t >= 3 ? qkv_in[static_cast<unsigned long long>(t - 3) * in_stride + c] : st[t];
    const float acc = x0 * wt[0] + x1 * wt[1] + x2 * wt[2] + x3 * wt[3];
    qkv_out[static_cast<unsigned long long>(t) * conv_dim + c] = acc * sigmoid(acc);
}

// Commit the last 3 tokens of qkv_in into conv_state after batch conv1d.
KERNEL void conv1d_commit(float *conv_state, const float *qkv_in,
                          u32 count, u32 conv_dim, u32 in_stride) {
    const u32 c = block_x() * block_size() + thread_x();
    if (c >= conv_dim) return;
    float *st = conv_state + static_cast<unsigned long long>(c) * 3;
    float h0 = st[0], h1 = st[1], h2 = st[2];
    if (count >= 3) {
        h0 = qkv_in[static_cast<unsigned long long>(count - 3) * in_stride + c];
        h1 = qkv_in[static_cast<unsigned long long>(count - 2) * in_stride + c];
        h2 = qkv_in[static_cast<unsigned long long>(count - 1) * in_stride + c];
    } else if (count == 2) {
        h0 = h2;
        h1 = qkv_in[c];
        h2 = qkv_in[static_cast<unsigned long long>(in_stride) + c];
    } else {
        h0 = h1;
        h1 = h2;
        h2 = qkv_in[c];
    }
    st[0] = h0; st[1] = h1; st[2] = h2;
}

// Strict F32 Gated DeltaNet recurrence + gated RMSNorm for kd == vd <= 128.
// Grid: [num_v_heads, 1, 1], Block: [128, 1, 1].
KERNEL void deltanet_step(float *state, const float *qkv,
                          const float *z_buf, const float *beta_buf,
                          const float *alpha_buf, const float *ssm_a,
                          const float *dt_bias, const float *norm_w,
                          float *out, u32 count, u32 num_k_heads,
                          u32 num_v_heads, u32 kd, u32 vd, u32 conv_dim,
                          u32 z_stride, u32 z_offset,
                          u32 beta_stride, u32 beta_offset,
                          u32 alpha_stride, u32 alpha_offset,
                          u32 cyclic_k, u32 sigmoid_gate, float eps) {
    SHARED float s_q[128];
    SHARED float s_k[128];
    SHARED float reduction[32];

    const u32 vh = block_x();
    const u32 j = thread_x();
    const u32 kh = cyclic_k != 0 ? (vh % num_k_heads) : (vh / (num_v_heads / num_k_heads));
    const u32 key_dim = num_k_heads * kd;
    const u32 value_dim = num_v_heads * vd;
    const float a_scale = ssm_a[vh];
    const float dt_b = dt_bias[vh];
    const float nw = j < vd ? norm_w[j] : 0.0f;
    const float q_scale = 1.0f / root(static_cast<float>(kd));
    float *s_mat = state + static_cast<unsigned long long>(vh) * kd * vd;

    for (u32 t = 0; t < count; ++t) {
        const float *row = qkv + static_cast<unsigned long long>(t) * conv_dim;
        const float q_raw = j < kd ? row[kh * kd + j] : 0.0f;
        const float k_raw = j < kd ? row[key_dim + kh * kd + j] : 0.0f;
        const float q_sq = reduce_sum(q_raw * q_raw, reduction);
        const float k_sq = reduce_sum(k_raw * k_raw, reduction);
        if (j < kd) {
            s_q[j] = q_raw * (1.0f / root(q_sq + eps)) * q_scale;
            s_k[j] = k_raw * (1.0f / root(k_sq + eps));
        }
        barrier();

        const float b_raw = beta_buf[static_cast<unsigned long long>(t) * beta_stride + beta_offset + vh];
        const float a_raw = alpha_buf[static_cast<unsigned long long>(t) * alpha_stride + alpha_offset + vh];
        const float beta = sigmoid(b_raw);
        const float decay = exponential(a_scale * softplus_f32(a_raw + dt_b));

        float y_j = 0.0f;
        if (j < vd) {
            const float v_j = row[2 * key_dim + vh * vd + j];
            float kv_mem = 0.0f;
            for (u32 i = 0; i < kd; ++i) {
                const float decayed = s_mat[i * vd + j] * decay;
                s_mat[i * vd + j] = decayed;
                kv_mem = f32_madd(decayed, s_k[i], kv_mem);
            }
            const float delta = (v_j - kv_mem) * beta;
            for (u32 i = 0; i < kd; ++i) {
                const float s_new = f32_madd(s_k[i], delta, s_mat[i * vd + j]);
                s_mat[i * vd + j] = s_new;
                y_j = f32_madd(s_new, s_q[i], y_j);
            }
        }
        const float y_sq = reduce_sum(y_j * y_j, reduction);
        const float y_rms = 1.0f / root(y_sq / static_cast<float>(vd) + eps);
        if (j < vd) {
            const float z_j = z_buf[static_cast<unsigned long long>(t) * z_stride + z_offset + vh * vd + j];
            const float sig_z = sigmoid(z_j);
            const float gate = sigmoid_gate != 0 ? sig_z : (z_j * sig_z);
            out[static_cast<unsigned long long>(t) * value_dim + vh * vd + j] = y_j * y_rms * nw * gate;
        }
        barrier();
    }
}

// Pre-normalize Q (with 1/sqrt(kd)) and K in-place on conv_scratch across all
// (count * num_k_heads) pairs in parallel.
// Grid: [count * num_k_heads, 1, 1], Block: 128.
KERNEL void deltanet_prep_qk(float *qkv, u32 count, u32 num_k_heads,
                             u32 kd, u32 conv_dim, float eps) {
    SHARED float s_norm[4][2];
    const u32 blk = block_x();
    const u32 t = blk / num_k_heads;
    const u32 kh = blk % num_k_heads;
    const u32 tid = thread_x();
    const u32 key_dim = num_k_heads * kd;
    float *row = qkv + static_cast<unsigned long long>(t) * conv_dim;
    const float q_raw = tid < kd ? row[kh * kd + tid] : 0.0f;
    const float k_raw = tid < kd ? row[key_dim + kh * kd + tid] : 0.0f;
    const float qw = warp_sum(q_raw * q_raw);
    const float kw = warp_sum(k_raw * k_raw);
    if ((tid & 31) == 0) {
        s_norm[tid >> 5][0] = qw;
        s_norm[tid >> 5][1] = kw;
    }
    barrier();
    if (tid < kd) {
        const float q_sq = s_norm[0][0] + s_norm[1][0] + s_norm[2][0] + s_norm[3][0];
        const float k_sq = s_norm[0][1] + s_norm[1][1] + s_norm[2][1] + s_norm[3][1];
        const float q_scale = 1.0f / root(static_cast<float>(kd));
        row[kh * kd + tid] = q_raw * (1.0f / root(q_sq + eps)) * q_scale;
        row[key_dim + kh * kd + tid] = k_raw * (1.0f / root(k_sq + eps));
    }
}

// Zero-barrier 128-thread register-resident Gated DeltaNet for small prefill
// counts (2..31) or non-128 key_head_dim. Expects Q/K normalized by `deltanet_prep_qk`.
// Grid: [num_v_heads, ceil(vd/16), 1], Block: 128.
KERNEL void deltanet_chunk(void *state_ptr, const float *qkv,
                           const float *beta_buf, const float *alpha_buf,
                           const float *ssm_a, const float *dt_bias,
                           float *out, u32 count, u32 num_k_heads,
                           u32 num_v_heads, u32 kd, u32 vd, u32 conv_dim,
                           u32 beta_stride, u32 beta_offset,
                           u32 alpha_stride, u32 alpha_offset,
                           u32 cyclic_k, float eps, u32 state_f32) {
    (void)eps;
    const u32 vh = block_x();
    const u32 col_chunk = block_y();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 col = lane & 3;
    const u32 rg = lane >> 2;
    const u32 j = col_chunk * 16 + warp * 4 + col;
    const u32 row_start = rg * 16;

    const u32 kh = cyclic_k != 0 ? (vh % num_k_heads) : (vh / (num_v_heads / num_k_heads));
    const u32 key_dim = num_k_heads * kd;
    const u32 value_dim = num_v_heads * vd;
    const float a_scale = ssm_a[vh];
    const float dt_b = dt_bias[vh];
    const u64 head_off = static_cast<u64>(vh) * kd * vd;
    u16 *s_f16 = static_cast<u16 *>(state_ptr) + head_off;
    float *s_f32 = static_cast<float *>(state_ptr) + head_off;

    float s_reg[16];
    if (j < vd) {
        #pragma unroll
        for (u32 r = 0; r < 16; ++r) {
            const u32 i = row_start + r;
            if (i < kd) {
                s_reg[r] = state_f32 ? s_f32[i * vd + j] : half_value(s_f16[i * vd + j]);
            } else {
                s_reg[r] = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (u32 r = 0; r < 16; ++r) s_reg[r] = 0.0f;
    }

    for (u32 t = 0; t < count; ++t) {
        const float *row = qkv + static_cast<unsigned long long>(t) * conv_dim;
        const float b_raw = beta_buf[static_cast<unsigned long long>(t) * beta_stride + beta_offset + vh];
        const float a_raw = alpha_buf[static_cast<unsigned long long>(t) * alpha_stride + alpha_offset + vh];
        const float beta = sigmoid(b_raw);
        const float decay = exponential(a_scale * softplus_f32(a_raw + dt_b));

        float k_reg[16];
        float kv_part = 0.0f;
        const float *k_src = row + key_dim + kh * kd + row_start;
        if (row_start + 16 <= kd) {
            #pragma unroll
            for (u32 c = 0; c < 4; ++c) {
                const F32x4 kv = *reinterpret_cast<const F32x4 *>(k_src + c * 4);
                k_reg[c * 4 + 0] = kv[0];
                k_reg[c * 4 + 1] = kv[1];
                k_reg[c * 4 + 2] = kv[2];
                k_reg[c * 4 + 3] = kv[3];
                s_reg[c * 4 + 0] *= decay;
                s_reg[c * 4 + 1] *= decay;
                s_reg[c * 4 + 2] *= decay;
                s_reg[c * 4 + 3] *= decay;
                kv_part += s_reg[c * 4 + 0] * kv[0]
                         + s_reg[c * 4 + 1] * kv[1]
                         + s_reg[c * 4 + 2] * kv[2]
                         + s_reg[c * 4 + 3] * kv[3];
            }
        } else {
            #pragma unroll
            for (u32 r = 0; r < 16; ++r) {
                k_reg[r] = (row_start + r < kd) ? k_src[r] : 0.0f;
                s_reg[r] *= decay;
                kv_part += s_reg[r] * k_reg[r];
            }
        }
        kv_part += shuffle_xor(kv_part, 4);
        kv_part += shuffle_xor(kv_part, 8);
        kv_part += shuffle_xor(kv_part, 16);

        const float v_j = j < vd ? row[2 * key_dim + vh * vd + j] : 0.0f;
        const float delta = (v_j - kv_part) * beta;

        float y_part = 0.0f;
        const float *q_src = row + kh * kd + row_start;
        if (row_start + 16 <= kd) {
            #pragma unroll
            for (u32 c = 0; c < 4; ++c) {
                const F32x4 qv = *reinterpret_cast<const F32x4 *>(q_src + c * 4);
                s_reg[c * 4 + 0] += k_reg[c * 4 + 0] * delta;
                s_reg[c * 4 + 1] += k_reg[c * 4 + 1] * delta;
                s_reg[c * 4 + 2] += k_reg[c * 4 + 2] * delta;
                s_reg[c * 4 + 3] += k_reg[c * 4 + 3] * delta;
                y_part += s_reg[c * 4 + 0] * qv[0]
                        + s_reg[c * 4 + 1] * qv[1]
                        + s_reg[c * 4 + 2] * qv[2]
                        + s_reg[c * 4 + 3] * qv[3];
            }
        } else {
            #pragma unroll
            for (u32 r = 0; r < 16; ++r) {
                s_reg[r] += k_reg[r] * delta;
                const float qr = (row_start + r < kd) ? q_src[r] : 0.0f;
                y_part += s_reg[r] * qr;
            }
        }
        y_part += shuffle_xor(y_part, 4);
        y_part += shuffle_xor(y_part, 8);
        y_part += shuffle_xor(y_part, 16);

        if (rg == 0 && j < vd) {
            out[static_cast<unsigned long long>(t) * value_dim + vh * vd + j] = y_part;
        }
    }

    if (j < vd) {
        #pragma unroll
        for (u32 r = 0; r < 16; ++r) {
            const u32 i = row_start + r;
            if (i < kd) {
                if (state_f32) s_f32[i * vd + j] = s_reg[r];
                else s_f16[i * vd + j] = f32_to_f16(s_reg[r]);
            }
        }
    }
}

// 100% 128-byte coalesced single-token (count == 1) Gated DeltaNet for kd=vd=128.
// Grid: [num_v_heads, 4, 1], Block: 256 (8 warps x 16 rows x 32 consecutive columns).
KERNEL void deltanet_decode(void *state_ptr, const float *qkv,
                            const float *beta_buf, const float *alpha_buf,
                            const float *ssm_a, const float *dt_bias,
                            float *out, u32 num_k_heads, u32 num_v_heads,
                            u32 beta_offset, u32 alpha_offset, u32 cyclic_k,
                            u32 state_f32) {
    SHARED float sh_k[128], sh_q[128], sh_red[8][32];
    const u32 vh = block_x();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 j = block_y() * 32 + lane;
    const u32 kh = cyclic_k != 0 ? (vh % num_k_heads) : (vh / (num_v_heads / num_k_heads));
    const u32 key_dim = num_k_heads * 128;

    if (tid < 128u) {
        sh_q[tid] = qkv[kh * 128 + tid];
        sh_k[tid] = qkv[key_dim + kh * 128 + tid];
    }
    barrier();

    const float beta = sigmoid(beta_buf[beta_offset + vh]);
    const float decay = exponential(ssm_a[vh] * softplus_f32(alpha_buf[alpha_offset + vh] + dt_bias[vh]));
    const u64 head_off = static_cast<u64>(vh) * 16384;
    u16 *s_f16 = static_cast<u16 *>(state_ptr) + head_off;
    float *s_f32 = static_cast<float *>(state_ptr) + head_off;
    const u32 i0 = warp * 16;

    float s_reg[16];
    float kv_part = 0.0f;
    #pragma unroll
    for (u32 r = 0; r < 16; ++r) {
        const u32 idx = (i0 + r) * 128 + j;
        const float sv = (state_f32 ? s_f32[idx] : half_value(s_f16[idx])) * decay;
        s_reg[r] = sv;
        kv_part += sv * sh_k[i0 + r];
    }
    sh_red[warp][lane] = kv_part;
    barrier();

    const float kv = (sh_red[0][lane] + sh_red[1][lane])
        + (sh_red[2][lane] + sh_red[3][lane])
        + (sh_red[4][lane] + sh_red[5][lane])
        + (sh_red[6][lane] + sh_red[7][lane]);
    const float delta = (qkv[2 * key_dim + vh * 128 + j] - kv) * beta;

    float y_part = 0.0f;
    #pragma unroll
    for (u32 r = 0; r < 16; ++r) {
        const u32 idx = (i0 + r) * 128 + j;
        const float sv = s_reg[r] + sh_k[i0 + r] * delta;
        if (state_f32) s_f32[idx] = sv;
        else s_f16[idx] = f32_to_f16(sv);
        y_part += sv * sh_q[i0 + r];
    }
    sh_red[warp][lane] = y_part;
    barrier();

    if (warp == 0) {
        out[vh * 128 + j] = (sh_red[0][lane] + sh_red[1][lane])
            + (sh_red[2][lane] + sh_red[3][lane])
            + (sh_red[4][lane] + sh_red[5][lane])
            + (sh_red[6][lane] + sh_red[7][lane]);
    }
}

// Per-head RMSNorm * SiLU(z) gate over DeltaNet outputs.
KERNEL void gated_rms_norm(float *out, const float *z_buf, const float *norm_w,
                           u32 count, u32 num_v_heads, u32 vd,
                           u32 z_stride, u32 z_offset, u32 sigmoid_gate, float eps) {
    SHARED float reduction[32];
    const u32 b = block_x();
    const u32 t = b / num_v_heads;
    const u32 vh = b % num_v_heads;
    const u32 j = thread_x();
    const u32 value_dim = num_v_heads * vd;
    const unsigned long long off = static_cast<unsigned long long>(t) * value_dim + vh * vd + j;
    const float y_j = j < vd ? out[off] : 0.0f;
    const float y_sq = reduce_sum(y_j * y_j, reduction);
    const float y_rms = 1.0f / root(y_sq / static_cast<float>(vd) + eps);
    if (j < vd) {
        const float z_j = z_buf[static_cast<unsigned long long>(t) * z_stride + z_offset + vh * vd + j];
        const float sig_z = sigmoid(z_j);
        const float gate = sigmoid_gate != 0 ? sig_z : (z_j * sig_z);
        out[off] = y_j * y_rms * norm_w[j] * gate;
    }
}
