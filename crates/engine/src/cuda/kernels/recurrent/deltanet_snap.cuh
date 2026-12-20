// Coalesced multi-token (count <= 3) register-resident Gated DeltaNet with
// optional in-register post-token-0 and post-token-1 state snapshots.
// Bit-identical (0-ULP) to serial `deltanet_decode` + state copies while
// eliminating 60x full-state D2D copies and reading S once per verify block.
#pragma once
#include "common/common.cuh"
#include "projection/projection.cuh"

// Grid: [num_v_heads, 4, 1], Block: 256 (8 warps x 16 rows x 32 consecutive columns).
KERNEL void deltanet_decode_multi_snap(
    void *state_ptr, void *snap0_ptr, void *snap1_ptr, const float *qkv,
    const float *beta_buf, const float *alpha_buf,
    const float *ssm_a, const float *dt_bias, float *out,
    u32 count, u32 num_k_heads, u32 num_v_heads, u32 conv_dim,
    u32 beta_stride, u32 beta_offset, u32 alpha_stride, u32 alpha_offset,
    u32 cyclic_k, u32 state_f32) {
    SHARED float sh_k[128], sh_q[128], sh_red[8][32];
    const u32 vh = block_x();
    const u32 tid = thread_x();
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 j = block_y() * 32 + lane;
    const u32 kh = cyclic_k != 0 ? (vh % num_k_heads) : (vh / (num_v_heads / num_k_heads));
    const u32 key_dim = num_k_heads * 128;
    const u32 value_dim = num_v_heads * 128;
    const float a_scale = ssm_a[vh];
    const float dt_b = dt_bias[vh];
    const u64 head_off = static_cast<u64>(vh) * 16384;
    u16 *s_f16 = static_cast<u16 *>(state_ptr) + head_off;
    float *s_f32 = static_cast<float *>(state_ptr) + head_off;
    const u32 i0 = warp * 16;

    float s_reg[16];
    #pragma unroll
    for (u32 r = 0; r < 16; ++r) {
        const u32 idx = (i0 + r) * 128 + j;
        s_reg[r] = state_f32 ? s_f32[idx] : half_value(s_f16[idx]);
    }

    for (u32 t = 0; t < count; ++t) {
        const float *row = qkv + static_cast<unsigned long long>(t) * conv_dim;
        if (tid < 128u) {
            sh_q[tid] = row[kh * 128 + tid];
            sh_k[tid] = row[key_dim + kh * 128 + tid];
        }
        barrier();

        const float beta = sigmoid(beta_buf[static_cast<unsigned long long>(t) * beta_stride + beta_offset + vh]);
        const float decay = exponential(
            a_scale * softplus_f32(alpha_buf[static_cast<unsigned long long>(t) * alpha_stride + alpha_offset + vh] + dt_b));
        float kv_part = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 16; ++r) {
            s_reg[r] *= decay;
            kv_part += s_reg[r] * sh_k[i0 + r];
        }
        sh_red[warp][lane] = kv_part;
        barrier();

        const float kv = (sh_red[0][lane] + sh_red[1][lane])
            + (sh_red[2][lane] + sh_red[3][lane])
            + (sh_red[4][lane] + sh_red[5][lane])
            + (sh_red[6][lane] + sh_red[7][lane]);
        const float delta = (row[2 * key_dim + vh * 128 + j] - kv) * beta;
        void *snap = (t == 0u) ? snap0_ptr : (t == 1u ? snap1_ptr : nullptr);
        float y_part = 0.0f;
        #pragma unroll
        for (u32 r = 0; r < 16; ++r) {
            const u32 idx = (i0 + r) * 128 + j;
            const float sv = s_reg[r] + sh_k[i0 + r] * delta;
            if (state_f32) {
                s_reg[r] = sv;
                if (snap != nullptr) (static_cast<float *>(snap) + head_off)[idx] = sv;
            } else {
                const u16 hv = f32_to_f16(sv);
                if (snap != nullptr) (static_cast<u16 *>(snap) + head_off)[idx] = hv;
                s_reg[r] = half_value(hv);
            }
            y_part += sv * sh_q[i0 + r];
        }
        sh_red[warp][lane] = y_part;
        barrier();
        if (warp == 0) {
            out[static_cast<unsigned long long>(t) * value_dim + vh * 128 + j] =
                (sh_red[0][lane] + sh_red[1][lane])
                + (sh_red[2][lane] + sh_red[3][lane])
                + (sh_red[4][lane] + sh_red[5][lane])
                + (sh_red[6][lane] + sh_red[7][lane]);
        }
        barrier();
    }

    #pragma unroll
    for (u32 r = 0; r < 16; ++r) {
        const u32 idx = (i0 + r) * 128 + j;
        if (state_f32) s_f32[idx] = s_reg[r];
        else s_f16[idx] = f32_to_f16(s_reg[r]);
    }
}
