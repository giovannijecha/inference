// Generic causal depthwise dilated 1D convolution with SiLU and residual add.
#pragma once
#include "common/common.cuh"

// Each thread owns one channel across all `count` tokens and updates the
// chronological causal history buffer `[state_len, channels]` in place.
// `weight` is stored as `[channels, kernel_size]` (GGUF `[K, C]`).
// Grid: [ceil(channels / 256), 1, 1], Block: 256.
KERNEL void dilated_conv1d_silu_add(const float *input, const float *residual,
                                    const float *weight, float *state, float *output,
                                    u32 count, u32 channels, u32 kernel_size, u32 dilation) {
    const u32 ch = block_x() * block_size() + thread_x();
    if (ch >= channels) return;
    const u32 state_len = (kernel_size - 1u) * dilation;
    const float *w = weight + static_cast<u64>(ch) * kernel_size;

    for (u32 t = 0; t < count; ++t) {
        float acc = 0.0f;
        for (u32 tap = 0; tap < kernel_size; ++tap) {
            const u32 lag = (kernel_size - 1u - tap) * dilation;
            float sample;
            if (lag == 0u) {
                sample = input[static_cast<u64>(t) * channels + ch];
            } else if (t >= lag) {
                sample = input[static_cast<u64>(t - lag) * channels + ch];
            } else {
                const u32 hist_idx = state_len + t - lag;
                sample = state[static_cast<u64>(hist_idx) * channels + ch];
            }
            acc += w[tap] * sample;
        }
        const float act = acc / (1.0f + exponential(-acc));
        output[static_cast<u64>(t) * channels + ch] =
            residual[static_cast<u64>(t) * channels + ch] + act;
    }

    if (state_len > 0u) {
        if (count >= state_len) {
            const u32 start = count - state_len;
            for (u32 s = 0; s < state_len; ++s) {
                state[static_cast<u64>(s) * channels + ch] =
                    input[static_cast<u64>(start + s) * channels + ch];
            }
        } else {
            const u32 keep = state_len - count;
            for (u32 s = 0; s < keep; ++s) {
                state[static_cast<u64>(s) * channels + ch] =
                    state[static_cast<u64>(s + count) * channels + ch];
            }
            for (u32 s = 0; s < count; ++s) {
                state[static_cast<u64>(keep + s) * channels + ch] =
                    input[static_cast<u64>(s) * channels + ch];
            }
        }
    }
}
