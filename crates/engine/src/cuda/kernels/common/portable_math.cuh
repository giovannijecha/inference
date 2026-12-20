// Device operation for the CPU/CUDA arithmetic diagnostic.
#pragma once
#include "common/common.cuh"
#include "common/portable_exp_impl.cuh"
#include "common/portable_exp_certified.cuh"

KERNEL void portable_exp_probe(const float *input,float *output,u32 count,u32 wide) {
    const u32 idx=block_x()*block_size()+thread_x();
    if (idx<count) output[idx]=wide ? portable_exp64(input[idx]) : portable_exp(input[idx]);
}

KERNEL void portable_exp_certified_probe(const float *input, float *out, float *fallbacks,
                                        u32 count, u32 certified) {
    const u32 i = block_x()*block_size()+thread_x();
    if (i>=count) return;
    bool fallback = true;
    out[i] = certified ? portable_exp_certified(input[i],fallback) : portable_exp64(input[i]);
    fallbacks[i] = static_cast<float>(fallback);
}
