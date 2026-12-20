//! Multi-token (`1..=4`) raw-GGUF row-range dot-product kernels for CPU-executed
//! Host-RAM MoE layers (`Q8_0` AVX-VNNI `dpbusd`, AVX2+FMA `Q4_K`/`Q8_0`,
//! branchless AVX2+FMA `IQ3_XXS`/`IQ3_S`/`IQ4_XS`, and exact scalar fallback).

#[cfg(target_arch = "x86_64")]
#[path = "raw_moe_iq.rs"]
mod iq_kernels;
#[cfg(target_arch = "x86_64")]
#[path = "raw_moe_q8.rs"]
mod q8_kernels;
#[cfg(target_arch = "x86_64")]
#[path = "raw_moe_vnni.rs"]
mod vnni_kernels;

use crate::{cpu::half, ops::WeightType};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Quantized 32-element activation block for raw `Q8_0` AVX-VNNI (`dpbusd`).
#[repr(align(32))]
#[derive(Clone, Copy, Default)]
pub(crate) struct Q8RowBlock {
    pub(crate) qs: [i8; 32],
    pub(crate) scale: f32,
    pub(crate) bias128: i32,
    pub(crate) sum_f32: f32,
}

/// Quantizes one F32 activation row (`columns` multiple of 32) into `Q8RowBlock`s.
pub(crate) fn quantize_q8_slice(input: &[f32], out: &mut [Q8RowBlock]) {
    debug_assert_eq!(out.len(), input.len() / 32);
    for (b, chunk) in input.chunks_exact(32).enumerate() {
        let mut amax = 0.0_f32;
        let mut sum_f = 0.0_f32;
        for &v in chunk {
            sum_f += v;
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            out[b] = Q8RowBlock::default();
            continue;
        }
        let scale = amax * (1.0 / 127.0);
        let inv = 127.0 / amax;
        let mut qs = [0_i8; 32];
        let mut sum = 0_i32;
        for (i, &v) in chunk.iter().enumerate() {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i32;
            qs[i] = q as i8;
            sum += q;
        }
        out[b] = Q8RowBlock {
            qs,
            scale,
            bias128: sum * 128,
            sum_f32: sum_f,
        };
    }
}

#[inline]
fn word(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

/// Evaluates `rows = row_start..row_end` of one raw GGUF matrix against `glen`
/// (`1..=4`) activation vectors in a single weight pass, writing results to
/// `out[gi * out_stride + r]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_raw_rows_multi(
    kind: WeightType,
    weight_bytes: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    inputs: &[&[f32]],
    q8_inputs: Option<&[&[Q8RowBlock]]>,
    out: &mut [f32],
    out_stride: usize,
    balanced: bool,
) {
    let glen = inputs.len();
    debug_assert!((1..=4).contains(&glen));
    let (block_elems, block_bytes) = kind.block();
    let row_bytes = (cols / block_elems) * block_bytes;

    #[cfg(target_arch = "x86_64")]
    if balanced
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        let has_vnni = is_x86_feature_detected!("avxvnni");
        let has_f16c = is_x86_feature_detected!("f16c");
        match kind {
            WeightType::Q8_0 if has_vnni && has_f16c && q8_inputs.is_some() => {
                let q8 = q8_inputs.expect("checked");
                // SAFETY: AVX2 + FMA + F16C + AVX-VNNI verified at runtime.
                unsafe {
                    q8_kernels::run_q8_0_vnni(
                        weight_bytes,
                        row_bytes,
                        cols / 32,
                        row_start,
                        row_end,
                        q8,
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Q8_0 => {
                // SAFETY: AVX2 + FMA verified at runtime.
                unsafe {
                    run_q8_0_avx2(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        inputs,
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Iq3Xxs if has_vnni && q8_inputs.is_some() => {
                // SAFETY: AVX2 + FMA + F16C + AVX-VNNI verified at runtime.
                unsafe {
                    vnni_kernels::run_iq3_xxs_vnni(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        q8_inputs.expect("checked"),
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Iq3Xxs => {
                // SAFETY: AVX2 + FMA + F16C verified at runtime.
                unsafe {
                    iq_kernels::run_iq3_xxs_avx2(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        inputs,
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Iq3S if has_vnni && q8_inputs.is_some() => {
                // SAFETY: AVX2 + FMA + F16C + AVX-VNNI verified at runtime.
                unsafe {
                    vnni_kernels::run_iq3_s_vnni(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        q8_inputs.expect("checked"),
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Iq3S => {
                // SAFETY: AVX2 + FMA + F16C verified at runtime.
                unsafe {
                    iq_kernels::run_iq3_s_avx2(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        inputs,
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Iq4Xs if has_vnni && q8_inputs.is_some() => {
                // SAFETY: AVX2 + FMA + F16C + AVX-VNNI verified at runtime.
                unsafe {
                    vnni_kernels::run_iq4_xs_vnni(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        q8_inputs.expect("checked"),
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Iq4Xs => {
                // SAFETY: AVX2 + FMA + F16C verified at runtime.
                unsafe {
                    iq_kernels::run_iq4_xs_avx2(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        inputs,
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Q4K if has_vnni && q8_inputs.is_some() => {
                // SAFETY: AVX2 + FMA + F16C + AVX-VNNI verified at runtime.
                unsafe {
                    vnni_kernels::run_q4_k_vnni(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        q8_inputs.expect("checked"),
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Q4K => {
                // SAFETY: AVX2 + FMA verified at runtime.
                unsafe {
                    iq_kernels::run_q4_k_avx2(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        inputs,
                        out,
                        out_stride,
                    );
                }
                return;
            }
            WeightType::Nvfp4 => {
                // SAFETY: AVX2 + FMA verified at runtime.
                unsafe {
                    crate::cpu::projection::nvfp4::run_nvfp4_avx2(
                        weight_bytes,
                        row_bytes,
                        row_start,
                        row_end,
                        inputs,
                        out,
                        out_stride,
                    );
                }
                return;
            }
            _ => {}
        }
    }

    for r in row_start..row_end {
        let row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
        for (gi, x) in inputs.iter().enumerate() {
            out[gi * out_stride + r] = scalar_dot(kind, row, x);
        }
    }
}

fn scalar_dot(kind: WeightType, row: &[u8], x: &[f32]) -> f32 {
    match kind {
        WeightType::Q8_0 => {
            let mut sum = 0.0_f32;
            for (blk, xs) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = half(word(blk, 0));
                let mut acc = 0.0_f32;
                for i in 0..32 {
                    acc += f32::from(blk[2 + i] as i8) * xs[i];
                }
                sum += d * acc;
            }
            sum
        }
        WeightType::F32 => row
            .chunks_exact(4)
            .zip(x)
            .map(|(b, &xv)| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * xv)
            .sum(),
        _ => crate::cpu::projection::encoded::project(kind, row, x),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, sh);
    let sh2 = _mm_movehl_ps(sh, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, sh2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_q8_0_avx2(
    weights: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    inputs: &[&[f32]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = inputs.len();
    let blocks = row_bytes / 34;
    for r in row_start..row_end {
        let row = unsafe { weights.as_ptr().add(r * row_bytes) };
        let mut acc = [0.0_f32; 4];
        for b in 0..blocks {
            let bp = unsafe { row.add(b * 34) };
            let d = half(u16::from_le_bytes(unsafe { [*bp, *bp.add(1)] }));
            let lo128 = unsafe { _mm_loadu_si128(bp.add(2).cast()) };
            let hi128 = unsafe { _mm_loadu_si128(bp.add(18).cast()) };
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo128)));
            let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi128)));
            for gi in 0..glen {
                let xp = unsafe { inputs[gi].as_ptr().add(b * 32) };
                let s0 = _mm256_fmadd_ps(
                    w0,
                    unsafe { _mm256_loadu_ps(xp) },
                    _mm256_mul_ps(w1, unsafe { _mm256_loadu_ps(xp.add(8)) }),
                );
                let s1 = _mm256_fmadd_ps(
                    w2,
                    unsafe { _mm256_loadu_ps(xp.add(16)) },
                    _mm256_mul_ps(w3, unsafe { _mm256_loadu_ps(xp.add(24)) }),
                );
                acc[gi] += d * unsafe { hsum256_ps(_mm256_add_ps(s0, s1)) };
            }
        }
        for gi in 0..glen {
            out[gi * out_stride + r] = acc[gi];
        }
    }
}

/// Fused `gate + up + SwiGLU` fast path for raw `Q8_0` experts when AVX-VNNI + F16C
/// are available. Returns `true` if handled, `false` to fall back to separate passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_project_q8_0_gate_up_swiglu(
    gate_w: &[u8],
    up_w: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    q8_inputs: Option<&[&[Q8RowBlock]]>,
    out: &mut [f32],
    out_stride: usize,
    balanced: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if balanced
        && let Some(q8) = q8_inputs
        && cols.is_multiple_of(32)
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("avxvnni")
    {
        let blocks = cols / 32;
        let row_bytes = blocks * 34;
        // SAFETY: AVX2 + FMA + F16C + AVX-VNNI verified at runtime.
        unsafe {
            q8_kernels::run_q8_0_vnni_gate_up_swiglu(
                gate_w, up_w, row_bytes, blocks, row_start, row_end, q8, out, out_stride,
            );
        }
        return true;
    }
    let _ = (
        gate_w, up_w, cols, row_start, row_end, q8_inputs, out, out_stride, balanced,
    );
    false
}

#[cfg(test)]
#[path = "raw_moe_simd_tests.rs"]
mod tests;
