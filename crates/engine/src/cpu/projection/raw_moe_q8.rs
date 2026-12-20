//! AVX-VNNI (`_mm256_dpbusd_avx_epi32`) multi-token (`1..=4`) raw-GGUF `Q8_0`
//! kernels for CPU-executed Host-RAM MoE layers, including fused `gate+up+SwiGLU`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::Q8RowBlock;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    _mm_cvtsi128_si32(s1)
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn run_q8_0_vnni(
    weights: &[u8],
    row_bytes: usize,
    blocks: usize,
    row_start: usize,
    row_end: usize,
    q8_inputs: &[&[Q8RowBlock]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = q8_inputs.len();
    let flip = _mm256_set1_epi8(-128_i8);
    let zero = _mm256_setzero_si256();
    let mut r = row_start;
    if glen == 1 {
        let q8 = q8_inputs[0];
        while r + 4 <= row_end {
            let p0 = unsafe { weights.as_ptr().add(r * row_bytes) };
            let p1 = unsafe { p0.add(row_bytes) };
            let p2 = unsafe { p1.add(row_bytes) };
            let p3 = unsafe { p2.add(row_bytes) };
            let mut acc = _mm_setzero_ps();
            for b in 0..blocks {
                let off = b * 34;
                if b + 2 < blocks {
                    let pf = off + 68;
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(p0.add(pf).cast());
                        _mm_prefetch::<_MM_HINT_T0>(p1.add(pf).cast());
                        _mm_prefetch::<_MM_HINT_T0>(p2.add(pf).cast());
                        _mm_prefetch::<_MM_HINT_T0>(p3.add(pf).cast());
                    }
                }
                let b0 = unsafe { p0.add(off) };
                let b1 = unsafe { p1.add(off) };
                let b2 = unsafe { p2.add(off) };
                let b3 = unsafe { p3.add(off) };
                let d16 = _mm_setr_epi16(
                    unsafe { *(b0 as *const i16) },
                    unsafe { *(b1 as *const i16) },
                    unsafe { *(b2 as *const i16) },
                    unsafe { *(b3 as *const i16) },
                    0,
                    0,
                    0,
                    0,
                );
                let dv = _mm_cvtph_ps(d16);
                let xb = unsafe { q8.get_unchecked(b) };
                let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                let q0 = _mm256_dpbusd_avx_epi32(
                    zero,
                    _mm256_xor_si256(unsafe { _mm256_loadu_si256(b0.add(2).cast()) }, flip),
                    x_i8,
                );
                let q1 = _mm256_dpbusd_avx_epi32(
                    zero,
                    _mm256_xor_si256(unsafe { _mm256_loadu_si256(b1.add(2).cast()) }, flip),
                    x_i8,
                );
                let q2 = _mm256_dpbusd_avx_epi32(
                    zero,
                    _mm256_xor_si256(unsafe { _mm256_loadu_si256(b2.add(2).cast()) }, flip),
                    x_i8,
                );
                let q3 = _mm256_dpbusd_avx_epi32(
                    zero,
                    _mm256_xor_si256(unsafe { _mm256_loadu_si256(b3.add(2).cast()) }, flip),
                    x_i8,
                );
                let h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(q0, q1), _mm256_hadd_epi32(q2, q3));
                let sum4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256::<1>(h0123),
                );
                let dot4 = _mm_cvtepi32_ps(_mm_sub_epi32(sum4, _mm_set1_epi32(xb.bias128)));
                acc = _mm_fmadd_ps(_mm_mul_ps(dv, _mm_set1_ps(xb.scale)), dot4, acc);
            }
            unsafe { _mm_storeu_ps(out.as_mut_ptr().add(r), acc) };
            r += 4;
        }
    }
    while r + 4 <= row_end {
        let p0 = unsafe { weights.as_ptr().add(r * row_bytes) };
        let p1 = unsafe { p0.add(row_bytes) };
        let p2 = unsafe { p1.add(row_bytes) };
        let p3 = unsafe { p2.add(row_bytes) };
        let mut acc = [_mm_setzero_ps(); 4];
        for b in 0..blocks {
            let off = b * 34;
            let b0 = unsafe { p0.add(off) };
            let b1 = unsafe { p1.add(off) };
            let b2 = unsafe { p2.add(off) };
            let b3 = unsafe { p3.add(off) };
            let d16 = _mm_setr_epi16(
                unsafe { *(b0 as *const i16) },
                unsafe { *(b1 as *const i16) },
                unsafe { *(b2 as *const i16) },
                unsafe { *(b3 as *const i16) },
                0,
                0,
                0,
                0,
            );
            let dv = _mm_cvtph_ps(d16);
            let w0 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(b0.add(2).cast()) }, flip);
            let w1 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(b1.add(2).cast()) }, flip);
            let w2 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(b2.add(2).cast()) }, flip);
            let w3 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(b3.add(2).cast()) }, flip);
            for (gi, acc_gi) in acc.iter_mut().enumerate().take(glen) {
                let xb = unsafe { q8_inputs[gi].get_unchecked(b) };
                let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                let q0 = _mm256_dpbusd_avx_epi32(zero, w0, x_i8);
                let q1 = _mm256_dpbusd_avx_epi32(zero, w1, x_i8);
                let q2 = _mm256_dpbusd_avx_epi32(zero, w2, x_i8);
                let q3 = _mm256_dpbusd_avx_epi32(zero, w3, x_i8);
                let h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(q0, q1), _mm256_hadd_epi32(q2, q3));
                let sum4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256::<1>(h0123),
                );
                let dot4 = _mm_cvtepi32_ps(_mm_sub_epi32(sum4, _mm_set1_epi32(xb.bias128)));
                *acc_gi = _mm_fmadd_ps(_mm_mul_ps(dv, _mm_set1_ps(xb.scale)), dot4, *acc_gi);
            }
        }
        let mut tmp = [0.0_f32; 4];
        for (gi, &v) in acc.iter().enumerate().take(glen) {
            unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), v) };
            let o = gi * out_stride + r;
            out[o] = tmp[0];
            out[o + 1] = tmp[1];
            out[o + 2] = tmp[2];
            out[o + 3] = tmp[3];
        }
        r += 4;
    }
    while r < row_end {
        let row = unsafe { weights.as_ptr().add(r * row_bytes) };
        let mut acc = [0.0_f32; 4];
        for b in 0..blocks {
            let bp = unsafe { row.add(b * 34) };
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(unsafe {
                *(bp as *const u16)
            }))));
            let w_u8 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(bp.add(2).cast()) }, flip);
            for (gi, acc_gi) in acc.iter_mut().enumerate().take(glen) {
                let xb = unsafe { q8_inputs[gi].get_unchecked(b) };
                let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                let dp = _mm256_dpbusd_avx_epi32(zero, w_u8, x_i8);
                let dot = unsafe { hsum256_epi32(dp) } - xb.bias128;
                *acc_gi += (d * xb.scale) * (dot as f32);
            }
        }
        for (gi, &v) in acc.iter().enumerate().take(glen) {
            out[gi * out_stride + r] = v;
        }
        r += 1;
    }
}

/// Fused `gate + up + SwiGLU` single-pass AVX-VNNI kernel for raw `Q8_0` experts.
/// Loads each `Q8RowBlock` activation once across 2 gate rows + 2 up rows, writing
/// `silu(gate) * up` directly into `out` without touching the separate `up` buffer.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub(super) unsafe fn run_q8_0_vnni_gate_up_swiglu(
    gate_w: &[u8],
    up_w: &[u8],
    row_bytes: usize,
    blocks: usize,
    row_start: usize,
    row_end: usize,
    q8_inputs: &[&[Q8RowBlock]],
    out: &mut [f32],
    out_stride: usize,
) {
    let glen = q8_inputs.len();
    let flip = _mm256_set1_epi8(-128_i8);
    let zero = _mm256_setzero_si256();
    let mut r = row_start;
    while r + 2 <= row_end {
        let g0 = unsafe { gate_w.as_ptr().add(r * row_bytes) };
        let g1 = unsafe { g0.add(row_bytes) };
        let u0 = unsafe { up_w.as_ptr().add(r * row_bytes) };
        let u1 = unsafe { u0.add(row_bytes) };
        // Lanes [0,1] = gate rows (r, r+1); lanes [2,3] = up rows (r, r+1).
        let mut acc = [_mm_setzero_ps(); 4];
        for b in 0..blocks {
            let off = b * 34;
            if b + 2 < blocks {
                let pf = off + 68;
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(g0.add(pf).cast());
                    _mm_prefetch::<_MM_HINT_T0>(g1.add(pf).cast());
                    _mm_prefetch::<_MM_HINT_T0>(u0.add(pf).cast());
                    _mm_prefetch::<_MM_HINT_T0>(u1.add(pf).cast());
                }
            }
            let bg0 = unsafe { g0.add(off) };
            let bg1 = unsafe { g1.add(off) };
            let bu0 = unsafe { u0.add(off) };
            let bu1 = unsafe { u1.add(off) };
            let d16 = _mm_setr_epi16(
                unsafe { *(bg0 as *const i16) },
                unsafe { *(bg1 as *const i16) },
                unsafe { *(bu0 as *const i16) },
                unsafe { *(bu1 as *const i16) },
                0,
                0,
                0,
                0,
            );
            let dv = _mm_cvtph_ps(d16);
            let wg0 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(bg0.add(2).cast()) }, flip);
            let wg1 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(bg1.add(2).cast()) }, flip);
            let wu0 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(bu0.add(2).cast()) }, flip);
            let wu1 = _mm256_xor_si256(unsafe { _mm256_loadu_si256(bu1.add(2).cast()) }, flip);
            for (gi, acc_gi) in acc.iter_mut().enumerate().take(glen) {
                let xb = unsafe { q8_inputs[gi].get_unchecked(b) };
                let x_i8 = unsafe { _mm256_load_si256(xb.qs.as_ptr().cast()) };
                let q0 = _mm256_dpbusd_avx_epi32(zero, wg0, x_i8);
                let q1 = _mm256_dpbusd_avx_epi32(zero, wg1, x_i8);
                let q2 = _mm256_dpbusd_avx_epi32(zero, wu0, x_i8);
                let q3 = _mm256_dpbusd_avx_epi32(zero, wu1, x_i8);
                let h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(q0, q1), _mm256_hadd_epi32(q2, q3));
                let sum4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256::<1>(h0123),
                );
                let dot4 = _mm_cvtepi32_ps(_mm_sub_epi32(sum4, _mm_set1_epi32(xb.bias128)));
                *acc_gi = _mm_fmadd_ps(_mm_mul_ps(dv, _mm_set1_ps(xb.scale)), dot4, *acc_gi);
            }
        }
        let mut tmp = [0.0_f32; 4];
        for (gi, &v) in acc.iter().enumerate().take(glen) {
            unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), v) };
            let o = gi * out_stride + r;
            out[o] = (tmp[0] / (1.0 + (-tmp[0]).exp())) * tmp[2];
            out[o + 1] = (tmp[1] / (1.0 + (-tmp[1]).exp())) * tmp[3];
        }
        r += 2;
    }
    if r < row_end {
        let mut g_tail = [0.0_f32; 4];
        let mut u_tail = [0.0_f32; 4];
        unsafe {
            run_q8_0_vnni(
                gate_w,
                row_bytes,
                blocks,
                r,
                row_end,
                q8_inputs,
                &mut g_tail,
                1,
            );
            run_q8_0_vnni(
                up_w,
                row_bytes,
                blocks,
                r,
                row_end,
                q8_inputs,
                &mut u_tail,
                1,
            );
        }
        for gi in 0..glen {
            let g = g_tail[gi];
            out[gi * out_stride + r] = (g / (1.0 + (-g).exp())) * u_tail[gi];
        }
    }
}
