//! Certified single-pass Q8_0 x Q8_1 AVX-VNNI (`dpbusd`) GEMM for CPU `balanced`.
//!
//! Uses offset-128 unsigned weight bytes (`w_u8 = w_i8 ^ 0x80`) packed in 8-row x
//! 4-column quads so every inner-loop step is a single `_mm256_dpbusd_avx_epi32`
//! (32 INT8 MACs/instruction), subtracting `128 * sum(x_i8)` once per 32-element block.
//! Activations are packed in block-major 6-token strips (`[strip][block][t]`) so the
//! zero-spill 1x6 microkernel streams both weights and activations sequentially in L1D.

use super::packed::{LANES, Packed, WeightBlock};
use crate::cpu::Q8_VALUES;
use std::arch::x86_64::*;

const STRIP: usize = 6;

/// One 32-element Q8_1 quantized activation block for AVX-VNNI `dpbusd`.
#[repr(align(32))]
#[derive(Clone, Copy, Default)]
pub(crate) struct Q8ActBlock {
    pub(crate) quads: [i32; 8],
    pub(crate) scale: f32,
    pub(crate) bias128: i32,
}

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn quantize_block(
    src: *const f32,
    sign_mask: __m256,
    ones_u8: __m256i,
    min_i8: __m256i,
    perm: __m256i,
) -> Q8ActBlock {
    let (v0, v1, v2, v3) = unsafe {
        (
            _mm256_loadu_ps(src),
            _mm256_loadu_ps(src.add(8)),
            _mm256_loadu_ps(src.add(16)),
            _mm256_loadu_ps(src.add(24)),
        )
    };
    let a0 = _mm256_andnot_ps(sign_mask, v0);
    let a1 = _mm256_andnot_ps(sign_mask, v1);
    let a2 = _mm256_andnot_ps(sign_mask, v2);
    let a3 = _mm256_andnot_ps(sign_mask, v3);
    let m = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
    let hi = _mm256_extractf128_ps::<1>(m);
    let lo = _mm256_castps256_ps128(m);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)));

    if amax == 0.0 || !amax.is_finite() {
        return Q8ActBlock::default();
    }
    let scale = amax * (1.0 / 127.0);
    let inv = _mm256_set1_ps(127.0 / amax);
    let r0 = _mm256_cvtps_epi32(_mm256_round_ps::<0x08>(_mm256_mul_ps(v0, inv)));
    let r1 = _mm256_cvtps_epi32(_mm256_round_ps::<0x08>(_mm256_mul_ps(v1, inv)));
    let r2 = _mm256_cvtps_epi32(_mm256_round_ps::<0x08>(_mm256_mul_ps(v2, inv)));
    let r3 = _mm256_cvtps_epi32(_mm256_round_ps::<0x08>(_mm256_mul_ps(v3, inv)));
    let packed = _mm256_packs_epi16(_mm256_packs_epi32(r0, r1), _mm256_packs_epi32(r2, r3));
    let ordered = _mm256_max_epi8(_mm256_permutevar8x32_epi32(packed, perm), min_i8);
    let mut dst = Q8ActBlock {
        quads: [0; 8],
        scale,
        bias128: 0,
    };
    unsafe { _mm256_store_si256(dst.quads.as_mut_ptr().cast(), ordered) };
    let sum8 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones_u8, ordered);
    let slo = _mm256_castsi256_si128(sum8);
    let shi = _mm256_extracti128_si256::<1>(sum8);
    let s4 = _mm_add_epi32(slo, shi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    dst.bias128 = _mm_cvtsi128_si32(s1) * 128;
    dst
}

/// Quantizes `count` token rows into block-major strips of width `STRIP` (`6`, tail `rem`):
/// layout is `[strip_idx][block][t_in_strip]`, keeping all tokens of a strip contiguous in L1D.
#[target_feature(enable = "avx2,avxvnni")]
pub(crate) unsafe fn prepare_q8_1(input: &[f32], columns: usize, out: &mut [Q8ActBlock]) {
    let blocks = columns / Q8_VALUES;
    let count = input.len() / columns;
    debug_assert_eq!(out.len(), count * blocks);
    let sign_mask = _mm256_set1_ps(-0.0);
    let ones_u8 = _mm256_set1_epi8(1);
    let min_i8 = _mm256_set1_epi8(-127);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    let mut t0 = 0;
    let mut out_off = 0;
    while t0 < count {
        let width = (count - t0).min(STRIP);
        for b in 0..blocks {
            for i in 0..width {
                let src = unsafe { input.as_ptr().add((t0 + i) * columns + b * Q8_VALUES) };
                out[out_off + b * width + i] =
                    unsafe { quantize_block(src, sign_mask, ones_u8, min_i8, perm) };
            }
        }
        out_off += blocks * width;
        t0 += width;
    }
}

/// Serial entry point for single-thread execution.
#[target_feature(enable = "avx2,avxvnni,f16c,fma")]
pub(in crate::cpu) unsafe fn project(packed: &Packed, input: &[f32], output: &mut [f32]) {
    let columns = packed.columns();
    let count = input.len() / columns;
    let mut act = vec![Q8ActBlock::default(); count * packed.blocks];
    unsafe {
        prepare_q8_1(input, columns, &mut act);
        project_groups(
            packed,
            &act,
            count,
            output.as_mut_ptr(),
            0,
            packed.rows.div_ceil(LANES),
        );
    }
}

/// Multithreaded worker entry point: computes output row groups `[first_group, end_group)`.
#[target_feature(enable = "avx2,avxvnni,f16c,fma")]
pub(crate) unsafe fn project_groups(
    packed: &Packed,
    act: &[Q8ActBlock],
    count: usize,
    output: *mut f32,
    first_group: usize,
    end_group: usize,
) {
    let groups = packed.rows.div_ceil(LANES);
    let end = end_group.min(groups);
    if count == 1 {
        let mut rg = first_group;
        while rg + 2 <= end {
            let sums = unsafe { decode_rows_2(packed, rg, act) };
            unsafe {
                store_group(output, packed.rows, rg * LANES, sums[0]);
                store_group(output, packed.rows, (rg + 1) * LANES, sums[1]);
            }
            rg += 2;
        }
        while rg < end {
            let [sum] = unsafe { decode_rows::<1>(packed, rg, act) };
            unsafe { store_group(output, packed.rows, rg * LANES, sum) };
            rg += 1;
        }
        return;
    }

    let blocks = packed.blocks;
    let mut rg = first_group;
    while rg + 2 <= end {
        let w0 = unsafe { packed.weights.as_ptr().add(rg * blocks) };
        let w1 = unsafe { packed.weights.as_ptr().add((rg + 1) * blocks) };
        let s0 = unsafe { packed.scales.as_ptr().add(rg * blocks) };
        let s1 = unsafe { packed.scales.as_ptr().add((rg + 1) * blocks) };
        let mut t0 = 0;
        let mut a_off = 0;
        while t0 + STRIP <= count {
            unsafe {
                kernel_2x::<STRIP>(
                    w0,
                    w1,
                    s0,
                    s1,
                    blocks,
                    act.as_ptr().add(a_off),
                    t0,
                    packed.rows,
                    rg,
                    output,
                )
            };
            a_off += blocks * STRIP;
            t0 += STRIP;
        }
        let rem = count - t0;
        if rem > 0 {
            let ap = unsafe { act.as_ptr().add(a_off) };
            match rem {
                5 => unsafe {
                    kernel_2x::<5>(w0, w1, s0, s1, blocks, ap, t0, packed.rows, rg, output)
                },
                4 => unsafe {
                    kernel_2x::<4>(w0, w1, s0, s1, blocks, ap, t0, packed.rows, rg, output)
                },
                3 => unsafe {
                    kernel_2x::<3>(w0, w1, s0, s1, blocks, ap, t0, packed.rows, rg, output)
                },
                2 => unsafe {
                    kernel_2x::<2>(w0, w1, s0, s1, blocks, ap, t0, packed.rows, rg, output)
                },
                1 => unsafe {
                    kernel_2x::<1>(w0, w1, s0, s1, blocks, ap, t0, packed.rows, rg, output)
                },
                _ => unreachable!(),
            }
        }
        rg += 2;
    }
    while rg < end {
        let w = unsafe { packed.weights.as_ptr().add(rg * blocks) };
        let s = unsafe { packed.scales.as_ptr().add(rg * blocks) };
        let mut t0 = 0;
        let mut a_off = 0;
        while t0 + STRIP <= count {
            unsafe {
                kernel_1x::<STRIP>(
                    w,
                    s,
                    blocks,
                    act.as_ptr().add(a_off),
                    t0,
                    packed.rows,
                    rg,
                    output,
                )
            };
            a_off += blocks * STRIP;
            t0 += STRIP;
        }
        let rem = count - t0;
        if rem > 0 {
            let ap = unsafe { act.as_ptr().add(a_off) };
            match rem {
                5 => unsafe { kernel_1x::<5>(w, s, blocks, ap, t0, packed.rows, rg, output) },
                4 => unsafe { kernel_1x::<4>(w, s, blocks, ap, t0, packed.rows, rg, output) },
                3 => unsafe { kernel_1x::<3>(w, s, blocks, ap, t0, packed.rows, rg, output) },
                2 => unsafe { kernel_1x::<2>(w, s, blocks, ap, t0, packed.rows, rg, output) },
                1 => unsafe { kernel_1x::<1>(w, s, blocks, ap, t0, packed.rows, rg, output) },
                _ => unreachable!(),
            }
        }
        rg += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,avxvnni,f16c,fma")]
unsafe fn decode_rows_2(packed: &Packed, first_rg: usize, act: &[Q8ActBlock]) -> [__m256; 2] {
    let blocks = packed.blocks;
    let w0 = unsafe { packed.weights.as_ptr().add(first_rg * blocks) };
    let w1 = unsafe { packed.weights.as_ptr().add((first_rg + 1) * blocks) };
    let s0 = unsafe { packed.scales.as_ptr().add(first_rg * blocks) };
    let s1 = unsafe { packed.scales.as_ptr().add((first_rg + 1) * blocks) };
    let mut f0 = _mm256_setzero_ps();
    let mut f1 = _mm256_setzero_ps();

    for (b, ab) in act[..blocks].iter().enumerate() {
        let p0 = unsafe { (*w0.add(b)).0.as_ptr() };
        let p1 = unsafe { (*w1.add(b)).0.as_ptr() };
        let mut a0_e = _mm256_setzero_si256();
        let mut a0_o = _mm256_setzero_si256();
        let mut a1_e = _mm256_setzero_si256();
        let mut a1_o = _mm256_setzero_si256();
        for pair in 0..4 {
            let ge = pair * 2;
            let go = ge + 1;
            let xve = _mm256_set1_epi32(ab.quads[ge]);
            let xvo = _mm256_set1_epi32(ab.quads[go]);
            let w0e = unsafe { _mm256_load_si256(p0.add(ge * 32).cast()) };
            let w1e = unsafe { _mm256_load_si256(p1.add(ge * 32).cast()) };
            let w0o = unsafe { _mm256_load_si256(p0.add(go * 32).cast()) };
            let w1o = unsafe { _mm256_load_si256(p1.add(go * 32).cast()) };
            a0_e = _mm256_dpbusd_avx_epi32(a0_e, w0e, xve);
            a1_e = _mm256_dpbusd_avx_epi32(a1_e, w1e, xve);
            a0_o = _mm256_dpbusd_avx_epi32(a0_o, w0o, xvo);
            a1_o = _mm256_dpbusd_avx_epi32(a1_o, w1o, xvo);
        }
        let bias = _mm256_set1_epi32(ab.bias128);
        let xscale = _mm256_set1_ps(ab.scale);
        let dot0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_add_epi32(a0_e, a0_o), bias));
        let dot1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_add_epi32(a1_e, a1_o), bias));
        let ws0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(s0.add(b).cast()) });
        let ws1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(s1.add(b).cast()) });
        f0 = _mm256_fmadd_ps(dot0, _mm256_mul_ps(ws0, xscale), f0);
        f1 = _mm256_fmadd_ps(dot1, _mm256_mul_ps(ws1, xscale), f1);
    }
    [f0, f1]
}

#[inline]
#[target_feature(enable = "avx2,avxvnni,f16c,fma")]
unsafe fn decode_rows<const R: usize>(
    packed: &Packed,
    first_rg: usize,
    act: &[Q8ActBlock],
) -> [__m256; R] {
    let blocks = packed.blocks;
    let w_ptrs: [*const WeightBlock; R] =
        std::array::from_fn(|r| unsafe { packed.weights.as_ptr().add((first_rg + r) * blocks) });
    let s_ptrs: [*const [u16; LANES]; R] =
        std::array::from_fn(|r| unsafe { packed.scales.as_ptr().add((first_rg + r) * blocks) });
    let mut fsums = [_mm256_setzero_ps(); R];

    for (b, ab) in act[..blocks].iter().enumerate() {
        let mut accs = [_mm256_setzero_si256(); R];
        for g in 0..8 {
            let xv = _mm256_set1_epi32(ab.quads[g]);
            for r in 0..R {
                let wp = unsafe { (*w_ptrs[r].add(b)).0.as_ptr().add(g * 32) };
                let wv = unsafe { _mm256_load_si256(wp.cast()) };
                accs[r] = _mm256_dpbusd_avx_epi32(accs[r], wv, xv);
            }
        }
        let bias = _mm256_set1_epi32(ab.bias128);
        let xscale = _mm256_set1_ps(ab.scale);
        for r in 0..R {
            let dot = _mm256_cvtepi32_ps(_mm256_sub_epi32(accs[r], bias));
            let ws = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(s_ptrs[r].add(b).cast()) });
            fsums[r] = _mm256_fmadd_ps(dot, _mm256_mul_ps(ws, xscale), fsums[r]);
        }
    }
    fsums
}

// 2xT microkernel (16 rows x 6 tokens = 12 independent dpbusd chains to saturate
// both 5-cycle vpdpbusd ports at 64 MACs/cycle, with contiguous L1D strips!).
#[inline]
#[target_feature(enable = "avx2,avxvnni,f16c,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_2x<const T: usize>(
    w0_ptr: *const WeightBlock,
    w1_ptr: *const WeightBlock,
    s0_ptr: *const [u16; LANES],
    s1_ptr: *const [u16; LANES],
    blocks: usize,
    strip: *const Q8ActBlock,
    t0: usize,
    rows: usize,
    rg: usize,
    output: *mut f32,
) {
    let mut f0 = [_mm256_setzero_ps(); T];
    let mut f1 = [_mm256_setzero_ps(); T];
    for b in 0..blocks {
        let mut a0 = [_mm256_setzero_si256(); T];
        let mut a1 = [_mm256_setzero_si256(); T];
        let p0 = unsafe { (*w0_ptr.add(b)).0.as_ptr() };
        let p1 = unsafe { (*w1_ptr.add(b)).0.as_ptr() };
        let ap = unsafe { strip.add(b * T) };
        for g in 0..8 {
            let wv0 = unsafe { _mm256_load_si256(p0.add(g * 32).cast()) };
            let wv1 = unsafe { _mm256_load_si256(p1.add(g * 32).cast()) };
            for i in 0..T {
                let xv = _mm256_set1_epi32(unsafe { (*ap.add(i)).quads[g] });
                a0[i] = _mm256_dpbusd_avx_epi32(a0[i], wv0, xv);
                a1[i] = _mm256_dpbusd_avx_epi32(a1[i], wv1, xv);
            }
        }
        let ws0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(s0_ptr.add(b).cast()) });
        let ws1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(s1_ptr.add(b).cast()) });
        for i in 0..T {
            let ab = unsafe { &*ap.add(i) };
            let bias = _mm256_set1_epi32(ab.bias128);
            let xs = _mm256_set1_ps(ab.scale);
            let d0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a0[i], bias));
            let d1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a1[i], bias));
            f0[i] = _mm256_fmadd_ps(d0, _mm256_mul_ps(ws0, xs), f0[i]);
            f1[i] = _mm256_fmadd_ps(d1, _mm256_mul_ps(ws1, xs), f1[i]);
        }
    }
    for i in 0..T {
        let dst = unsafe { output.add((t0 + i) * rows) };
        unsafe {
            store_group(dst, rows, rg * LANES, f0[i]);
            store_group(dst, rows, (rg + 1) * LANES, f1[i]);
        }
    }
}

// Zero-spill 1xT microkernel for odd tail row-groups.
#[inline]
#[target_feature(enable = "avx2,avxvnni,f16c,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_1x<const T: usize>(
    w_ptr: *const WeightBlock,
    s_ptr: *const [u16; LANES],
    blocks: usize,
    strip: *const Q8ActBlock,
    t0: usize,
    rows: usize,
    rg: usize,
    output: *mut f32,
) {
    let mut f = [_mm256_setzero_ps(); T];
    for b in 0..blocks {
        let mut a = [_mm256_setzero_si256(); T];
        let wp = unsafe { (*w_ptr.add(b)).0.as_ptr() };
        let ap = unsafe { strip.add(b * T) };
        for g in 0..8 {
            let wv = unsafe { _mm256_load_si256(wp.add(g * 32).cast()) };
            for (i, acc) in a.iter_mut().enumerate() {
                let xv = _mm256_set1_epi32(unsafe { (*ap.add(i)).quads[g] });
                *acc = _mm256_dpbusd_avx_epi32(*acc, wv, xv);
            }
        }
        let ws = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(s_ptr.add(b).cast()) });
        for (i, (acc, sum)) in a.iter().zip(f.iter_mut()).enumerate() {
            let ab = unsafe { &*ap.add(i) };
            let dot = _mm256_cvtepi32_ps(_mm256_sub_epi32(*acc, _mm256_set1_epi32(ab.bias128)));
            *sum = _mm256_fmadd_ps(dot, _mm256_mul_ps(ws, _mm256_set1_ps(ab.scale)), *sum);
        }
    }
    for (i, &sum) in f.iter().enumerate() {
        unsafe { store_group(output.add((t0 + i) * rows), rows, rg * LANES, sum) };
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_group(output: *mut f32, rows: usize, first: usize, value: __m256) {
    let valid = (rows - first).min(LANES);
    if valid == LANES {
        unsafe { _mm256_storeu_ps(output.add(first), value) };
    } else {
        let mut tail = [0.0; LANES];
        unsafe { _mm256_storeu_ps(tail.as_mut_ptr(), value) };
        for (i, &v) in tail[..valid].iter().enumerate() {
            unsafe { *output.add(first + i) = v };
        }
    }
}

#[cfg(test)]
mod tests;
