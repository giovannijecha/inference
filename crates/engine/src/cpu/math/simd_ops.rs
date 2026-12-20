//! AVX2 + FMA vectorized transcendental and elementwise primitives for CPU `balanced`.

use std::arch::x86_64::*;

/// Vectorized `exp(x)` on 8 f32 lanes using Cody-Waite range reduction and a
/// degree-5 minimax polynomial (< 3e-7 relative error across `[-80, 80]`).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp_ps_avx2(x: __m256) -> __m256 {
    let lo = _mm256_set1_ps(-88.376_26);
    let hi = _mm256_set1_ps(88.376_26);
    let x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_4);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);
    let n = _mm256_round_ps::<0x08>(_mm256_mul_ps(x, log2e));
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));
    let mut p = _mm256_set1_ps(1.987_569_1e-4);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_6e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0e-1));
    let poly = _mm256_fmadd_ps(
        p,
        _mm256_mul_ps(r, r),
        _mm256_add_ps(r, _mm256_set1_ps(1.0)),
    );
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(n),
        _mm256_set1_epi32(127),
    )));
    _mm256_mul_ps(poly, pow2n)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
    _mm_cvtss_f32(s1)
}

/// AVX2 + FMA in-place softmax over arbitrary length.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn softmax_avx2(x: &mut [f32]) {
    let len = x.len();
    if len == 0 {
        return;
    }
    let ptr = x.as_mut_ptr();
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        vmax = _mm256_max_ps(vmax, unsafe { _mm256_loadu_ps(ptr.add(i)) });
        i += 8;
    }
    let hi = _mm256_extractf128_ps::<1>(vmax);
    let lo = _mm256_castps256_ps128(vmax);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
    let mut max = _mm_cvtss_f32(m1);
    while i < len {
        max = max.max(x[i]);
        i += 1;
    }

    let vmax = _mm256_set1_ps(max);
    let mut vsum = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let e = unsafe { exp_ps_avx2(_mm256_sub_ps(v, vmax)) };
        unsafe { _mm256_storeu_ps(ptr.add(i), e) };
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut total = unsafe { hsum256_ps(vsum) };
    while i < len {
        let e = (x[i] - max).exp();
        x[i] = e;
        total += e;
        i += 1;
    }

    let inv = total.recip();
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        unsafe { _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(v, vinv)) };
        i += 8;
    }
    while i < len {
        x[i] *= inv;
        i += 1;
    }
}

/// AVX2 + FMA SwiGLU: `gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn swiglu_avx2(gate: &mut [f32], up: &[f32]) {
    let len = gate.len().min(up.len());
    let g_ptr = gate.as_mut_ptr();
    let u_ptr = up.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= len {
        let g = unsafe { _mm256_loadu_ps(g_ptr.add(i)) };
        let u = unsafe { _mm256_loadu_ps(u_ptr.add(i)) };
        let e = unsafe { exp_ps_avx2(_mm256_sub_ps(zero, g)) };
        let silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
        unsafe { _mm256_storeu_ps(g_ptr.add(i), _mm256_mul_ps(silu, u)) };
        i += 8;
    }
    while i < len {
        let g = gate[i];
        gate[i] = (g / (1.0 + (-g).exp())) * up[i];
        i += 1;
    }
}

/// AVX2 + FMA RMSNorm into `dst`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rms_norm_avx2(x: &[f32], weight: &[f32], epsilon: f32, dst: &mut [f32]) {
    let len = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut sq = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(xp.add(i)) };
        sq = _mm256_fmadd_ps(v, v, sq);
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(sq) };
    while i < len {
        sum += x[i] * x[i];
        i += 1;
    }
    let scale = (sum / len as f32 + epsilon).sqrt().recip();
    let vs = _mm256_set1_ps(scale);
    i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(xp.add(i)) };
        let w = unsafe { _mm256_loadu_ps(wp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_mul_ps(v, vs), w)) };
        i += 8;
    }
    while i < len {
        dst[i] = x[i] * scale * weight[i];
        i += 1;
    }
}

/// AVX2 + FMA fused in-place `branch = rms_norm(branch, weight); input += branch`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rms_norm_residual_avx2(
    input: &mut [f32],
    branch: &mut [f32],
    weight: &[f32],
    epsilon: f32,
) {
    let len = branch.len();
    let bp = branch.as_mut_ptr();
    let wp = weight.as_ptr();
    let ip = input.as_mut_ptr();
    let mut sq = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(bp.add(i)) };
        sq = _mm256_fmadd_ps(v, v, sq);
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(sq) };
    while i < len {
        sum += branch[i] * branch[i];
        i += 1;
    }
    let scale = (sum / len as f32 + epsilon).sqrt().recip();
    let vs = _mm256_set1_ps(scale);
    i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(bp.add(i)) };
        let w = unsafe { _mm256_loadu_ps(wp.add(i)) };
        let norm = _mm256_mul_ps(_mm256_mul_ps(v, vs), w);
        unsafe { _mm256_storeu_ps(bp.add(i), norm) };
        let inp = unsafe { _mm256_loadu_ps(ip.add(i)) };
        unsafe { _mm256_storeu_ps(ip.add(i), _mm256_add_ps(inp, norm)) };
        i += 8;
    }
    while i < len {
        let norm = branch[i] * scale * weight[i];
        branch[i] = norm;
        input[i] += norm;
        i += 1;
    }
}

/// AVX2 + FMA in-place vector addition `dst[i] += src[i]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn add_in_place_avx2(dst: &mut [f32], src: &[f32]) {
    let len = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    while i + 8 <= len {
        let a = unsafe { _mm256_loadu_ps(dp.add(i)) };
        let b = unsafe { _mm256_loadu_ps(sp.add(i)) };
        unsafe { _mm256_storeu_ps(dp.add(i), _mm256_add_ps(a, b)) };
        i += 8;
    }
    while i < len {
        dst[i] += src[i];
        i += 1;
    }
}

/// AVX2 + FMA Gated DeltaNet state update for one head (`vd % 8 == 0`).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn deltanet_step_avx2(
    s_mat: &mut [f32],
    k_normed: &[f32],
    q_normed: &[f32],
    v_raw: &[f32],
    decay: f32,
    beta: f32,
    kd: usize,
    vd: usize,
    kv_mem: &mut [f32],
    y_head: &mut [f32],
) {
    let vdecay = _mm256_set1_ps(decay);
    let vbeta = _mm256_set1_ps(beta);
    kv_mem[..vd].fill(0.0);
    for (i, &ki) in k_normed[..kd].iter().enumerate() {
        let vk = _mm256_set1_ps(ki);
        let sp = unsafe { s_mat.as_mut_ptr().add(i * vd) };
        let kp = kv_mem.as_mut_ptr();
        let mut j = 0;
        while j + 8 <= vd {
            let s = _mm256_mul_ps(unsafe { _mm256_loadu_ps(sp.add(j)) }, vdecay);
            unsafe { _mm256_storeu_ps(sp.add(j), s) };
            let m = unsafe { _mm256_loadu_ps(kp.add(j)) };
            unsafe { _mm256_storeu_ps(kp.add(j), _mm256_fmadd_ps(s, vk, m)) };
            j += 8;
        }
    }
    // Reuse kv_mem to store delta[j] = (v_raw[j] - kv_mem[j]) * beta.
    {
        let vp = v_raw.as_ptr();
        let kp = kv_mem.as_mut_ptr();
        let mut j = 0;
        while j + 8 <= vd {
            let v = unsafe { _mm256_loadu_ps(vp.add(j)) };
            let m = unsafe { _mm256_loadu_ps(kp.add(j)) };
            unsafe { _mm256_storeu_ps(kp.add(j), _mm256_mul_ps(_mm256_sub_ps(v, m), vbeta)) };
            j += 8;
        }
    }
    y_head[..vd].fill(0.0);
    for i in 0..kd {
        let vk = _mm256_set1_ps(k_normed[i]);
        let vq = _mm256_set1_ps(q_normed[i]);
        let sp = unsafe { s_mat.as_mut_ptr().add(i * vd) };
        let dp = kv_mem.as_ptr();
        let yp = y_head.as_mut_ptr();
        let mut j = 0;
        while j + 8 <= vd {
            let s = unsafe { _mm256_loadu_ps(sp.add(j)) };
            let d = unsafe { _mm256_loadu_ps(dp.add(j)) };
            let s_new = _mm256_fmadd_ps(vk, d, s);
            unsafe { _mm256_storeu_ps(sp.add(j), s_new) };
            let y = unsafe { _mm256_loadu_ps(yp.add(j)) };
            unsafe { _mm256_storeu_ps(yp.add(j), _mm256_fmadd_ps(s_new, vq, y)) };
            j += 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_and_softmax_avx2_match_scalar_within_1e6() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let mut a: Vec<f32> = (-200..200).map(|i| i as f32 * 0.07).collect();
        let mut b = a.clone();
        crate::cpu::math::softmax(&mut a);
        unsafe { softmax_avx2(&mut b) };
        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-6, "softmax_avx2 max_diff={max_diff}");

        let mut g1: Vec<f32> = (-128..128).map(|i| i as f32 * 0.1).collect();
        let mut g2 = g1.clone();
        let up: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.03).collect();
        crate::cpu::math::swiglu(&mut g1, &up);
        unsafe { swiglu_avx2(&mut g2, &up) };
        let max_s = g1
            .iter()
            .zip(&g2)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_s <= 1e-5, "swiglu_avx2 max_diff={max_s}");
    }
}
