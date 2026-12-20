//! Ordered F32 numerical primitives shared by the CPU model adapters.

pub(crate) mod hyper;
#[cfg(all(test, feature = "cuda"))]
pub(crate) mod portable;
#[cfg(target_arch = "x86_64")]
pub(crate) mod simd_ops;

#[inline]
pub(crate) fn rotary_pair(angle: f32) -> (f32, f32) {
    angle.sin_cos()
}

pub(crate) fn f32_at(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes.try_into().expect("four bytes per F32 value"))
}

pub(crate) fn half(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exponent = (u32::from(bits) >> 10) & 31;
    let mantissa = u32::from(bits) & 1023;
    match exponent {
        0 if mantissa != 0 => {
            let value = mantissa as f32 * (1.0 / 16_777_216.0);
            f32::from_bits(sign | value.to_bits())
        }
        0 => f32::from_bits(sign),
        31 => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |sum, (&a, &b)| sum + a * b)
}

pub(crate) fn rms_norm(x: &[f32], weight: &[f32], epsilon: f32, dst: &mut [f32]) {
    let scale = rms_scale(x, epsilon);
    for ((value, &x), &weight) in dst.iter_mut().zip(x).zip(weight) {
        *value = x * scale * weight;
    }
}

pub(crate) fn rms_norm_in_place(x: &mut [f32], weight: &[f32], epsilon: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let scale = rms_scale(x, epsilon);
    for (value, &w) in x.iter_mut().zip(weight) {
        *value = *value * scale * w;
    }
}

pub(crate) fn rms_norm_heads(x: &mut [f32], weight: &[f32], epsilon: f32) {
    for head in x.chunks_exact_mut(weight.len()) {
        rms_norm_in_place(head, weight, epsilon);
    }
}

fn rms_scale(x: &[f32], epsilon: f32) -> f32 {
    (dot(x, x) / x.len() as f32 + epsilon).sqrt().recip()
}

/// Rotary embedding in split-half order: pair i with i + head_width / 2.
pub(crate) fn rope(x: &mut [f32], rotations: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(rotations.len() * 2) {
        let (left, right) = head.split_at_mut(rotations.len());
        for ((a, b), &(sin, cos)) in left.iter_mut().zip(right).zip(rotations) {
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
    }
}

pub(crate) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        total += *v;
    }
    for v in x {
        *v /= total;
    }
}

pub(crate) fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (gate, &up) in gate.iter_mut().zip(up) {
        *gate = (*gate / (1.0 + (-*gate).exp())) * up;
    }
}

pub(crate) fn add_in_place(dst: &mut [f32], src: &[f32]) {
    for (dst, &src) in dst.iter_mut().zip(src) {
        *dst += src;
    }
}
