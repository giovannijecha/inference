//! A range-reduced exponential with a specified arithmetic order on CPU and CUDA.

const LN2_HIGH: f32 = f32::from_bits(0x3f31_7200);
const LN2_LOW: f32 = 1.428_606_8e-6;

/// The polynomial is evaluated with explicit round-to-nearest FMA. Scaling
/// the result across the normal/subnormal boundary uses one final rounding.
pub(crate) fn exp(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > 89.0 {
        return f32::INFINITY;
    }
    if x < -104.0 {
        return 0.0;
    }
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(LN2_HIGH, x);
    let r = (-n).mul_add(LN2_LOW, r);
    let mut p = 1.0_f32 / 5040.0;
    for coefficient in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p.mul_add(r, coefficient);
    }
    let n = n as i32;
    if n < -126 {
        (p * pow2(n + 24)) * pow2(-24)
    } else if n > 127 {
        (p * pow2(n - 127)) * pow2(127)
    } else {
        p * pow2(n)
    }
}

#[inline]
fn pow2(exp: i32) -> f32 {
    debug_assert!((-126..=127).contains(&exp));
    f32::from_bits(((exp + 127) as u32) << 23)
}

/// Higher-precision reference for the same range reduction. Its polynomial
/// remainder over [-ln(2)/2, ln(2)/2] is below a double-precision ULP.
pub(crate) fn exp_wide(x: f32) -> f32 {
    if !(-104.0..=89.0).contains(&x) {
        return exp(x);
    }
    let x = f64::from(x);
    let n = (x * std::f64::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(0.6931471803691238, x);
    let r = (-n).mul_add(1.9082149292705877e-10, r);
    let mut p = 1.0_f64 / 479001600.0;
    for coefficient in [
        1.0 / 39916800.0,
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p.mul_add(r, coefficient);
    }
    let scale = f64::from_bits(((n as i32 + 1023) as u64) << 52);
    (p * scale) as f32
}

// Pairs are the nearest F32 value of 2^(i/16) and its F32 remainder.
// The entries were generated from the Taylor series with fixed-point
// arithmetic; the table is a numerical constant, not a learned fixture.
const SIXTEENTHS: [(u32, u32); 16] = [
    (0x3f800000, 0x00000000),
    (0x3f85aac3, 0x334f9891),
    (0x3f8b95c2, 0xb260aba1),
    (0x3f91c3d3, 0x33675624),
    (0x3f9837f0, 0x33231b71),
    (0x3f9ef532, 0x33412342),
    (0x3fa5fed7, 0xb32c9d5e),
    (0x3fad583f, 0xb22deaf6),
    (0x3fb504f3, 0x32cfe77a),
    (0x3fbd08a4, 0xb3414fe8),
    (0x3fc5672a, 0x320aa837),
    (0x3fce248c, 0x3228fc24),
    (0x3fd744fd, 0xb2d4a58a),
    (0x3fe0ccdf, 0xb21eab59),
    (0x3feac0c7, 0xb24116de),
    (0x3ff5257d, 0x32292436),
];

#[inline]
fn two_sum(a: f32, b: f32) -> (f32, f32) {
    let sum = a + b;
    let v = sum - a;
    (sum, (a - (sum - v)) + (b - v))
}

/// Fast, compensated range reduction in sixteenths of ln(2). A conservative
/// absolute bound in the normalized result is checked before rounding; the
/// wide polynomial handles all uncertain and extreme inputs.
pub(crate) fn exp_certified(x: f32) -> (f32, bool) {
    if !(-80.0..=80.0).contains(&x) {
        return (exp_wide(x), true);
    }
    let n = (x * (16.0 * std::f32::consts::LOG2_E)).round_ties_even();
    let high = f32::from_bits(0x3d317000);
    let low = f32::from_bits(0x3605fdf4);
    let tiny = f32::from_bits(0x29e7bc00);
    // The high product is exact: its significand has 12 bits and n has
    // at most 11. The product residual and two-sum retain the lower terms.
    let r0 = x - n * high;
    let correction = n * low;
    let product_error = n.mul_add(low, -correction);
    let (r, mut r_low) = two_sum(r0, -correction);
    r_low = r_low - product_error - n * tiny;
    let p = r.mul_add(1.0 / 120.0, 1.0 / 24.0);
    let p = r.mul_add(p, 1.0 / 6.0);
    let p = r.mul_add(p, 0.5);
    let (small, small_error) = two_sum(r, (r * r) * p);
    let (e, e_error) = two_sum(1.0, small);
    let e_error = e_error + (small_error + r_low);
    let units = n as i32;
    let (hi, lo) = SIXTEENTHS[(units & 15) as usize];
    let t = f32::from_bits(hi);
    let product = e * t;
    let err = e.mul_add(t, -product) + e * f32::from_bits(lo);
    let err = err + e_error * t;
    let (rounded, remainder) = two_sum(product, err);
    let bits = rounded.to_bits();
    let gap = if remainder < 0.0 {
        rounded - f32::from_bits(bits - 1)
    } else {
        f32::from_bits(bits + 1) - rounded
    };
    // |r| <= 0.02167, the degree-five truncation is below 2e-13,
    // and the omitted r_low cross term plus the rounded quadratic is
    // below 2e-10 after scaling by the table. Leave additional margin.
    if remainder.abs() < 0.5 * gap - 1e-9 {
        (rounded * pow2(units.div_euclid(16)), false)
    } else {
        (exp_wide(x), true)
    }
}
