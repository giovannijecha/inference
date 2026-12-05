//! High-precision, balanced base-65536 activation digits with a binary step.

use crate::cpu::Q8_VALUES;
use crate::cpu::packed::PAIR_GROUPS;

pub(super) const PLANES: usize = 2;
// Retain the verified four-byte balanced range, so the chosen binary step
// and rounded activation integers are unchanged by the wider digits.
const MAX_BALANCED: f64 = (127_i64 * (1 + 256 + 65_536 + 16_777_216)) as f64;

pub(super) struct Block {
    pub(super) groups: [[u32; PLANES]; PAIR_GROUPS],
    pub(super) step: f32,
}

impl Block {
    pub(super) fn new(values: &[f32]) -> Option<Self> {
        debug_assert_eq!(values.len(), Q8_VALUES);
        let mut peak = 0.0_f32;
        for &value in values {
            if !value.is_finite() {
                return None;
            }
            peak = peak.max(value.abs());
        }
        let mut block = Self {
            groups: [[0; PLANES]; PAIR_GROUPS],
            step: 1.0,
        };
        if peak == 0.0 {
            return Some(block);
        }
        // A normal power of two makes the scaling exact before rounding.
        // Keep an exact F32 fallback when either binary scale is subnormal
        // or too large for this representation.
        let exponent = ((peak.to_bits() >> 23) & 255) as i32 - 127 - 30;
        if !(-126..=126).contains(&exponent) {
            return None;
        }
        block.step = f32::from_bits(((exponent + 127) as u32) << 23);
        let mut inverse = f32::from_bits(((127 - exponent) as u32) << 23);
        if f64::from(peak) * f64::from(inverse) > MAX_BALANCED {
            block.step *= 2.0;
            inverse *= 0.5;
        }
        for (i, &value) in values.iter().enumerate() {
            let integer = (value * inverse).round_ties_even() as i64;
            let low = integer as i16;
            let high = (integer - i64::from(low)) >> 16;
            debug_assert_eq!(high, i64::from(high as i16));
            for (plane, digit) in [low, high as i16].into_iter().enumerate() {
                block.groups[i / 2][plane] |= u32::from(digit as u16) << (16 * (i % 2));
            }
        }
        Some(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstruction_is_within_half_the_binary_step() {
        let values = [
            [0.0; 32],
            std::array::from_fn(|i| (i as f32 - 15.0) / 13.0),
            std::array::from_fn(|i| {
                if i == 0 {
                    1.999_999_9
                } else {
                    -(i as f32) * 1e-5
                }
            }),
            std::array::from_fn(|i| if i == 0 { -3.999_999_8 } else { i as f32 / 1.7 }),
        ];
        for input in values {
            let block = Block::new(&input).unwrap();
            for (i, value) in input.into_iter().enumerate() {
                let mut integer = 0_i64;
                for (plane, &bits) in block.groups[i / 2].iter().enumerate() {
                    let digit = (bits >> (16 * (i % 2))) as u16 as i16;
                    integer += i64::from(digit) << (16 * plane);
                }
                let reconstructed = integer as f64 * f64::from(block.step);
                assert!((reconstructed - f64::from(value)).abs() <= f64::from(block.step) / 2.0);
            }
        }
    }

    #[test]
    fn exceptional_input_requires_the_exact_fallback() {
        for exceptional in [f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(Block::new(&[exceptional; 32]).is_none());
        }
    }
}
