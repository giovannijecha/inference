//! Scalar projection over encoded weight rows.

use crate::{format::decode::visit, ops::WeightType};

pub(in crate::cpu) fn project(kind: WeightType, row: &[u8], input: &[f32]) -> f32 {
    let mut x = input.iter();
    let mut sum = 0.0;
    visit(kind, row, |w| {
        sum += w * x.next().expect("validated row width")
    });
    sum
}

#[cfg(test)]
mod tests;
