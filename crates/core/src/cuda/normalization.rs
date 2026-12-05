//! F32 normalization dispatch and opt-in vector encoding at the producer.

use super::{
    Cuda,
    buffer::Buffer,
    dispatch::{dim, launch, require},
};
use crate::{Error, Result};
use std::ops::Range;

fn quantized_norm_threads(width: usize, count: usize) -> u32 {
    if count == 1 && width >= 1024 {
        1024
    } else {
        256
    }
}

impl Cuda {
    pub(super) fn producer_encoding(
        &self,
        output: &Buffer,
        width: usize,
        count: usize,
    ) -> Result<[u64; 3]> {
        if count != 1 || !output.producer_encoded() || !width.is_multiple_of(32) {
            return Ok([0; 3]);
        }
        output
            .quant_encoding(width, self.quant_planes())
            .ok_or_else(|| Error::device("missing producer vector encoding"))
    }

    pub(super) fn normalize(
        &self,
        input: &Buffer,
        rows: Range<usize>,
        weights: &Buffer,
        epsilon: f32,
        output: &mut Buffer,
    ) -> Result<()> {
        let width = weights.len();
        require(
            !rows.is_empty()
                && width <= 4096
                && input.len() >= rows.end * width
                && output.len() >= rows.len() * width,
        )?;
        if self.quant_planes() != 0 {
            if output.producer_encoded()
                && let Some([digits, scales, flags]) =
                    output.quant_batch_encoding(width, rows.len(), self.quant_planes())
            {
                return launch!(self, NormQ16Batch, [dim(rows.len()), 1, 1], 256;
                    input.pointer(), weights.pointer(), output.pointer(), digits, scales, flags,
                    dim(width), dim(rows.start), epsilon);
            }
            let [digits, scales, flags] = self.producer_encoding(output, width, rows.len())?;
            launch!(self, NormQ16, [dim(rows.len()), 1, 1], quantized_norm_threads(width, rows.len());
                input.pointer(), weights.pointer(), output.pointer(), digits, scales, flags,
                dim(width), dim(rows.start), epsilon)
        } else {
            launch!(self, Norm, [dim(rows.len()), 1, 1], 256;
                input.pointer(), weights.pointer(), output.pointer(), dim(width), dim(rows.start), epsilon)
        }
    }

    pub(super) fn normalize_residual(
        &self,
        input: &mut Buffer,
        branch: &mut Buffer,
        weights: [&Buffer; 2],
        epsilon: f32,
        count: usize,
        normalized: &mut Buffer,
    ) -> Result<()> {
        let width = weights[0].len();
        require(
            count != 0
                && width <= 4096
                && weights[1].len() == width
                && input.len() >= count * width
                && branch.len() >= count * width
                && normalized.len() >= count * width,
        )?;
        if self.quant_planes() != 0 {
            if normalized.producer_encoded()
                && let Some([digits, scales, flags]) =
                    normalized.quant_batch_encoding(width, count, self.quant_planes())
            {
                return launch!(self, ResidualNormQ16Batch, [dim(count), 1, 1], 256;
                    input.pointer(), branch.pointer(), weights[0].pointer(), weights[1].pointer(),
                    normalized.pointer(), digits, scales, flags, dim(width), epsilon);
            }
            let [digits, scales, flags] = self.producer_encoding(normalized, width, count)?;
            launch!(self, ResidualNormQ16, [dim(count), 1, 1], quantized_norm_threads(width, count);
                input.pointer(), branch.pointer(), weights[0].pointer(), weights[1].pointer(),
                normalized.pointer(), digits, scales, flags, dim(width), epsilon)
        } else {
            launch!(self, ResidualNorm, [dim(count), 1, 1], 256;
                input.pointer(), branch.pointer(), weights[0].pointer(), weights[1].pointer(),
                normalized.pointer(), dim(width), epsilon)
        }
    }
}
