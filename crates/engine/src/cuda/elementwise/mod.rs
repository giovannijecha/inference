//! CUDA elementwise and normalization dispatch (RMSNorm, residuals, concat, weighted accumulate).

mod depth_conv;
mod hyper;

use crate::{
    Result,
    cuda::{
        Cuda,
        device::{
            buffer::Buffer,
            dispatch::{dim, grid, launch, require},
        },
    },
    ops::Ops,
};
use std::ops::Range;

fn balanced_norm_threads(width: usize, count: usize) -> u32 {
    if count == 1 && width >= 1024 {
        1024
    } else {
        256
    }
}

impl Cuda {
    pub(in crate::cuda) fn normalize(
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
        if self.compute == crate::CudaCompute::Balanced {
            let [digits, scales, sums] = if rows.len() == 1
                && output.balanced_norm_target()
                && width.is_multiple_of(32)
                && let Some(pack) = self.decode_packing.as_ref()
                && pack.capacity >= width
            {
                [
                    pack.digits.pointer(),
                    pack.scales.pointer(),
                    pack.sums.pointer(),
                ]
            } else {
                [0; 3]
            };
            launch!(self, NormBalanced, [dim(rows.len()), 1, 1], balanced_norm_threads(width, rows.len());
                input.pointer(), weights.pointer(), output.pointer(),
                digits, scales, sums, dim(width), dim(rows.start), epsilon)
        } else {
            launch!(self, Norm, [dim(rows.len()), 1, 1], 256;
                input.pointer(), weights.pointer(), output.pointer(), dim(width), dim(rows.start), epsilon)
        }
    }

    pub(in crate::cuda) fn normalize_residual(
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
        if self.compute == crate::CudaCompute::Balanced {
            let [digits, scales, sums] = if count == 1
                && normalized.balanced_norm_target()
                && width.is_multiple_of(32)
                && let Some(pack) = self.decode_packing.as_ref()
                && pack.capacity >= width
            {
                [
                    pack.digits.pointer(),
                    pack.scales.pointer(),
                    pack.sums.pointer(),
                ]
            } else {
                [0; 3]
            };
            launch!(self, ResidualNormBalanced, [dim(count), 1, 1], balanced_norm_threads(width, count);
                input.pointer(), branch.pointer(), weights[0].pointer(), weights[1].pointer(),
                normalized.pointer(), digits, scales, sums, dim(width), epsilon)
        } else {
            launch!(self, ResidualNorm, [dim(count), 1, 1], 256;
                input.pointer(), branch.pointer(), weights[0].pointer(), weights[1].pointer(),
                normalized.pointer(), dim(width), epsilon)
        }
    }

    pub(in crate::cuda) fn add_residual_inplace(
        &self,
        dst: &mut Buffer,
        branch: &Buffer,
        len: usize,
    ) -> Result<()> {
        require(len > 0 && dst.len() >= len && branch.len() >= len)?;
        launch!(self, AddInplace, grid(len, 256), 256;
            dst.pointer(), branch.pointer(), dim(len))
    }

    pub(in crate::cuda) fn add_residual_and_norm(
        &self,
        hidden: &mut Buffer,
        branch: &Buffer,
        weight: &Buffer,
        epsilon: f32,
        (width, count): (usize, usize),
        normed: &mut Buffer,
    ) -> Result<()> {
        if self.compute != crate::CudaCompute::Balanced {
            self.add_residual_inplace(hidden, branch, count * width)?;
            return self.norm(hidden, 0..count, weight, epsilon, normed);
        }
        let len = count * width;
        require(
            count > 0
                && width > 0
                && weight.len() == width
                && hidden.len() >= len
                && branch.len() >= len
                && normed.len() >= len,
        )?;
        if count == 1
            && normed.balanced_norm_target()
            && width.is_multiple_of(32)
            && let Some(pack) = self.decode_packing.as_ref()
            && pack.capacity >= width
        {
            let threads = if width >= 1024 { 1024 } else { 256 };
            return launch!(self, AddResidualNormPack, [1, 1, 1], threads;
                hidden.pointer(), branch.pointer(), weight.pointer(),
                normed.pointer(), pack.digits.pointer(), pack.scales.pointer(),
                pack.sums.pointer(), dim(width), epsilon);
        }
        launch!(self, AddResidualNorm, [dim(count), 1, 1], 256;
            hidden.pointer(), branch.pointer(), weight.pointer(),
            normed.pointer(), dim(width), epsilon)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn weighted_accumulate(
        &self,
        dst: &mut Buffer,
        src: &Buffer,
        weight: f32,
        first: bool,
        len: usize,
    ) -> Result<()> {
        require(len > 0 && src.len() >= len && dst.len() >= len && weight.is_finite())?;
        launch!(self, WeightedAccumulate, grid(len, 256), 256;
            dst.pointer(), src.pointer(), weight, dim(len), u32::from(first))
    }

    #[cfg(test)]
    pub(crate) fn concat_hidden(
        &self,
        embedding: &Buffer,
        hidden: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        self.concat_hidden_batch(embedding, hidden, out, embedding.len(), 1)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn concat_hidden_batch(
        &self,
        embedding: &Buffer,
        hidden: &Buffer,
        out: &mut Buffer,
        width: usize,
        count: usize,
    ) -> Result<()> {
        let total = count
            .checked_mul(width)
            .ok_or_else(|| crate::Error::invalid("concat_hidden_batch size overflow"))?;
        require(
            width > 0
                && count > 0
                && embedding.len() >= total
                && hidden.len() >= total
                && out.len() >= 2 * total,
        )?;
        launch!(self, ConcatHidden, grid(2 * total, 256), 256;
            embedding.pointer(), hidden.pointer(), out.pointer(), dim(width), dim(count))
    }

    #[cfg(test)]
    pub(crate) fn zero_buffer(&self, output: &mut Buffer) -> Result<()> {
        output.clear()
    }
}
