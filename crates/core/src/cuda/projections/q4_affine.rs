//! Full-precision Q4_K prefill experiment on original or losslessly tiled weights.

use super::*;
use crate::cuda::dispatch::grid;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static MASKED: AtomicBool = AtomicBool::new(false);
static DISPATCHES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn selected(matrix: &Matrix, count: usize) -> bool {
    count >= 8
        && matrix.kind == WeightType::Q4K
        && matrix.rows.is_multiple_of(16)
        && ACTIVE.load(Ordering::Relaxed)
}

pub(in crate::cuda) fn masked_residuals() -> u32 {
    u32::from(MASKED.load(Ordering::Relaxed))
}

impl Cuda {
    pub(crate) fn set_q4_masked_residual_probe(active: bool) {
        MASKED.store(active, Ordering::Relaxed);
    }

    pub(crate) fn set_q4_affine_probe(active: bool) -> usize {
        ACTIVE.store(active, Ordering::Relaxed);
        DISPATCHES.swap(0, Ordering::Relaxed)
    }

    pub(in crate::cuda) fn q4_affine_projection(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
        tiles: Option<&Buffer>,
    ) -> Result<()> {
        check_shape(matrix, input, output, count)?;
        let columns = matrix.columns;
        let rows = matrix.rows;
        require(matrix.kind == WeightType::Q4K && rows.is_multiple_of(16))?;
        self.with_packing(input, columns, count, |p| {
            self.q4_input_sums(input, p, columns, count)?;
            self.q4_affine_prepared(matrix, input, output, count, tiles, p)
        })
    }

    fn q4_input_sums(
        &self,
        input: &Buffer,
        p: &ActivationPacking,
        columns: usize,
        count: usize,
    ) -> Result<()> {
        let blocks = count * (columns / 32);
        launch!(self, Q4BlockSums, grid(blocks, 128), 128;
            input.pointer(), p.q4_sums.pointer(), dim(blocks))
    }

    fn q4_affine_prepared(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &Buffer,
        count: usize,
        tiles: Option<&Buffer>,
        p: &ActivationPacking,
    ) -> Result<()> {
        require(!matrix.q4_panels || tiles.is_none())?;
        let weights = tiles.map_or(matrix.data.pointer(), Buffer::pointer);
        let kernel = if matrix.q4_panels || tiles.is_some() {
            Kernel::Q4TileMmaPrefill
        } else {
            Kernel::Q4MmaPrefill
        };
        let rows = matrix.rows;
        launch!(self, (kernel), [dim(rows / 16), dim(count.div_ceil(32)), 1], 128;
            weights, input.pointer(), p.q4_sums.pointer(), p.digits.pointer(), p.scales.pointer(),
            p.flags.pointer(), output.pointer(), dim(matrix.columns), dim(rows), dim(count),
            p.residuals.pointer(), masked_residuals())?;
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub(super) fn q4_affine_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        mut outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        self.with_packing(input, matrices[0].columns, count, |p| {
            self.q4_input_sums(input, p, matrices[0].columns, count)?;
            for (matrix, output) in matrices.iter().zip(&outputs) {
                if selected(matrix, count) {
                    self.q4_affine_prepared(matrix, input, output, count, None, p)?;
                }
            }
            Ok(())
        })?;
        for (matrix, output) in matrices.into_iter().zip(&mut outputs) {
            if !selected(matrix, count) {
                self.project_matrix(matrix, input, output, count)?;
            }
        }
        Ok(())
    }
}
