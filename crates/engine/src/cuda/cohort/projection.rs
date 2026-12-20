//! Strict F32 projection dispatch for independent small decode cohorts.

use crate::{
    Result,
    cuda::{
        Cuda, Matrix,
        device::{
            buffer::Buffer,
            context::Kernel,
            dispatch::{dim, launch},
        },
    },
};

impl Cuda {
    pub(in crate::cuda) fn cohort_f32_matrix(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        let kernel = if count <= 4 {
            Kernel::CohortProjectQ8Four
        } else {
            Kernel::CohortProjectQ8Eight
        };
        launch!(self, (kernel), [dim(matrix.rows).div_ceil(16), 1, 1], 256;
            matrix.data.pointer(), input.pointer(), output.pointer(),
            dim(matrix.columns), dim(matrix.rows), dim(count))
    }

    pub(in crate::cuda) fn cohort_f32_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        if N == 4 {
            let kernel = if count <= 4 {
                Kernel::CohortProjectQ8GroupFour
            } else {
                Kernel::CohortProjectQ8GroupEight
            };
            let weights = matrices.map(|matrix| matrix.data.pointer());
            let rows = matrices.map(|matrix| dim(matrix.rows));
            let targets = outputs.map(|output| output.pointer());
            let blocks = rows.iter().map(|&rows| rows.div_ceil(16)).sum();
            return launch!(self, (kernel), [blocks, 1, 1], 256;
                weights[0], weights[1], weights[2], weights[3], input.pointer(),
                targets[0], targets[1], targets[2], targets[3], dim(matrices[0].columns),
                rows[0], rows[1], rows[2], rows[3], dim(count));
        }
        for (matrix, output) in matrices.into_iter().zip(outputs) {
            self.cohort_f32_matrix(matrix, input, output, count)?;
        }
        Ok(())
    }

    pub(in crate::cuda) fn cohort_f32_gated(
        &self,
        gate: &Matrix,
        up: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        let kernel = if count <= 4 {
            Kernel::CohortSwiGluQ8Four
        } else {
            Kernel::CohortSwiGluQ8Eight
        };
        launch!(self, (kernel), [dim(gate.rows).div_ceil(16), 1, 1], 256;
            gate.data.pointer(), up.data.pointer(), input.pointer(), output.pointer(),
            dim(gate.columns), dim(gate.rows), dim(count))
    }
}
