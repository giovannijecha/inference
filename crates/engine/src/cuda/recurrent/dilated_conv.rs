//! CUDA dispatch for generic causal depthwise dilated 1D convolution with SiLU
//! and residual addition.

use crate::{
    Result,
    cuda::{
        Cuda,
        device::{
            buffer::Buffer,
            dispatch::{dim, grid, launch, require},
        },
    },
};

#[allow(dead_code)] // Optional device operation.
impl Cuda {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dilated_conv1d_silu_add(
        &self,
        input: &Buffer,
        residual: &Buffer,
        weight: &Buffer,
        state: &mut Buffer,
        output: &mut Buffer,
        count: usize,
        channels: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<()> {
        let state_len = (kernel_size - 1) * dilation;
        require(
            count > 0
                && channels > 0
                && kernel_size > 0
                && dilation > 0
                && input.len() >= count * channels
                && residual.len() >= count * channels
                && output.len() >= count * channels
                && weight.len() == kernel_size * channels
                && state.len() >= state_len * channels,
        )?;
        launch!(self, DilatedConv1dSiluAdd, grid(channels, 256), 256;
            input.pointer(), residual.pointer(), weight.pointer(),
            state.pointer(), output.pointer(),
            dim(count), dim(channels), dim(kernel_size), dim(dilation))
    }
}
