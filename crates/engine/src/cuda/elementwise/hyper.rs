//! CUDA dispatch for generic multi-stream residual (hyper-connection) and
//! per-layer embedding gating operations.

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
    pub(crate) fn grouped_rms_norm(
        &self,
        input: &Buffer,
        weight: &Buffer,
        output: &mut Buffer,
        count: usize,
        groups: usize,
        group_width: usize,
        eps: f32,
    ) -> Result<()> {
        let row_width = groups * group_width;
        require(
            count > 0
                && groups > 0
                && group_width > 0
                && weight.len() == row_width
                && input.len() >= count * row_width
                && output.len() >= count * row_width,
        )?;
        let blocks = dim(count * groups);
        launch!(self, GroupedRmsNorm, [blocks, 1, 1], 256;
            input.pointer(), weight.pointer(), output.pointer(),
            dim(groups), dim(group_width), eps)
    }

    pub(crate) fn repeat_streams(
        &self,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
        streams: usize,
        width: usize,
    ) -> Result<()> {
        let total = count * streams * width;
        require(total > 0 && input.len() >= count * width && output.len() >= total)?;
        launch!(self, RepeatStreams, grid(total, 256), 256;
            input.pointer(), output.pointer(), dim(count), dim(streams), dim(width))
    }

    pub(crate) fn hc_silu_and_inject(
        &self,
        proj: &Buffer,
        low_out: &mut Buffer,
        inject_out: Option<&mut Buffer>,
        count: usize,
        hc_count: usize,
        low_rank: usize,
    ) -> Result<()> {
        let has_inject = inject_out.is_some();
        let stride = low_rank + if has_inject { hc_count } else { 0 };
        let total = count * stride;
        require(total > 0 && proj.len() >= total && low_out.len() >= count * low_rank)?;
        let inj_ptr = match inject_out {
            Some(buf) => {
                require(buf.len() >= count * hc_count)?;
                buf.pointer()
            }
            None => 0_u64,
        };
        launch!(self, HcSiluAndInject, grid(total, 256), 256;
            proj.pointer(), low_out.pointer(), inj_ptr,
            dim(count), dim(hc_count), dim(low_rank), u32::from(has_inject))
    }

    pub(crate) fn hc_sigmoid_mean(
        &self,
        up: &Buffer,
        normed: &Buffer,
        mixed: &mut Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        let row_width = hc_count * width;
        let total = count * width;
        require(
            total > 0
                && up.len() >= count * row_width
                && normed.len() >= count * row_width
                && mixed.len() >= total,
        )?;
        launch!(self, HcSigmoidMean, grid(total, 256), 256;
            up.pointer(), normed.pointer(), mixed.pointer(),
            dim(count), dim(hc_count), dim(width))
    }

    pub(crate) fn hc_inject_add(
        &self,
        hyper: &mut Buffer,
        branch: &Buffer,
        inject: &Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        let total = count * hc_count * width;
        require(
            total > 0
                && hyper.len() >= total
                && branch.len() >= count * width
                && inject.len() >= count * hc_count,
        )?;
        launch!(self, HcInjectAdd, grid(total, 256), 256;
            hyper.pointer(), branch.pointer(), inject.pointer(),
            dim(count), dim(hc_count), dim(width))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_gate_value(
        &self,
        key_normed: &Buffer,
        query_normed: &Buffer,
        value: &Buffer,
        gated_out: &mut Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        let row_width = hc_count * width;
        require(
            count > 0
                && hc_count > 0
                && width > 0
                && key_normed.len() >= count * row_width
                && query_normed.len() >= count * row_width
                && value.len() >= count * width
                && gated_out.len() >= count * row_width,
        )?;
        launch!(self, PleGateValue, [dim(count * hc_count), 1, 1], 256;
            key_normed.pointer(), query_normed.pointer(), value.pointer(),
            gated_out.pointer(), dim(hc_count), dim(width))
    }

    pub(crate) fn scale_add_sigmoid_gate(
        &self,
        dst: &mut Buffer,
        src: &Buffer,
        scalar_gate: &Buffer,
        count: usize,
        width: usize,
    ) -> Result<()> {
        let total = count * width;
        require(
            total > 0 && dst.len() >= total && src.len() >= total && scalar_gate.len() >= count,
        )?;
        launch!(self, ScaleAddSigmoidGate, grid(total, 256), 256;
            dst.pointer(), src.pointer(), scalar_gate.pointer(), dim(count), dim(width))
    }

    pub(crate) fn pack_eh_streams(
        &self,
        e_norm: &Buffer,
        h_norm: &Buffer,
        out: &mut Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        let total = count * hc_count * 2 * width;
        require(
            total > 0
                && e_norm.len() >= count * width
                && h_norm.len() >= count * hc_count * width
                && out.len() >= total,
        )?;
        launch!(self, PackEhStreams, grid(total, 256), 256;
            e_norm.pointer(), h_norm.pointer(), out.pointer(),
            dim(count), dim(hc_count), dim(width))
    }
}
