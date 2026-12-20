//! Generic CUDA dispatch for depth-attention residuals (Block AttnRes),
//! low-rank gated state mixing, causal short convolutions (static & dynamic),
//! per-head L2-clip / RMSNorm / log-scaling, sigmoid gating, and logit softcap.

#[cfg(test)]
#[path = "depth_conv_tests.rs"]
mod tests;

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

impl Cuda {
    /// Block AttnRes depth-attention mixing over `n_bank` bank slices plus optional
    /// `partial` buffer, producing `num_queries` (1..=4) outputs `[num_queries, count, width]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_attn_res_mix(
        &self,
        bank: &Buffer,
        partial: Option<&Buffer>,
        queries: &Buffer,
        out: &mut Buffer,
        width: usize,
        count: usize,
        bank_tok_stride: usize,
        n_bank: usize,
        num_queries: usize,
        eps: f32,
    ) -> Result<()> {
        let total = n_bank + usize::from(partial.is_some());
        require(
            width > 0
                && count > 0
                && (1..=16).contains(&total)
                && (1..=4).contains(&num_queries)
                && bank_tok_stride >= count
                && bank.len() >= n_bank * bank_tok_stride * width
                && partial.is_none_or(|p| p.len() >= count * width)
                && queries.len() >= num_queries * width
                && out.len() >= num_queries * count * width
                && eps.is_finite()
                && eps > 0.0,
        )?;
        launch!(self, AttnResMix, [dim(count), 1, 1], 256;
            bank.pointer(), partial.map_or(0, Buffer::pointer),
            queries.pointer(), out.pointer(),
            dim(width), dim(count), dim(bank_tok_stride),
            dim(n_bank), u32::from(partial.is_some()), dim(num_queries), eps)
    }

    /// Packs `[RMSNorm(h); RMSNorm(m)]` into `out[count, 2 * width]`.
    pub(crate) fn run_pack_unorm_pair(
        &self,
        h: &Buffer,
        m: &Buffer,
        out: &mut Buffer,
        width: usize,
        count: usize,
        eps: f32,
    ) -> Result<()> {
        require(
            width > 0
                && count > 0
                && h.len() >= count * width
                && m.len() >= count * width
                && out.len() >= count * 2 * width
                && eps.is_finite()
                && eps > 0.0,
        )?;
        launch!(self, PackUnormPair, [dim(count), 1, 1], 256;
            h.pointer(), m.pointer(), out.pointer(), dim(width), dim(count), eps)
    }

    /// Applies `h[i] = (1 - tanh(forget[i])) * h[i] + tanh(gain[i]) * m[i]` in-place.
    pub(crate) fn run_loop_ctrl_apply(
        &self,
        h: &mut Buffer,
        m: &Buffer,
        forget: &Buffer,
        gain: &Buffer,
        len: usize,
    ) -> Result<()> {
        require(
            len > 0 && h.len() >= len && m.len() >= len && forget.len() >= len && gain.len() >= len,
        )?;
        launch!(self, LoopCtrlApply, grid(len, 256), 256;
            h.pointer(), m.pointer(), forget.pointer(), gain.pointer(), dim(len))
    }

    /// Causal depthwise short convolution with residual & variance divisor for one
    /// contiguous sequence of `count` tokens, then commits the trailing `l_cache - 1`
    /// input rows into `state`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_sconv_causal_seq(
        &self,
        input: &Buffer,
        state: &mut Buffer,
        static_w: &Buffer,
        dyn_w: Option<&Buffer>,
        out: &mut Buffer,
        channels: usize,
        count: usize,
        l_cache: usize,
        head_dim: usize,
    ) -> Result<()> {
        require(
            channels > 0
                && count > 0
                && (2..=9).contains(&l_cache)
                && input.len() >= count * channels
                && out.len() >= count * channels
                && state.len() >= (l_cache - 1) * channels
                && static_w.len() >= channels * l_cache
                && dyn_w.is_none_or(|d| {
                    head_dim > 0
                        && channels.is_multiple_of(head_dim)
                        && d.len() >= count * (channels / head_dim) * l_cache
                }),
        )?;
        launch!(self, SconvCausalF32, [dim(channels.div_ceil(256)), dim(count), 1], 256;
            input.pointer(), state.pointer(), static_w.pointer(),
            dyn_w.map_or(0, Buffer::pointer), 0u64, out.pointer(),
            dim(channels), dim(count), dim(l_cache), dim(head_dim), 0u32)?;
        launch!(self, SconvCommitSeq, [dim(channels.div_ceil(256)), 1, 1], 256;
            input.pointer(), state.pointer(), dim(channels), dim(count), dim(l_cache))
    }

    /// Batched 1-token causal short convolution across `batch` independent sequences
    /// indexed by `seq_ids`, updating per-sequence states in-place.
    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_sconv_causal_batch(
        &self,
        input: &Buffer,
        state: &mut Buffer,
        static_w: &Buffer,
        dyn_w: Option<&Buffer>,
        seq_ids: &Buffer,
        out: &mut Buffer,
        channels: usize,
        batch: usize,
        l_cache: usize,
        head_dim: usize,
    ) -> Result<()> {
        require(
            channels > 0
                && batch > 0
                && (2..=9).contains(&l_cache)
                && input.len() >= batch * channels
                && out.len() >= batch * channels
                && static_w.len() >= channels * l_cache
                && seq_ids.len() >= batch
                && dyn_w.is_none_or(|d| {
                    head_dim > 0
                        && channels.is_multiple_of(head_dim)
                        && d.len() >= batch * (channels / head_dim) * l_cache
                }),
        )?;
        launch!(self, SconvCausalF32, [dim(channels.div_ceil(256)), dim(batch), 1], 256;
            input.pointer(), state.pointer(), static_w.pointer(),
            dyn_w.map_or(0, Buffer::pointer), seq_ids.pointer(), out.pointer(),
            dim(channels), dim(batch), dim(l_cache), dim(head_dim), 1u32)
    }

    /// Batched 1-token causal short convolution across `batch` independent sequences
    /// whose per-sequence device state pointers are stored in `state_ptrs` (`u64[batch]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_sconv_causal_batch_ptrs(
        &self,
        input: &Buffer,
        state_ptrs: &Buffer,
        static_w: &Buffer,
        dyn_w: Option<&Buffer>,
        out: &mut Buffer,
        channels: usize,
        batch: usize,
        l_cache: usize,
        head_dim: usize,
    ) -> Result<()> {
        require(
            channels > 0
                && batch > 0
                && (2..=9).contains(&l_cache)
                && input.len() >= batch * channels
                && out.len() >= batch * channels
                && state_ptrs.len() >= batch * 2
                && static_w.len() >= channels * l_cache
                && dyn_w.is_none_or(|d| {
                    head_dim > 0
                        && channels.is_multiple_of(head_dim)
                        && d.len() >= batch * (channels / head_dim) * l_cache
                }),
        )?;
        launch!(self, SconvCausalF32, [dim(channels.div_ceil(256)), dim(batch), 1], 256;
            input.pointer(), state_ptrs.pointer(), static_w.pointer(),
            dyn_w.map_or(0, Buffer::pointer), 0u64, out.pointer(),
            dim(channels), dim(batch), dim(l_cache), dim(head_dim), 2u32)
    }

    /// Per-head optional elementwise scale -> L2 norm clip -> optional log-scale `tau(pos)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_head_l2_clip_scale_tau(
        &self,
        vec: &mut Buffer,
        scale_w: Option<&Buffer>,
        positions: Option<&Buffer>,
        num_heads: usize,
        head_dim: usize,
        count: usize,
        clip: f32,
        eps: f32,
        tau_floor: usize,
        tau_alpha: f32,
    ) -> Result<()> {
        require(
            num_heads > 0
                && head_dim > 0
                && head_dim <= 128
                && count > 0
                && vec.len() >= count * num_heads * head_dim
                && scale_w.is_none_or(|w| w.len() >= num_heads * head_dim)
                && (tau_alpha == 0.0 || positions.is_some_and(|p| p.len() >= count))
                && clip.is_finite()
                && clip > 0.0
                && eps.is_finite()
                && eps > 0.0
                && tau_alpha.is_finite(),
        )?;
        launch!(self, HeadL2ClipScaleTau, [dim(num_heads), dim(count), 1], 128;
            vec.pointer(), scale_w.map_or(0, Buffer::pointer),
            positions.map_or(0, Buffer::pointer),
            dim(num_heads), dim(head_dim), dim(count),
            clip, eps, dim(tau_floor), tau_alpha)
    }

    /// Per-head parameter-free RMSNorm in-place (`head_dim <= 128`).
    pub(crate) fn run_head_rms_norm_inplace(
        &self,
        vec: &mut Buffer,
        num_heads: usize,
        head_dim: usize,
        count: usize,
        eps: f32,
    ) -> Result<()> {
        require(
            num_heads > 0
                && head_dim > 0
                && head_dim <= 128
                && count > 0
                && vec.len() >= count * num_heads * head_dim
                && eps.is_finite()
                && eps > 0.0,
        )?;
        launch!(self, HeadRmsNormInplace, [dim(num_heads), dim(count), 1], 128;
            vec.pointer(), dim(num_heads), dim(head_dim), dim(count), eps)
    }

    /// Elementwise sigmoid output gate: `out[i] *= sigmoid(gate[i])`.
    pub(crate) fn run_apply_sigmoid_gate(
        &self,
        out: &mut Buffer,
        gate: &Buffer,
        len: usize,
    ) -> Result<()> {
        require(len > 0 && out.len() >= len && gate.len() >= len)?;
        launch!(self, ApplySigmoidGate, grid(len, 256), 256;
            out.pointer(), gate.pointer(), dim(len))
    }

    /// Elementwise logit softcapping: `logits[i] = cap * tanh(logits[i] / cap)`.
    pub(crate) fn run_logit_softcap(
        &self,
        logits: &mut Buffer,
        len: usize,
        cap: f32,
    ) -> Result<()> {
        require(len > 0 && logits.len() >= len && cap.is_finite() && cap > 0.0)?;
        launch!(self, LogitSoftcap, grid(len, 256), 256;
            logits.pointer(), dim(len), cap)
    }

    /// Projects `input` into `scratch.values`, applies optional logit softcapping,
    /// and computes `scratch.selected` (`[argmax, invalid, max]`) over the final
    /// post-softcap logits so greedy and device-side sampling read consistent metadata.
    pub(crate) fn logits_softcapped(
        &self,
        matrix: &crate::cuda::Matrix,
        input: &Buffer,
        scratch: &mut crate::cuda::Logits,
        host: &mut [f32],
        cap: Option<f32>,
    ) -> Result<()> {
        use crate::ops::Ops;
        require(host.len() == matrix.rows)?;
        self.project(matrix, input, &mut scratch.values, 1)?;
        if let Some(cap) = cap {
            self.run_logit_softcap(&mut scratch.values, matrix.rows, cap)?;
        }
        self.select_logits(scratch)
    }
}
