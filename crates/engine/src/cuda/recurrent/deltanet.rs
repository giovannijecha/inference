//! CUDA Gated DeltaNet dispatch (strict F32 + balanced WY Tensor Core / coalesced decode).

use crate::{
    Error, Result,
    cuda::{
        Cuda, WyScratch,
        device::{
            buffer::Buffer,
            dispatch::{dim, grid, launch, require},
        },
    },
    ops::DeltaNet,
};

/// Device-resident conv1d + Gated DeltaNet recurrent state on CUDA (F16 or F32).
pub(crate) struct CudaDeltaState {
    conv_history: Buffer,
    recurrent: Buffer,
    f32_state: bool,
}

impl CudaDeltaState {
    pub(in crate::cuda) fn reset(&mut self) -> Result<()> {
        self.conv_history.clear()?;
        self.recurrent.clear()
    }

    pub(crate) fn conv_ptr(&self) -> u64 {
        self.conv_history.pointer()
    }

    pub(crate) fn recurrent_ptr(&self) -> u64 {
        self.recurrent.pointer()
    }

    pub(crate) fn conv_buf(&self) -> &Buffer {
        &self.conv_history
    }

    pub(crate) fn recurrent_buf(&self) -> &Buffer {
        &self.recurrent
    }

    #[allow(dead_code)]
    pub(crate) fn copy_from(&mut self, src: &Self) -> Result<()> {
        self.conv_history.copy_from(&src.conv_history)?;
        self.recurrent.copy_from(&src.recurrent)
    }
}

impl Cuda {
    pub(in crate::cuda) fn allocate_delta_state(
        &self,
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        f32_state: bool,
    ) -> Result<CudaDeltaState> {
        let hist_len = conv_dim
            .checked_mul(conv_kernel.saturating_sub(1))
            .ok_or_else(|| Error::invalid("CUDA conv state size overflow"))?;
        let rec_len = num_v_heads
            .checked_mul(key_head_dim)
            .and_then(|n| n.checked_mul(value_head_dim))
            .ok_or_else(|| Error::invalid("CUDA deltanet state size overflow"))?;
        let words = if f32_state {
            rec_len
        } else {
            rec_len.div_ceil(2)
        };
        Ok(CudaDeltaState {
            conv_history: self.allocate(hist_len.max(1), true)?,
            recurrent: self.allocate(words, true)?,
            f32_state,
        })
    }

    pub(in crate::cuda) fn run_deltanet(
        &self,
        state: &mut CudaDeltaState,
        args: DeltaNet<'_, Self>,
    ) -> Result<()> {
        let key_dim = args.num_k_heads * args.key_head_dim;
        let value_dim = args.num_v_heads * args.value_head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        require(
            args.count > 0
                && args.conv_kernel >= 1
                && args.conv_kernel <= 8
                && args.key_head_dim <= 128
                && args.value_head_dim <= 128
                && args.num_v_heads.is_multiple_of(args.num_k_heads)
                && args.conv_scratch.len() >= args.count * conv_dim
                && args.output.len() >= args.count * value_dim
                && args.conv_weight.len() == conv_dim * args.conv_kernel,
        )?;

        if self.compute == crate::CudaCompute::Balanced && args.conv_kernel == 4 && args.count >= 8
        {
            launch!(self, Conv1dSiluBatch, [dim(conv_dim).div_ceil(64), dim(args.count).div_ceil(4), 1], 256;
                state.conv_history.pointer(),
                args.qkv_in.pointer(),
                args.conv_weight.pointer(),
                args.conv_scratch.pointer(),
                dim(args.count),
                dim(conv_dim),
                dim(args.qkv_stride))?;
            launch!(self, Conv1dCommit, grid(conv_dim, 256), 256;
                state.conv_history.pointer(),
                args.qkv_in.pointer(),
                dim(args.count),
                dim(conv_dim),
                dim(args.qkv_stride))?;
        } else {
            launch!(self, Conv1dSilu, grid(conv_dim, 256), 256;
                state.conv_history.pointer(),
                args.qkv_in.pointer(),
                args.conv_weight.pointer(),
                args.conv_scratch.pointer(),
                dim(args.count),
                dim(conv_dim),
                dim(args.conv_kernel),
                dim(args.qkv_stride),
                0u64,
                0u64)?;
        }

        let cyclic_u32 = u32::from(args.cyclic_k_heads);
        let sig_gate_u32 = u32::from(args.sigmoid_gate);
        let state_f32_u32 = u32::from(state.f32_state);
        if self.compute == crate::CudaCompute::Balanced {
            launch!(self, DeltaNetPrepQk, [dim(args.count * args.num_k_heads), 1, 1], 128;
                args.conv_scratch.pointer(),
                dim(args.count),
                dim(args.num_k_heads),
                dim(args.key_head_dim),
                dim(conv_dim),
                args.epsilon)?;
            if !state.f32_state
                && args.count >= 32
                && args.key_head_dim == 128
                && args.value_head_dim == 128
            {
                let chunks = args.count.div_ceil(32);
                let chunks_heads = chunks * args.num_v_heads;
                let mut guard = self
                    .wy_scratch
                    .lock()
                    .map_err(|_| Error::device("CUDA WY scratch lock"))?;
                if !matches!(guard.as_ref(), Some(s) if s.chunks_heads >= chunks_heads) {
                    drop(guard.take());
                    *guard = Some(WyScratch {
                        chunks_heads,
                        w_buf: self.allocate(chunks_heads * 2048, false)?,
                        u_buf: self.allocate(chunks_heads * 2048, false)?,
                        p_buf: self.allocate(chunks_heads * 512, false)?,
                        g_buf: self.allocate(chunks_heads * 32, false)?,
                    });
                }
                let scratch = guard.as_ref().expect("WY scratch initialized");
                launch!(self, DeltaNetWyPrep, [dim(chunks_heads), 1, 1], 128;
                    args.conv_scratch.pointer(),
                    args.beta_in.pointer(),
                    args.alpha_in.pointer(),
                    args.ssm_a.pointer(),
                    args.dt_bias.pointer(),
                    scratch.w_buf.pointer(),
                    scratch.u_buf.pointer(),
                    scratch.p_buf.pointer(),
                    scratch.g_buf.pointer(),
                    dim(args.count),
                    dim(args.num_k_heads),
                    dim(args.num_v_heads),
                    dim(conv_dim),
                    dim(args.beta_stride),
                    dim(args.beta_offset),
                    dim(args.alpha_stride),
                    dim(args.alpha_offset),
                    cyclic_u32,
                    0u64,
                    0u64)?;
                launch!(self, DeltaNetWyRecur, [dim(args.num_v_heads), 8, 1], 128;
                    state.recurrent.pointer(),
                    args.conv_scratch.pointer(),
                    scratch.w_buf.pointer(),
                    scratch.u_buf.pointer(),
                    scratch.p_buf.pointer(),
                    scratch.g_buf.pointer(),
                    args.output.pointer(),
                    dim(args.count),
                    dim(args.num_k_heads),
                    dim(args.num_v_heads),
                    dim(conv_dim),
                    cyclic_u32,
                    0u64,
                    0u64,
                    0u64)?;
            } else if args.count == 1 && args.key_head_dim == 128 && args.value_head_dim == 128 {
                launch!(self, DeltaNetDecode, [dim(args.num_v_heads), 4, 1], 256;
                    state.recurrent.pointer(),
                    args.conv_scratch.pointer(),
                    args.beta_in.pointer(),
                    args.alpha_in.pointer(),
                    args.ssm_a.pointer(),
                    args.dt_bias.pointer(),
                    args.output.pointer(),
                    dim(args.num_k_heads),
                    dim(args.num_v_heads),
                    dim(args.beta_offset),
                    dim(args.alpha_offset),
                    cyclic_u32,
                    state_f32_u32)?;
            } else {
                launch!(self, DeltaNetChunk, [dim(args.num_v_heads), dim(args.value_head_dim).div_ceil(16), 1], 128;
                    state.recurrent.pointer(),
                    args.conv_scratch.pointer(),
                    args.beta_in.pointer(),
                    args.alpha_in.pointer(),
                    args.ssm_a.pointer(),
                    args.dt_bias.pointer(),
                    args.output.pointer(),
                    dim(args.count),
                    dim(args.num_k_heads),
                    dim(args.num_v_heads),
                    dim(args.key_head_dim),
                    dim(args.value_head_dim),
                    dim(conv_dim),
                    dim(args.beta_stride),
                    dim(args.beta_offset),
                    dim(args.alpha_stride),
                    dim(args.alpha_offset),
                    cyclic_u32,
                    args.epsilon,
                    state_f32_u32)?;
            }
            return launch!(self, GatedRmsNorm, [dim(args.count * args.num_v_heads), 1, 1], 128;
                args.output.pointer(),
                args.z_in.pointer(),
                args.norm_weight.pointer(),
                dim(args.count),
                dim(args.num_v_heads),
                dim(args.value_head_dim),
                dim(args.z_stride),
                dim(args.z_offset),
                sig_gate_u32,
                args.epsilon);
        }

        launch!(self, DeltaNetStep, [dim(args.num_v_heads), 1, 1], 128;
            state.recurrent.pointer(),
            args.conv_scratch.pointer(),
            args.z_in.pointer(),
            args.beta_in.pointer(),
            args.alpha_in.pointer(),
            args.ssm_a.pointer(),
            args.dt_bias.pointer(),
            args.norm_weight.pointer(),
            args.output.pointer(),
            dim(args.count),
            dim(args.num_k_heads),
            dim(args.num_v_heads),
            dim(args.key_head_dim),
            dim(args.value_head_dim),
            dim(conv_dim),
            dim(args.z_stride),
            dim(args.z_offset),
            dim(args.beta_stride),
            dim(args.beta_offset),
            dim(args.alpha_stride),
            dim(args.alpha_offset),
            cyclic_u32,
            sig_gate_u32,
            args.epsilon)
    }

    /// Runs coalesced multi-token (`1 <= count <= 3`, `kd = vd = 128`) balanced
    /// DeltaNet in a single register-resident pass, writing post-token-0 and
    /// post-token-1 conv + recurrent snapshots directly without separate D2D copies.
    pub(crate) fn run_deltanet_multi_snap(
        &self,
        state: &mut CudaDeltaState,
        args: DeltaNet<'_, Self>,
        snap0: Option<&mut CudaDeltaState>,
        snap1: Option<&mut CudaDeltaState>,
    ) -> Result<()> {
        let key_dim = args.num_k_heads * args.key_head_dim;
        let value_dim = args.num_v_heads * args.value_head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        require(
            self.is_balanced()
                && (1..=3).contains(&args.count)
                && args.conv_kernel >= 1
                && args.conv_kernel <= 8
                && args.key_head_dim == 128
                && args.value_head_dim == 128
                && args.num_v_heads.is_multiple_of(args.num_k_heads)
                && args.conv_scratch.len() >= args.count * conv_dim
                && args.output.len() >= args.count * value_dim
                && args.conv_weight.len() == conv_dim * args.conv_kernel,
        )?;
        let (s0_conv, s0_rec) = snap0.map_or((0_u64, 0_u64), |s| {
            debug_assert_eq!(s.f32_state, state.f32_state);
            (s.conv_ptr(), s.recurrent_ptr())
        });
        let (s1_conv, s1_rec) = snap1.map_or((0_u64, 0_u64), |s| {
            debug_assert_eq!(s.f32_state, state.f32_state);
            (s.conv_ptr(), s.recurrent_ptr())
        });
        launch!(self, Conv1dSilu, grid(conv_dim, 256), 256;
            state.conv_history.pointer(),
            args.qkv_in.pointer(),
            args.conv_weight.pointer(),
            args.conv_scratch.pointer(),
            dim(args.count),
            dim(conv_dim),
            dim(args.conv_kernel),
            dim(args.qkv_stride),
            s0_conv,
            s1_conv)?;
        launch!(self, DeltaNetPrepQk, [dim(args.count * args.num_k_heads), 1, 1], 128;
            args.conv_scratch.pointer(),
            dim(args.count),
            dim(args.num_k_heads),
            dim(args.key_head_dim),
            dim(conv_dim),
            args.epsilon)?;
        launch!(self, DeltaNetDecodeMultiSnap, [dim(args.num_v_heads), 4, 1], 256;
            state.recurrent.pointer(),
            s0_rec,
            s1_rec,
            args.conv_scratch.pointer(),
            args.beta_in.pointer(),
            args.alpha_in.pointer(),
            args.ssm_a.pointer(),
            args.dt_bias.pointer(),
            args.output.pointer(),
            dim(args.count),
            dim(args.num_k_heads),
            dim(args.num_v_heads),
            dim(conv_dim),
            dim(args.beta_stride),
            dim(args.beta_offset),
            dim(args.alpha_stride),
            dim(args.alpha_offset),
            u32::from(args.cyclic_k_heads),
            u32::from(state.f32_state))?;
        launch!(self, GatedRmsNorm, [dim(args.count * args.num_v_heads), 1, 1], 128;
            args.output.pointer(),
            args.z_in.pointer(),
            args.norm_weight.pointer(),
            dim(args.count),
            dim(args.num_v_heads),
            dim(args.value_head_dim),
            dim(args.z_stride),
            dim(args.z_offset),
            u32::from(args.sigmoid_gate),
            args.epsilon)
    }
}

#[cfg(test)]
#[path = "deltanet_tests.rs"]
mod tests;
