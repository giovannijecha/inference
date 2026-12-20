//! Shared CUDA layer-step helpers reused by single-sequence (`execution_cuda.rs`)
//! and continuous-batching (`cuda_batch.rs`) execution for `inkling2_loop`.

use super::{
    weights::{AttnNorms, Layer, LoopCtrlSub, Network},
    workspace::{CudaConvState, CudaScratch},
};
use crate::{
    Result,
    arch::looped::LogicalStep,
    cuda::{
        Cuda,
        device::buffer::Buffer,
        moe::{cache::DisjointExpertCache, situ_moe::SituMoeArgs},
    },
    ops::{DeviceBackend, Ops},
    runtime::execution::CudaOut,
};

pub(super) fn upload_u32s(buf: &Buffer, vals: &[u32]) -> Result<()> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    buf.upload_bytes_at(0, &bytes)
}

impl Network<Cuda> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_loop_ctrl(
        &self,
        sub: &LoopCtrlSub<Cuda>,
        h: &mut Buffer,
        msg: &Buffer,
        s: &mut CudaScratch,
        d: usize,
        count: usize,
        eps: f32,
    ) -> Result<()> {
        self.device
            .run_pack_unorm_pair(h, msg, &mut s.pair_2d, d, count, eps)?;
        self.device
            .project(&sub.down, &s.pair_2d, &mut s.ctrl_z, count)?;
        self.device.project_group(
            [&sub.forget, &sub.gain],
            &s.ctrl_z,
            [&mut s.ctrl_f, &mut s.ctrl_g],
            count,
        )?;
        self.device
            .run_loop_ctrl_apply(h, msg, &s.ctrl_f, &s.ctrl_g, count * d)
    }

    /// Runs Block AttnRes -> loop message injection -> input norms -> Q/K/V/rel/gate/sink projections.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_attn_pre_conv(
        &self,
        phys: usize,
        layer: &Layer<Cuda>,
        s: &mut CudaScratch,
        count: usize,
        n_bank: usize,
        has_partial: bool,
        n_prev: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let dev = &self.device;
        let d = cfg.width;
        let tile = s.tile;
        let cbytes = count * d * 4;
        let partial_opt = has_partial.then_some(&s.partial);
        let has_msg = n_prev > 0 && layer.loop_ctrl.is_some();

        if layer.is_global {
            let rq = layer.attn_res_query.as_ref().unwrap();
            dev.run_attn_res_mix(
                &s.bank_main,
                partial_opt,
                rq,
                &mut s.qkv_in,
                d,
                count,
                tile,
                n_bank,
                3,
                cfg.epsilon,
            )?;
            s.q_in.copy_range_from(0, &s.qkv_in, 0, cbytes)?;
            s.k_in.copy_range_from(0, &s.qkv_in, cbytes, cbytes)?;
            s.v_in.copy_range_from(0, &s.qkv_in, 2 * cbytes, cbytes)?;
        } else if phys == 0 {
            s.q_in.copy_range_from(0, &s.bank_main, 0, cbytes)?;
            s.k_in.copy_range_from(0, &s.bank_main, 0, cbytes)?;
            s.v_in.copy_range_from(0, &s.bank_main, 0, cbytes)?;
        } else {
            let rq = layer.attn_res_query.as_ref().unwrap();
            dev.run_attn_res_mix(
                &s.bank_main,
                partial_opt,
                rq,
                &mut s.q_in,
                d,
                count,
                tile,
                n_bank,
                1,
                cfg.epsilon,
            )?;
            s.k_in.copy_range_from(0, &s.q_in, 0, cbytes)?;
            s.v_in.copy_range_from(0, &s.q_in, 0, cbytes)?;
        }

        if has_msg {
            let lc = layer.loop_ctrl.as_ref().unwrap();
            let mq3 = lc.msg_query.slice_words(0, 3 * d)?;
            dev.run_attn_res_mix(
                &s.bank_prev,
                None,
                &mq3,
                &mut s.qkv_in,
                d,
                count,
                tile,
                n_prev,
                3,
                cfg.epsilon,
            )?;
            let mut hq = s.q_in.slice_words(0, count * d)?;
            let mq = s.qkv_in.slice_words(0, count * d)?;
            self.apply_loop_ctrl(&lc.q, &mut hq, &mq, s, d, count, cfg.epsilon)?;
            let mut hk = s.k_in.slice_words(0, count * d)?;
            let mk = s.qkv_in.slice_words(count * d, count * d)?;
            self.apply_loop_ctrl(&lc.k, &mut hk, &mk, s, d, count, cfg.epsilon)?;
            let mut hv = s.v_in.slice_words(0, count * d)?;
            let mv = s.qkv_in.slice_words(2 * count * d, count * d)?;
            self.apply_loop_ctrl(&lc.v, &mut hv, &mv, s, d, count, cfg.epsilon)?;
        }

        match &layer.attn_norms {
            AttnNorms::Shared(w) if !has_msg => {
                dev.norm(&s.q_in, 0..count, w, cfg.epsilon, &mut s.qn)?;
                return dev.project_group(
                    [
                        &layer.wq,
                        &layer.wk,
                        &layer.wv,
                        &layer.wrel,
                        &layer.wgate,
                        &layer.wsink,
                    ],
                    &s.qn,
                    [
                        &mut s.q,
                        &mut s.k,
                        &mut s.v,
                        &mut s.rel,
                        &mut s.gate,
                        &mut s.sink,
                    ],
                    count,
                );
            }
            AttnNorms::Shared(w) => {
                dev.norm(&s.q_in, 0..count, w, cfg.epsilon, &mut s.qn)?;
                dev.norm(&s.k_in, 0..count, w, cfg.epsilon, &mut s.kn)?;
                dev.norm(&s.v_in, 0..count, w, cfg.epsilon, &mut s.vn)?;
            }
            AttnNorms::Separate { q, k, v } => {
                dev.norm(&s.q_in, 0..count, q, cfg.epsilon, &mut s.qn)?;
                dev.norm(&s.k_in, 0..count, k, cfg.epsilon, &mut s.kn)?;
                dev.norm(&s.v_in, 0..count, v, cfg.epsilon, &mut s.vn)?;
            }
        }

        dev.project_group(
            [&layer.wq, &layer.wrel, &layer.wgate, &layer.wsink],
            &s.qn,
            [&mut s.q, &mut s.rel, &mut s.gate, &mut s.sink],
            count,
        )?;
        dev.project(&layer.wk, &s.kn, &mut s.k, count)?;
        dev.project(&layer.wv, &s.vn, &mut s.v, count)
    }

    /// Runs K/V causal short convolutions (with dynamic projection on global layers).
    pub(super) fn run_attn_kv_conv(
        &self,
        layer: &Layer<Cuda>,
        conv: &mut CudaConvState,
        s: &mut CudaScratch,
        count: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let dev = &self.device;
        let kv_w = cfg.heads.kv_width();
        if layer.is_global {
            dev.project(
                layer.k_conv_proj.as_ref().unwrap(),
                &s.kn,
                &mut s.dyn_k,
                count,
            )?;
            dev.project(
                layer.v_conv_proj.as_ref().unwrap(),
                &s.vn,
                &mut s.dyn_v,
                count,
            )?;
            dev.run_sconv_causal_seq(
                &s.k,
                &mut conv.k_conv,
                &layer.k_conv,
                Some(&s.dyn_k),
                &mut s.k_conv_out,
                kv_w,
                count,
                cfg.l_cache,
                cfg.heads.width,
            )?;
            dev.run_sconv_causal_seq(
                &s.v,
                &mut conv.v_conv,
                &layer.v_conv,
                Some(&s.dyn_v),
                &mut s.v_conv_out,
                kv_w,
                count,
                cfg.l_cache,
                cfg.heads.width,
            )
        } else {
            dev.run_sconv_causal_seq(
                &s.k,
                &mut conv.k_conv,
                &layer.k_conv,
                None,
                &mut s.k_conv_out,
                kv_w,
                count,
                cfg.l_cache,
                0,
            )?;
            dev.run_sconv_causal_seq(
                &s.v,
                &mut conv.v_conv,
                &layer.v_conv,
                None,
                &mut s.v_conv_out,
                kv_w,
                count,
                cfg.l_cache,
                0,
            )
        }
    }

    /// Runs per-head Q/rel clip + global tau scaling, K clip, and V parameter-free RMSNorm.
    pub(super) fn run_attn_head_prep(
        &self,
        layer: &Layer<Cuda>,
        s: &mut CudaScratch,
        positions_dev: &Buffer,
        count: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let dev = &self.device;
        let (tau_floor, tau_alpha) = if layer.is_global {
            (cfg.log_scale_floor, cfg.log_scale_alpha)
        } else {
            (0, 0.0)
        };
        dev.run_head_l2_clip_scale_tau(
            &mut s.q,
            Some(&layer.q_clip),
            Some(positions_dev),
            cfg.heads.query,
            cfg.heads.width,
            count,
            cfg.qk_clip,
            cfg.epsilon,
            tau_floor,
            tau_alpha,
        )?;
        dev.run_head_l2_clip_scale_tau(
            &mut s.rel,
            Some(&layer.rel_clip),
            Some(positions_dev),
            cfg.heads.query,
            cfg.d_rel,
            count,
            cfg.rel_clip,
            cfg.epsilon,
            tau_floor,
            tau_alpha,
        )?;
        dev.run_head_l2_clip_scale_tau(
            &mut s.k_conv_out,
            None,
            None,
            cfg.heads.kv,
            cfg.heads.width,
            count,
            cfg.qk_clip,
            cfg.epsilon,
            0,
            0.0,
        )?;
        dev.run_head_rms_norm_inplace(
            &mut s.v_conv_out,
            cfg.heads.kv,
            cfg.heads.width,
            count,
            cfg.epsilon,
        )
    }

    /// Runs FFN AttnRes -> loop_ffn_ctrl -> ffn_norm -> router_logits projection.
    pub(super) fn run_ffn_pre_moe(
        &self,
        layer: &Layer<Cuda>,
        s: &mut CudaScratch,
        count: usize,
        n_bank: usize,
        n_prev: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let dev = &self.device;
        let d = cfg.width;
        let tile = s.tile;
        dev.run_attn_res_mix(
            &s.bank_main,
            Some(&s.partial),
            &layer.ffn_res_query,
            &mut s.ffn_in,
            d,
            count,
            tile,
            n_bank,
            1,
            cfg.epsilon,
        )?;
        if n_prev > 0
            && let Some(lc) = layer.loop_ctrl.as_ref()
        {
            let mq_f = lc.msg_query.slice_words(3 * d, d)?;
            dev.run_attn_res_mix(
                &s.bank_prev,
                None,
                &mq_f,
                &mut s.msg,
                d,
                count,
                tile,
                n_prev,
                1,
                cfg.epsilon,
            )?;
            let mut hf = s.ffn_in.slice_words(0, count * d)?;
            let m = s.msg.slice_words(0, count * d)?;
            self.apply_loop_ctrl(&lc.ffn, &mut hf, &m, s, d, count, cfg.epsilon)?;
        }
        dev.norm(
            &s.ffn_in,
            0..count,
            &layer.ffn_norm,
            cfg.epsilon,
            &mut s.ffn_normed,
        )?;
        dev.project(
            &layer.ffn_gate_inp,
            &s.ffn_normed,
            &mut s.router_logits,
            count,
        )
    }

    pub(super) fn finish_cuda_head(
        &self,
        last_count: usize,
        s: &mut CudaScratch,
        out: CudaOut<'_>,
    ) -> Result<Option<u32>> {
        let Some((dst, output)) = out.target() else {
            return Ok(None);
        };
        let cfg = &self.config;
        let d = cfg.width;
        let dev = &self.device;

        dev.run_attn_res_mix(
            &s.bank_main,
            None,
            &self.output_res_query,
            &mut s.ffn_in,
            d,
            last_count,
            s.tile,
            cfg.max_main_banks(),
            1,
            cfg.epsilon,
        )?;
        dev.norm(
            &s.ffn_in,
            (last_count - 1)..last_count,
            &self.output_norm,
            cfg.epsilon,
            &mut s.ffn_normed,
        )?;
        dev.logits_softcapped(
            &self.output,
            &s.ffn_normed,
            &mut s.logits,
            dst,
            Some(cfg.softcap),
        )?;
        let selected = dev.read_output(
            &s.logits,
            dst,
            output == crate::runtime::execution::Output::Greedy,
            output.sample(),
        )?;
        if selected.is_none() && dst.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::invalid("model produced non-finite logits"));
        }
        Ok(selected)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_post_router(
        &self,
        sched: LogicalStep,
        layer: &Layer<Cuda>,
        count: usize,
        allow_resident_fast: bool,
        conv_all: &mut [CudaConvState],
        s: &mut CudaScratch,
        moe_cache: &mut DisjointExpertCache,
        n_bank: &mut usize,
        has_partial: &mut bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let dev = &self.device;
        let d = cfg.width;
        let tile = s.tile;
        let phys = sched.physical_layer;
        let conv = &mut conv_all[sched.logical_layer];
        moe_cache.run_layer_moe_situ(
            dev,
            SituMoeArgs {
                layer_idx: phys,
                router_logits: &s.router_logits,
                router_bias: Some(&layer.exp_probs_b),
                gate_up_scales: layer.gu_scales_host.as_deref(),
                gate_up_scales_dev: layer.gu_scales_dev.as_ref(),
                down_scales_dev: layer.dn_scales_dev.as_ref(),
                input: &s.ffn_normed,
                output: &mut s.moe_out,
                gates: &mut s.moe_gates,
                up: &mut s.moe_up,
                projected: &mut s.moe_proj,
                count,
                top_k: cfg.top_k,
                weights_scale: cfg.expert_weights_scale,
                beta1: cfg.situ_beta,
                beta2: cfg.situ_linear_beta,
                allow_resident_fast,
            },
        )?;
        dev.run_sconv_causal_seq(
            &s.moe_out,
            &mut conv.ffn_post,
            &layer.ffn_post_conv,
            None,
            &mut s.ffn_post_out,
            d,
            count,
            cfg.l_cache,
            0,
        )?;
        dev.add_residual(&mut s.partial, &s.ffn_post_out, count * d)?;

        if (phys + 1).is_multiple_of(cfg.attn_res_block_size) {
            s.bank_main
                .copy_range_from(*n_bank * tile * d * 4, &s.partial, 0, count * d * 4)?;
            *n_bank += 1;
            *has_partial = false;
        }
        Ok(())
    }
}
