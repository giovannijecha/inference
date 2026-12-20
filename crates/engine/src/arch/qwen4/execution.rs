//! Unified CPU/CUDA prefill and incremental decode execution for Qwen4 (`qwen4exp`).

use super::{
    ops::Qwen4Ops,
    weights::{HcWeights, MixerWeights, Network, PleLayerWeights, SharedExpertWeights},
    workspace::{LayerState, Scratch, Workspace},
};
use crate::{
    Error, Result,
    ops::DeltaNet,
    ops::{Batch, Sequence},
};

impl<D: Qwen4Ops + 'static> Network<D>
where
    D::Buffer: 'static,
{
    pub(crate) fn evaluate(
        &self,
        tokens: &[u32],
        position: usize,
        work: &mut Workspace<D>,
        host: Option<&mut [f32]>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        self.evaluate_inner(tokens, position, work, host, greedy, None)
    }

    pub(crate) fn evaluate_sampled(
        &self,
        tokens: &[u32],
        position: usize,
        work: &mut Workspace<D>,
        host: &mut [f32],
        options: crate::SamplingOptions,
        draw: f64,
    ) -> Result<Option<u32>> {
        self.evaluate_inner(
            tokens,
            position,
            work,
            Some(host),
            false,
            Some((options, draw)),
        )
    }

    pub(crate) fn execute(
        &self,
        request: crate::runtime::execution::Request<'_>,
        work: &mut Workspace<D>,
    ) -> Result<Option<u32>> {
        use crate::runtime::execution::Output;
        let sampled = request.output.sample();
        let greedy = request.output == Output::Greedy;
        self.evaluate_inner(
            request.tokens,
            request.start,
            work,
            request.host(),
            greedy,
            sampled,
        )
    }

    fn evaluate_inner(
        &self,
        tokens: &[u32],
        position: usize,
        work: &mut Workspace<D>,
        host: Option<&mut [f32]>,
        greedy: bool,
        sampled: Option<(crate::SamplingOptions, f64)>,
    ) -> Result<Option<u32>> {
        if tokens.is_empty()
            || position
                .checked_add(tokens.len())
                .is_none_or(|end| end > work.context)
        {
            return Err(Error::invalid("Qwen4 token batch out of context range"));
        }
        let _guard = self.device.enter()?;
        let tile_cfg = self.device.tile_size(work.context);
        let partial_tiles = tile_cfg.partial;
        let tile = if partial_tiles {
            work.scratch.cap.max(1)
        } else {
            tile_cfg.capacity.clamp(1, work.scratch.cap.max(1))
        };
        let mut last_count = 0;
        for (batch, slice) in
            crate::runtime::execution::tiles(tokens, position, tile, partial_tiles)
        {
            let count = batch.count;
            let cursor = batch.start;
            self.run_step(batch, slice, work)?;
            if host.is_none()
                && self.mtp_draft_depth > 0
                && let Some(mtp) = &self.mtp
                && work.mtp.is_some()
            {
                self.run_mtp_prefill_tile(mtp, slice, cursor, work)?;
            }
            last_count = count;
        }

        let Some(logits_host) = host else {
            self.device.synchronize()?;
            return Ok(None);
        };
        self.finish_logits(work, last_count, logits_host)?;
        self.device
            .read_output(&work.logits, logits_host, greedy, sampled)
    }

    pub(super) fn run_step(
        &self,
        batch: Batch,
        tokens: &[u32],
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let count = batch.count;

        d.prepare_batch(batch, tokens, &mut work.scratch.ids)?;
        d.embedding(
            &self.embedding,
            cfg.width,
            tokens,
            &work.scratch.ids,
            &mut work.scratch.embed,
        )?;
        d.repeat_streams(
            &work.scratch.embed,
            &mut work.scratch.hyper,
            count,
            cfg.hc_count,
            cfg.width,
        )?;
        let seq = Sequence {
            batch,
            ids: &work.scratch.ids,
        };
        d.rotations(&self.rotary_freqs, seq, &mut work.scratch.rotations)?;

        let has_ple = self.ple_table.is_some();
        if let (Some(table), Some(hist)) = (&self.ple_table, &mut work.ple_history) {
            let mut host_ple = vec![0.0_f32; count * cfg.width];
            table.lookup_batch(hist, tokens, &mut host_ple)?;
            d.upload_f32(&mut work.scratch.ple_emb, &host_ple)?;
        }

        if count == 1 && d.supports_cuda_graphs() {
            return self.run_main_layers_graphed(batch, tokens, work, false);
        }

        for idx in 0..cfg.main_layers {
            let layer = &self.layers[idx];
            if has_ple
                && let (Some(pw), Some(conv_st)) = (&layer.ple, &mut work.ple_conv_states[idx])
            {
                self.run_ple(pw, conv_st, count, &mut work.scratch)?;
            }

            self.run_hc_mix(&layer.hc_attn, count, &mut work.scratch)?;

            match (&layer.mixer, &mut work.states[idx]) {
                (MixerWeights::DeltaNet(dw), LayerState::DeltaNet(st)) => {
                    d.project_group(
                        [&dw.qkv_gate, &dw.beta_alpha],
                        &work.scratch.mixed,
                        [&mut work.scratch.qkv_gate, &mut work.scratch.beta_alpha],
                        count,
                    )?;
                    d.deltanet(
                        st,
                        DeltaNet {
                            count,
                            conv_kernel: cfg.ssm_conv_kernel,
                            num_k_heads: cfg.ssm_num_k_heads,
                            num_v_heads: cfg.ssm_num_v_heads,
                            key_head_dim: cfg.ssm_key_head_dim,
                            value_head_dim: cfg.ssm_value_head_dim,
                            cyclic_k_heads: true,
                            sigmoid_gate: true,
                            epsilon: cfg.epsilon,
                            qkv_in: &work.scratch.qkv_gate,
                            qkv_stride: cfg.ssm_qkv_gate_dim(),
                            z_in: &work.scratch.qkv_gate,
                            z_stride: cfg.ssm_qkv_gate_dim(),
                            z_offset: cfg.ssm_qkv_dim(),
                            beta_in: &work.scratch.beta_alpha,
                            beta_stride: 2 * cfg.ssm_num_v_heads,
                            beta_offset: 0,
                            alpha_in: &work.scratch.beta_alpha,
                            alpha_stride: 2 * cfg.ssm_num_v_heads,
                            alpha_offset: cfg.ssm_num_v_heads,
                            conv_weight: &dw.conv1d,
                            ssm_a: &dw.ssm_a,
                            dt_bias: &dw.dt_bias,
                            norm_weight: &dw.norm,
                            conv_scratch: &mut work.scratch.conv_scratch,
                            output: &mut work.scratch.delta_out,
                        },
                    )?;
                    d.project(
                        &dw.out,
                        &work.scratch.delta_out,
                        &mut work.scratch.branch,
                        count,
                    )?;
                }
                (MixerWeights::FullSparseGqa(aw), LayerState::FullSparseGqa(st)) => {
                    d.project_group(
                        [&aw.q, &aw.k, &aw.v, &aw.idx_q_proj, &aw.idx_k_proj],
                        &work.scratch.mixed,
                        [
                            &mut work.scratch.q_and_gate,
                            &mut work.scratch.k_in,
                            &mut work.scratch.v_in,
                            &mut work.scratch.idx_q,
                            &mut work.scratch.idx_k,
                        ],
                        count,
                    )?;
                    d.sparse_gated_attention(
                        st,
                        &mut work.scratch.sparse_scratch,
                        cfg.heads,
                        cfg.rotary_dim,
                        cfg.epsilon,
                        batch.start,
                        count,
                        &work.scratch.q_and_gate,
                        &work.scratch.k_in,
                        &work.scratch.v_in,
                        &aw.q_norm,
                        &aw.k_norm,
                        &work.scratch.rotations,
                        &work.scratch.idx_q,
                        &work.scratch.idx_k,
                        &aw.idx_q_norm,
                        &aw.idx_k_norm,
                        &self.rotary_freqs,
                        &mut work.scratch.q_scratch,
                        &mut work.scratch.gate_scratch,
                        &mut work.scratch.k_scratch,
                        &mut work.scratch.attn_out,
                    )?;
                    d.project(
                        &aw.output,
                        &work.scratch.attn_out,
                        &mut work.scratch.branch,
                        count,
                    )?;
                }
                _ => return Err(Error::invalid("Qwen4 layer weight/state kind mismatch")),
            }

            d.hc_inject_add(
                &mut work.scratch.hyper,
                &work.scratch.branch,
                &work.scratch.hc_inject,
                count,
                cfg.hc_count,
                cfg.width,
            )?;

            self.run_hc_mix(&layer.hc_ffn, count, &mut work.scratch)?;
            d.project(
                &layer.router,
                &work.scratch.mixed,
                &mut work.scratch.router,
                count,
            )?;
            self.run_routed_moe(idx, count, &mut work.scratch)?;
            self.run_shared_expert(&layer.shared, count, &mut work.scratch)?;

            d.hc_inject_add(
                &mut work.scratch.hyper,
                &work.scratch.branch,
                &work.scratch.hc_inject,
                count,
                cfg.hc_count,
                cfg.width,
            )?;
        }
        Ok(())
    }

    pub(super) fn run_shared_expert(
        &self,
        sh: &SharedExpertWeights<D>,
        count: usize,
        s: &mut Scratch<D>,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        d.project(&sh.gate_inp, &s.mixed, &mut s.sh_scalar, count)?;
        d.gated_projection(
            [&sh.gate, &sh.up],
            &s.mixed,
            &mut s.sh_gate,
            &mut s.sh_up,
            count,
            count * cfg.shared_ffn,
        )?;
        d.project(&sh.down, &s.sh_gate, &mut s.sh_out, count)?;
        d.scale_add_sigmoid_gate(&mut s.branch, &s.sh_out, &s.sh_scalar, count, cfg.width)
    }

    pub(super) fn run_hc_mix(
        &self,
        hc: &HcWeights<D>,
        count: usize,
        s: &mut Scratch<D>,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        d.grouped_rms_norm(
            &s.hyper,
            &hc.norm,
            &mut s.hyper_normed,
            count,
            cfg.hc_count,
            cfg.width,
            cfg.epsilon,
        )?;
        d.project(&hc.down_inject, &s.hyper_normed, &mut s.hc_proj, count)?;
        d.hc_silu_and_inject(
            &s.hc_proj,
            &mut s.hc_low,
            Some(&mut s.hc_inject),
            count,
            cfg.hc_count,
            cfg.hc_low_rank,
        )?;
        d.project(&hc.up, &s.hc_low, &mut s.hc_up, count)?;
        d.hc_sigmoid_mean(
            &s.hc_up,
            &s.hyper_normed,
            &mut s.mixed,
            count,
            cfg.hc_count,
            cfg.width,
        )
    }

    pub(super) fn run_ple(
        &self,
        pw: &PleLayerWeights<D>,
        conv_st: &mut D::DilatedState,
        count: usize,
        s: &mut Scratch<D>,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let pcfg = cfg.ple.as_ref().expect("ple config");
        let sw = cfg.stream_width();

        d.project_group(
            [&pw.key, &pw.value],
            &s.ple_emb,
            [&mut s.ple_key, &mut s.ple_val],
            count,
        )?;
        d.grouped_rms_norm(
            &s.ple_key,
            &pw.norm_key,
            &mut s.hc_up,
            count,
            cfg.hc_count,
            cfg.width,
            cfg.epsilon,
        )?;
        d.grouped_rms_norm(
            &s.hyper,
            &pw.norm_query,
            &mut s.hyper_normed,
            count,
            cfg.hc_count,
            cfg.width,
            cfg.epsilon,
        )?;
        d.ple_gate_value(
            &s.hc_up,
            &s.hyper_normed,
            &s.ple_val,
            &mut s.ple_gated,
            count,
            cfg.hc_count,
            cfg.width,
        )?;
        d.grouped_rms_norm(
            &s.ple_gated,
            &pw.norm_conv,
            &mut s.hyper_normed,
            count,
            cfg.hc_count,
            cfg.width,
            cfg.epsilon,
        )?;
        d.dilated_conv_silu_add(
            conv_st,
            &s.hyper_normed,
            &s.ple_gated,
            &pw.conv1d,
            &mut s.ple_out,
            count,
            sw,
            pcfg.conv_kernel,
            pcfg.conv_dilation,
        )?;
        d.add_residual(&mut s.hyper, &s.ple_out, count * sw)
    }

    pub(super) fn finish_logits(
        &self,
        work: &mut Workspace<D>,
        last_count: usize,
        logits_host: &mut [f32],
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let last_idx = last_count - 1;
        d.grouped_rms_norm(
            &work.scratch.hyper,
            &self.output_hc_norm,
            &mut work.scratch.hyper_normed,
            last_count,
            cfg.hc_count,
            cfg.width,
            cfg.epsilon,
        )?;
        d.project(
            &self.output_hc_down,
            &work.scratch.hyper_normed,
            &mut work.scratch.hc_proj,
            last_count,
        )?;
        d.hc_silu_and_inject(
            &work.scratch.hc_proj,
            &mut work.scratch.hc_low,
            None,
            last_count,
            cfg.hc_count,
            cfg.hc_low_rank,
        )?;
        d.project(
            &self.output_hc_up,
            &work.scratch.hc_low,
            &mut work.scratch.hc_up,
            last_count,
        )?;
        d.hc_sigmoid_mean(
            &work.scratch.hc_up,
            &work.scratch.hyper_normed,
            &mut work.scratch.mixed,
            last_count,
            cfg.hc_count,
            cfg.width,
        )?;
        if last_idx == 0 {
            d.logits(
                &self.output,
                &work.scratch.mixed,
                &mut work.logits,
                logits_host,
            )
        } else {
            d.copy_row(
                &work.scratch.mixed,
                last_idx,
                cfg.width,
                &mut work.scratch.branch,
            )?;
            d.logits(
                &self.output,
                &work.scratch.branch,
                &mut work.logits,
                logits_host,
            )
        }
    }
}
