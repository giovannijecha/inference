//! Snapshot-capturing trunk verification pass for exact Qwen4 speculative
//! rollback (`K <= 2`): heavy projections run batched while stateful ops
//! (`PLE conv`, `DeltaNet`, `SparseAttn`) capture exact post-token snapshots.

use super::{
    ops::Qwen4Ops,
    weights::{MixerWeights, Network},
    workspace::{LayerState, Workspace},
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
    pub(super) fn run_ple_snaps(
        &self,
        idx: usize,
        count: usize,
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let Some(pw) = &self.layers[idx].ple else {
            return Ok(());
        };
        let Some(conv_st) = &mut work.ple_conv_states[idx] else {
            return Ok(());
        };
        let d = &self.device;
        let cfg = &self.config;
        let pcfg = cfg.ple.as_ref().expect("ple config");
        let sw = cfg.stream_width();
        let w = cfg.width;
        d.project_group(
            [&pw.key, &pw.value],
            &work.scratch.ple_emb,
            [&mut work.scratch.ple_key, &mut work.scratch.ple_val],
            count,
        )?;
        d.grouped_rms_norm(
            &work.scratch.ple_key,
            &pw.norm_key,
            &mut work.scratch.hc_up,
            count,
            cfg.hc_count,
            w,
            cfg.epsilon,
        )?;
        d.grouped_rms_norm(
            &work.scratch.hyper,
            &pw.norm_query,
            &mut work.scratch.hyper_normed,
            count,
            cfg.hc_count,
            w,
            cfg.epsilon,
        )?;
        d.ple_gate_value(
            &work.scratch.hc_up,
            &work.scratch.hyper_normed,
            &work.scratch.ple_val,
            &mut work.scratch.ple_gated,
            count,
            cfg.hc_count,
            w,
        )?;
        d.grouped_rms_norm(
            &work.scratch.ple_gated,
            &pw.norm_conv,
            &mut work.scratch.hyper_normed,
            count,
            cfg.hc_count,
            w,
            cfg.epsilon,
        )?;
        let ms = work.mtp.as_mut().expect("mtp workspace");
        for t in 0..count {
            d.copy_row(&work.scratch.hyper_normed, t, sw, &mut ms.row_a)?;
            d.copy_row(&work.scratch.ple_gated, t, sw, &mut ms.row_b)?;
            d.dilated_conv_silu_add(
                conv_st,
                &ms.row_a,
                &ms.row_b,
                &pw.conv1d,
                &mut ms.row_out,
                1,
                sw,
                pcfg.conv_kernel,
                pcfg.conv_dilation,
            )?;
            d.write_row(&ms.row_out, t, sw, &mut work.scratch.ple_out)?;
            if t + 1 < count
                && let Some(dst) = ms.snap_ple_conv[t].as_mut()
            {
                d.copy_dilated_state(conv_st, dst)?;
            }
        }
        d.add_residual(&mut work.scratch.hyper, &work.scratch.ple_out, count * sw)
    }

    pub(super) fn run_step_with_snaps(
        &self,
        batch: Batch,
        tokens: &[u32],
        prefetched_ple: &[f32],
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let count = batch.count;
        let w = cfg.width;

        // Enqueue GPU embedding + rotations before finishing remaining PLE lookup on CPU.
        d.prepare_batch(batch, tokens, &mut work.scratch.ids)?;
        let seq = Sequence {
            batch,
            ids: &work.scratch.ids,
        };
        d.rotations(&self.rotary_freqs, seq, &mut work.scratch.rotations)?;
        d.embedding(
            &self.embedding,
            w,
            tokens,
            &work.scratch.ids,
            &mut work.scratch.embed,
        )?;
        d.repeat_streams(
            &work.scratch.embed,
            &mut work.scratch.hyper,
            count,
            cfg.hc_count,
            w,
        )?;

        let has_ple = self.ple_table.is_some();
        self.upload_verify_ple(tokens, prefetched_ple, work)?;

        if (1..=3).contains(&count) && d.supports_cuda_graphs() {
            return self.run_main_layers_graphed(batch, tokens, work, true);
        }

        for idx in 0..cfg.main_layers {
            let layer = &self.layers[idx];
            if has_ple && self.layers[idx].ple.is_some() {
                self.run_ple_snaps(idx, count, work)?;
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
                    let ms = work.mtp.as_mut().expect("mtp workspace");
                    let qkv_w = cfg.ssm_qkv_gate_dim();
                    let ba_w = 2 * cfg.ssm_num_v_heads;
                    let val_w = cfg.ssm_value_dim();
                    let [s0_vec, s1_vec] = &mut ms.snap_delta;
                    let used_fused = d.deltanet_multi_snap(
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
                            qkv_stride: qkv_w,
                            z_in: &work.scratch.qkv_gate,
                            z_stride: qkv_w,
                            z_offset: cfg.ssm_qkv_dim(),
                            beta_in: &work.scratch.beta_alpha,
                            beta_stride: ba_w,
                            beta_offset: 0,
                            alpha_in: &work.scratch.beta_alpha,
                            alpha_stride: ba_w,
                            alpha_offset: cfg.ssm_num_v_heads,
                            conv_weight: &dw.conv1d,
                            ssm_a: &dw.ssm_a,
                            dt_bias: &dw.dt_bias,
                            norm_weight: &dw.norm,
                            conv_scratch: &mut work.scratch.conv_scratch,
                            output: &mut work.scratch.delta_out,
                        },
                        (count > 1).then(|| s0_vec[idx].as_mut()).flatten(),
                        (count > 2).then(|| s1_vec[idx].as_mut()).flatten(),
                    )?;
                    if !used_fused {
                        for t in 0..count {
                            d.copy_row(&work.scratch.qkv_gate, t, qkv_w, &mut ms.row_a)?;
                            d.copy_row(&work.scratch.beta_alpha, t, ba_w, &mut ms.row_b)?;
                            d.deltanet(
                                st,
                                DeltaNet {
                                    count: 1,
                                    conv_kernel: cfg.ssm_conv_kernel,
                                    num_k_heads: cfg.ssm_num_k_heads,
                                    num_v_heads: cfg.ssm_num_v_heads,
                                    key_head_dim: cfg.ssm_key_head_dim,
                                    value_head_dim: cfg.ssm_value_head_dim,
                                    cyclic_k_heads: true,
                                    sigmoid_gate: true,
                                    epsilon: cfg.epsilon,
                                    qkv_in: &ms.row_a,
                                    qkv_stride: qkv_w,
                                    z_in: &ms.row_a,
                                    z_stride: qkv_w,
                                    z_offset: cfg.ssm_qkv_dim(),
                                    beta_in: &ms.row_b,
                                    beta_stride: ba_w,
                                    beta_offset: 0,
                                    alpha_in: &ms.row_b,
                                    alpha_stride: ba_w,
                                    alpha_offset: cfg.ssm_num_v_heads,
                                    conv_weight: &dw.conv1d,
                                    ssm_a: &dw.ssm_a,
                                    dt_bias: &dw.dt_bias,
                                    norm_weight: &dw.norm,
                                    conv_scratch: &mut work.scratch.conv_scratch,
                                    output: &mut ms.row_out,
                                },
                            )?;
                            d.write_row(&ms.row_out, t, val_w, &mut work.scratch.delta_out)?;
                            if t + 1 < count
                                && let Some(dst) = ms.snap_delta[t][idx].as_mut()
                            {
                                d.copy_delta_state(st, dst)?;
                            }
                        }
                    }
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
                    let ms = work.mtp.as_mut().expect("mtp workspace");
                    if let Some(dst) = ms.snap_indexer[0][idx].as_mut() {
                        d.capture_indexer_snap(st, dst)?;
                    }
                    if let Some(k_buf) = ms.snap_idx_k[idx].as_mut() {
                        d.copy_rows(
                            &work.scratch.idx_k,
                            0,
                            k_buf,
                            0,
                            count,
                            cfg.indexer.head_dim,
                        )?;
                    }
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
                w,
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
                w,
            )?;
        }
        Ok(())
    }

    pub(super) fn score_verify_greedy_batch(
        &self,
        work: &mut Workspace<D>,
        n: usize,
    ) -> Result<Option<Vec<u32>>> {
        let d = &self.device;
        let cfg = &self.config;
        let w = cfg.width;
        let ms = work.mtp.as_mut().expect("mtp workspace");
        d.grouped_rms_norm(
            &ms.verify_hyper,
            &self.output_hc_norm,
            &mut work.scratch.hyper_normed,
            n,
            cfg.hc_count,
            w,
            cfg.epsilon,
        )?;
        d.project(
            &self.output_hc_down,
            &work.scratch.hyper_normed,
            &mut work.scratch.hc_proj,
            n,
        )?;
        d.hc_silu_and_inject(
            &work.scratch.hc_proj,
            &mut work.scratch.hc_low,
            None,
            n,
            cfg.hc_count,
            cfg.hc_low_rank,
        )?;
        d.project(
            &self.output_hc_up,
            &work.scratch.hc_low,
            &mut work.scratch.hc_up,
            n,
        )?;
        d.hc_sigmoid_mean(
            &work.scratch.hc_up,
            &work.scratch.hyper_normed,
            &mut work.scratch.mixed,
            n,
            cfg.hc_count,
            w,
        )?;
        d.batch_greedy_logits(
            &self.output,
            &work.scratch.mixed,
            &mut ms.verify_logits,
            &mut ms.verify_selected,
            &work.logits,
            n,
        )
    }

    pub(super) fn score_verify_row(
        &self,
        work: &mut Workspace<D>,
        row: usize,
        host: &mut [f32],
        greedy: bool,
    ) -> Result<Option<u32>> {
        let sw = self.config.stream_width();
        self.device.copy_row(
            &work.mtp.as_ref().unwrap().verify_hyper,
            row,
            sw,
            &mut work.scratch.hyper,
        )?;
        self.finish_logits(work, 1, host)?;
        self.device.read_output(&work.logits, host, greedy, None)
    }

    pub(super) fn capture_trunk_snap(
        &self,
        work: &mut Workspace<D>,
        snap_idx: usize,
    ) -> Result<()> {
        let d = &self.device;
        let ms = work.mtp.as_mut().expect("mtp workspace");
        for (idx, state) in work.states.iter().enumerate() {
            match state {
                LayerState::DeltaNet(st) => {
                    if let Some(dst) = ms.snap_delta[snap_idx][idx].as_mut() {
                        d.copy_delta_state(st, dst)?;
                    }
                }
                LayerState::FullSparseGqa(st) => {
                    if let Some(dst) = ms.snap_indexer[snap_idx][idx].as_mut() {
                        d.capture_indexer_snap(st, dst)?;
                    }
                }
            }
        }
        if let Some(dst) = ms.snap_ple_conv[snap_idx].as_mut() {
            for src in work.ple_conv_states.iter().flatten() {
                d.copy_dilated_state(src, dst)?;
            }
        }
        Ok(())
    }

    pub(super) fn rollback_trunk(
        &self,
        work: &mut Workspace<D>,
        total_committed: usize,
        batched_sparse: bool,
    ) -> Result<()> {
        let d = &self.device;
        let snap_idx = total_committed - 1;
        let ms = work.mtp.as_ref().expect("mtp workspace");
        for (idx, state) in work.states.iter_mut().enumerate() {
            match state {
                LayerState::DeltaNet(st) => {
                    if let Some(src) = &ms.snap_delta[snap_idx][idx] {
                        d.copy_delta_state(src, st)?;
                    }
                }
                LayerState::FullSparseGqa(st) => {
                    if batched_sparse {
                        if let Some(src) = &ms.snap_indexer[0][idx] {
                            d.restore_indexer(st, src)?;
                        }
                        if let (Some(k_buf), MixerWeights::FullSparseGqa(aw)) =
                            (&ms.snap_idx_k[idx], &self.layers[idx].mixer)
                        {
                            d.append_indexer_k_only(
                                st,
                                k_buf,
                                &aw.idx_k_norm,
                                &self.rotary_freqs,
                                total_committed,
                                self.config.epsilon,
                            )?;
                        }
                    } else if let Some(src) = &ms.snap_indexer[snap_idx][idx] {
                        d.restore_indexer(st, src)?;
                    }
                }
            }
        }
        if let Some(src) = &ms.snap_ple_conv[snap_idx] {
            for st in work.ple_conv_states.iter_mut().flatten() {
                d.copy_dilated_state(src, st)?;
            }
        }
        Ok(())
    }
}
