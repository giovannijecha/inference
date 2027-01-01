//! Single-step `blk.40` MTP forward pass and exact state rollback for Qwen4.

use super::{
    config::{Config, LayerKind},
    mtp::MtpWeights,
    ops::Qwen4Ops,
    weights::{MixerWeights, Network, load_matrix, load_one_layer},
    workspace::Workspace,
};
use crate::{
    Error, Result,
    format::gguf::Gguf,
    ops::{Batch, Sequence},
};

impl<D: Qwen4Ops> MtpWeights<D> {
    pub(super) fn load(gguf: &mut Gguf, device: &D, config: &Config) -> Result<Self> {
        let idx = config.main_layers;
        let w = config.width;
        let sw = config.stream_width();
        let lr = config.hc_low_rank;
        let p = |s: &str| format!("blk.{idx}.nextn.{s}");
        let enorm = device.vector(gguf.floats(&p("enorm.weight"), &[w])?)?;
        let hnorm = device.vector(gguf.floats(&p("hnorm.weight"), &[sw])?)?;
        let eh_proj = load_matrix(gguf, device, &p("eh_proj.weight"), 2 * w, w)?;
        let hc_head_norm = device.vector(gguf.floats(&p("hc_head_norm.weight"), &[sw])?)?;
        let hc_head_down = load_matrix(gguf, device, &p("hc_head_down.weight"), sw, lr)?;
        let hc_head_up = load_matrix(gguf, device, &p("hc_head_up.weight"), lr, sw)?;
        let kind = LayerKind::FullSparseGqa {
            compress_ratio: config.indexer.compress_ratio,
        };
        let layer = load_one_layer(gguf, device, config, idx, kind, false)?;
        Ok(Self {
            enorm,
            hnorm,
            eh_proj,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            layer,
            expert_layer_idx: idx,
        })
    }
}

impl<D: Qwen4Ops + 'static> Network<D>
where
    D::Buffer: 'static,
{
    /// Runs `blk.40` (FullSparseGqa + MoE + shared) on `count` rows already prepared
    /// in `work.scratch.hyper` with `rotations` at `mtp_pos..mtp_pos + count`.
    fn run_mtp_block(
        &self,
        mtp: &MtpWeights<D>,
        mtp_pos: usize,
        count: usize,
        rotations_from_row: bool,
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let w = cfg.width;

        self.run_hc_mix(&mtp.layer.hc_attn, count, &mut work.scratch)?;
        let MixerWeights::FullSparseGqa(aw) = &mtp.layer.mixer else {
            return Err(Error::invalid("Qwen4 MTP layer must be FullSparseGqa"));
        };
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
        let rots = if rotations_from_row {
            &ms.row_rot
        } else {
            &work.scratch.rotations
        };
        d.sparse_gated_attention(
            &mut ms.attn_state,
            &mut work.scratch.sparse_scratch,
            cfg.heads,
            cfg.rotary_dim,
            cfg.epsilon,
            mtp_pos,
            count,
            &work.scratch.q_and_gate,
            &work.scratch.k_in,
            &work.scratch.v_in,
            &aw.q_norm,
            &aw.k_norm,
            rots,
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
        d.hc_inject_add(
            &mut work.scratch.hyper,
            &work.scratch.branch,
            &work.scratch.hc_inject,
            count,
            cfg.hc_count,
            w,
        )?;

        self.run_hc_mix(&mtp.layer.hc_ffn, count, &mut work.scratch)?;
        d.project(
            &mtp.layer.router,
            &work.scratch.mixed,
            &mut work.scratch.router,
            count,
        )?;
        self.run_routed_moe(mtp.expert_layer_idx, count, &mut work.scratch)?;
        self.run_shared_expert(&mtp.layer.shared, count, &mut work.scratch)?;
        d.hc_inject_add(
            &mut work.scratch.hyper,
            &work.scratch.branch,
            &work.scratch.hc_inject,
            count,
            cfg.hc_count,
            w,
        )
    }

    /// Advances `blk.40` MTP by 1 token at `mtp_pos` using `(token, prev_hyper)`.
    /// Updates `mtp.mtp_hyper` in place and optionally computes logits or greedy argmax.
    #[allow(clippy::too_many_arguments)]
    /// Enqueues one `blk.40` MTP forward pass on device through `d.logits` without
    /// waiting for host readback, allowing CPU work (e.g. PLE NVMe lookup) to overlap.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_mtp_step(
        &self,
        mtp: &MtpWeights<D>,
        token: u32,
        use_last_trunk: bool,
        verify_row: Option<usize>,
        mtp_pos: usize,
        work: &mut Workspace<D>,
        wants_logits: bool,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let sw = cfg.stream_width();
        let w = cfg.width;
        let ms = work.mtp.as_mut().expect("mtp workspace");

        let batch = Batch {
            start: mtp_pos,
            count: 1,
        };
        let toks = std::slice::from_ref(&token);
        d.prepare_batch(batch, toks, &mut ms.row_ids)?;
        d.embedding(&self.embedding, w, toks, &ms.row_ids, &mut ms.e_buf)?;
        d.norm(&ms.e_buf, 0..1, &mtp.enorm, cfg.epsilon, &mut ms.e_norm)?;
        if let Some(row) = verify_row {
            d.copy_row(&ms.verify_hyper, row, sw, &mut work.scratch.hyper)?;
            d.grouped_rms_norm(
                &work.scratch.hyper,
                &mtp.hnorm,
                &mut ms.h_norm,
                1,
                cfg.hc_count,
                w,
                cfg.epsilon,
            )?;
        } else if use_last_trunk {
            d.grouped_rms_norm(
                &ms.last_trunk_hyper,
                &mtp.hnorm,
                &mut ms.h_norm,
                1,
                cfg.hc_count,
                w,
                cfg.epsilon,
            )?;
        } else {
            d.grouped_rms_norm(
                &ms.mtp_hyper,
                &mtp.hnorm,
                &mut ms.h_norm,
                1,
                cfg.hc_count,
                w,
                cfg.epsilon,
            )?;
        }
        d.pack_eh_streams(&ms.e_norm, &ms.h_norm, &mut ms.eh_in, 1, cfg.hc_count, w)?;
        d.project(
            &mtp.eh_proj,
            &ms.eh_in,
            &mut work.scratch.hyper,
            cfg.hc_count,
        )?;
        let seq = Sequence {
            batch,
            ids: &ms.row_ids,
        };
        d.rotations(&self.rotary_freqs, seq, &mut ms.row_rot)?;
        self.run_mtp_block(mtp, mtp_pos, 1, true, work)?;
        let ms = work.mtp.as_mut().expect("mtp workspace");
        d.copy_row(&work.scratch.hyper, 0, sw, &mut ms.mtp_hyper)?;

        if !wants_logits {
            return Ok(());
        }
        d.grouped_rms_norm(
            &ms.mtp_hyper,
            &mtp.hc_head_norm,
            &mut work.scratch.hyper_normed,
            1,
            cfg.hc_count,
            w,
            cfg.epsilon,
        )?;
        d.project(
            &mtp.hc_head_down,
            &work.scratch.hyper_normed,
            &mut work.scratch.hc_proj,
            1,
        )?;
        d.hc_silu_and_inject(
            &work.scratch.hc_proj,
            &mut work.scratch.hc_low,
            None,
            1,
            cfg.hc_count,
            cfg.hc_low_rank,
        )?;
        d.project(
            &mtp.hc_head_up,
            &work.scratch.hc_low,
            &mut work.scratch.hc_up,
            1,
        )?;
        d.hc_sigmoid_mean(
            &work.scratch.hc_up,
            &work.scratch.hyper_normed,
            &mut work.scratch.mixed,
            1,
            cfg.hc_count,
            w,
        )?;
        d.logits(
            &self.output,
            &work.scratch.mixed,
            &mut work.logits,
            &mut ms.draft_logits,
        )
    }

    /// Batched `blk.40` prefill priming over a trunk tile (`count` tokens at `cursor`).
    pub(super) fn run_mtp_prefill_tile(
        &self,
        mtp: &MtpWeights<D>,
        slice: &[u32],
        cursor: usize,
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let count = slice.len();
        if count == 0 {
            return Ok(());
        }
        let d = &self.device;
        let cfg = &self.config;
        let w = cfg.width;
        let sw = cfg.stream_width();
        let ms = work.mtp.as_mut().expect("mtp workspace");

        d.copy_rows(&work.scratch.hyper, 0, &mut ms.tile_hyper, 0, count, sw)?;
        let can_batch = self.device.tile_size(work.context).partial;
        if let Some(mtp_start_row) = ms.progress.tile_offset(cursor, count) {
            let n_mtp = count - mtp_start_row;
            if can_batch && n_mtp > 1 {
                let mtp_pos_start = if cursor == 0 { 0 } else { cursor - 1 };
                let mtp_toks = &slice[mtp_start_row..];
                if cursor == 0 {
                    d.copy_rows(&ms.tile_hyper, 0, &mut ms.prefill_prev, 0, n_mtp, sw)?;
                } else {
                    d.copy_rows(&ms.last_trunk_hyper, 0, &mut ms.prefill_prev, 0, 1, sw)?;
                    d.copy_rows(&ms.tile_hyper, 0, &mut ms.prefill_prev, 1, n_mtp - 1, sw)?;
                }
                let batch = Batch {
                    start: mtp_pos_start,
                    count: n_mtp,
                };
                d.prepare_batch(batch, mtp_toks, &mut work.scratch.ids)?;
                d.embedding(
                    &self.embedding,
                    w,
                    mtp_toks,
                    &work.scratch.ids,
                    &mut ms.e_buf,
                )?;
                d.norm(&ms.e_buf, 0..n_mtp, &mtp.enorm, cfg.epsilon, &mut ms.e_norm)?;
                d.grouped_rms_norm(
                    &ms.prefill_prev,
                    &mtp.hnorm,
                    &mut ms.h_norm,
                    n_mtp,
                    cfg.hc_count,
                    w,
                    cfg.epsilon,
                )?;
                d.pack_eh_streams(
                    &ms.e_norm,
                    &ms.h_norm,
                    &mut ms.eh_in,
                    n_mtp,
                    cfg.hc_count,
                    w,
                )?;
                d.project(
                    &mtp.eh_proj,
                    &ms.eh_in,
                    &mut work.scratch.hyper,
                    n_mtp * cfg.hc_count,
                )?;
                let seq = Sequence {
                    batch,
                    ids: &work.scratch.ids,
                };
                d.rotations(&self.rotary_freqs, seq, &mut work.scratch.rotations)?;
                self.run_mtp_block(mtp, mtp_pos_start, n_mtp, false, work)?;
                let ms = work.mtp.as_mut().expect("mtp workspace");
                d.copy_row(&work.scratch.hyper, n_mtp - 1, sw, &mut ms.mtp_hyper)?;
                ms.progress.advance(cursor + count - 1);
            } else {
                for (row, &tok) in slice.iter().enumerate() {
                    let pos = cursor + row;
                    if pos > 0 && work.mtp.as_ref().is_some_and(|m| m.progress.ready(pos)) {
                        self.run_mtp_step(mtp, tok, true, None, pos - 1, work, false, true)?;
                        work.mtp.as_mut().unwrap().progress.advance(pos);
                    }
                    let ms = work.mtp.as_mut().unwrap();
                    d.copy_row(&ms.tile_hyper, row, sw, &mut ms.last_trunk_hyper)?;
                    if pos == 0 {
                        ms.progress.advance(0);
                    }
                }
                return Ok(());
            }
        }

        let ms = work.mtp.as_mut().expect("mtp workspace");
        d.copy_row(&ms.tile_hyper, count - 1, sw, &mut ms.last_trunk_hyper)?;
        if cursor == 0 && count == 1 {
            ms.progress.advance(0);
        }
        Ok(())
    }

    /// Advances `blk.40` MTP state across `tokens` (`1..=3`) in one batched call
    /// (reading `blk.40` weights and indexer `comp_k` once instead of serially per token).
    pub(super) fn run_mtp_sync_batch(
        &self,
        mtp: &MtpWeights<D>,
        tokens: &[u32],
        prepend_last_trunk: bool,
        mtp_pos_start: usize,
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let count = tokens.len();
        if count == 0 {
            return Ok(());
        }
        if count == 1 || !self.device.tile_size(work.context).partial {
            for (i, (tok, vrow)) in
                crate::execution::speculative::progress::sync_rows(tokens, prepend_last_trunk)
                    .enumerate()
            {
                let use_last = vrow.is_none();
                self.run_mtp_step(
                    mtp,
                    tok,
                    use_last,
                    vrow,
                    mtp_pos_start + i,
                    work,
                    false,
                    true,
                )?;
            }
            return Ok(());
        }
        let d = &self.device;
        let cfg = &self.config;
        let w = cfg.width;
        let sw = cfg.stream_width();
        let ms = work.mtp.as_mut().expect("mtp workspace");
        if prepend_last_trunk {
            d.copy_rows(&ms.last_trunk_hyper, 0, &mut ms.prefill_prev, 0, 1, sw)?;
            d.copy_rows(&ms.verify_hyper, 0, &mut ms.prefill_prev, 1, count - 1, sw)?;
        } else {
            d.copy_rows(&ms.verify_hyper, 0, &mut ms.prefill_prev, 0, count, sw)?;
        }
        let batch = Batch {
            start: mtp_pos_start,
            count,
        };
        d.prepare_batch(batch, tokens, &mut work.scratch.ids)?;
        d.embedding(&self.embedding, w, tokens, &work.scratch.ids, &mut ms.e_buf)?;
        d.norm(&ms.e_buf, 0..count, &mtp.enorm, cfg.epsilon, &mut ms.e_norm)?;
        d.grouped_rms_norm(
            &ms.prefill_prev,
            &mtp.hnorm,
            &mut ms.h_norm,
            count,
            cfg.hc_count,
            w,
            cfg.epsilon,
        )?;
        d.pack_eh_streams(
            &ms.e_norm,
            &ms.h_norm,
            &mut ms.eh_in,
            count,
            cfg.hc_count,
            w,
        )?;
        d.project(
            &mtp.eh_proj,
            &ms.eh_in,
            &mut work.scratch.hyper,
            count * cfg.hc_count,
        )?;
        let seq = Sequence {
            batch,
            ids: &work.scratch.ids,
        };
        d.rotations(&self.rotary_freqs, seq, &mut work.scratch.rotations)?;
        self.run_mtp_block(mtp, mtp_pos_start, count, false, work)?;
        let ms = work.mtp.as_mut().expect("mtp workspace");
        d.copy_row(&work.scratch.hyper, count - 1, sw, &mut ms.mtp_hyper)
    }
}
