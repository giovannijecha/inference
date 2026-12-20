//! Bind the draft head, sparse index snapshots and embedding history to the verifier.

use super::ple::PleTokenHistory;
use super::{mtp::MtpWeights, ops::Qwen4Ops, weights::Network, workspace::Workspace};
use crate::{
    Error, Result,
    ops::Batch,
    runtime::{
        sampling::Sampler,
        speculative::native::{Head, Prediction, StepStats},
    },
};
pub(super) fn report(
    progress: &crate::runtime::speculative::progress::Progress,
    embedding_ns: u64,
) {
    let timings = &progress.total;
    if progress.steps == 0 {
        return;
    }
    let n = progress.steps as f64 * 1e6;
    eprintln!(
        "QWEN4_MTP_PROFILE steps={} draft={:.2}ms ple={:.2}ms trunk={:.2}ms lm={:.2}ms rollback={:.2}ms sync={:.2}ms total={:.2}ms",
        progress.steps,
        timings.draft_ns as f64 / n,
        embedding_ns as f64 / n,
        timings.trunk_ns as f64 / n,
        timings.lm_ns as f64 / n,
        timings.rollback_ns as f64 / n,
        timings.sync_ns as f64 / n,
        (timings.draft_ns
            + timings.trunk_ns
            + timings.lm_ns
            + timings.rollback_ns
            + timings.sync_ns) as f64
            / n,
    );
}
impl<D: Qwen4Ops + 'static> Network<D>
where
    D::Buffer: 'static,
{
    pub(super) fn read_mtp_step(
        &self,
        work: &mut Workspace<D>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        let ms = work.mtp.as_mut().expect("mtp workspace");
        if greedy {
            if let Some(id) = self
                .device
                .read_greedy(&work.logits, &mut ms.draft_logits)?
            {
                return Ok(Some(id));
            }
            if ms.draft_logits.iter().any(|x| !x.is_finite()) {
                return Err(Error::invalid("non-finite Qwen4 MTP draft logits"));
            }
            Ok(Some(crate::runtime::sampling::argmax(&ms.draft_logits)))
        } else {
            self.device
                .read_logits(&work.logits, &mut ms.draft_logits)?;
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_step(
        &self,
        mtp: &MtpWeights<D>,
        token: u32,
        use_last_trunk: bool,
        verify_row: Option<usize>,
        mtp_pos: usize,
        work: &mut Workspace<D>,
        wants_logits: bool,
        greedy: bool,
    ) -> Result<Option<u32>> {
        self.launch_mtp_step(
            mtp,
            token,
            use_last_trunk,
            verify_row,
            mtp_pos,
            work,
            wants_logits,
        )?;
        if !wants_logits {
            return Ok(None);
        }
        self.read_mtp_step(work, greedy)
    }

    pub(super) fn upload_verify_ple(
        &self,
        tokens: &[u32],
        prefetched_ple: &[f32],
        work: &mut Workspace<D>,
    ) -> Result<()> {
        if let (Some(table), Some(hist)) = (&self.ple_table, &mut work.ple_history) {
            let t_ple = std::time::Instant::now();
            let w = self.config.width;
            let count = tokens.len();
            let done = (prefetched_ple.len() / w).min(count);
            let mut host_ple = vec![0.0_f32; count * w];
            if done > 0 {
                host_ple[..done * w].copy_from_slice(&prefetched_ple[..done * w]);
            }
            if done < count {
                table.lookup_batch(hist, &tokens[done..], &mut host_ple[done * w..])?;
            }
            self.device
                .upload_f32(&mut work.scratch.ple_emb, &host_ple)?;
            if let Some(ms) = work.mtp.as_mut() {
                ms.embedding_ns += t_ple.elapsed().as_nanos() as u64;
            }
        }
        Ok(())
    }

    fn prefetch_ple_token(
        &self,
        token: u32,
        work: &mut Workspace<D>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        if let (Some(table), Some(hist)) = (&self.ple_table, &mut work.ple_history) {
            let t_ple = std::time::Instant::now();
            let w = self.config.width;
            let start = out.len();
            out.resize(start + w, 0.0_f32);
            table.lookup_batch(
                hist,
                std::slice::from_ref(&token),
                &mut out[start..start + w],
            )?;
            if let Some(ms) = work.mtp.as_mut() {
                ms.embedding_ns += t_ple.elapsed().as_nanos() as u64;
            }
        }
        Ok(())
    }

    pub(super) fn select_result(
        &self,
        work: &Workspace<D>,
        host: &mut [f32],
        sampler: &mut Sampler,
    ) -> Result<u32> {
        sampler.select_output(&self.device, &work.logits, host)
    }

    pub(super) fn log_moe_stats(&self) {
        #[cfg(feature = "cuda")]
        if std::env::var_os("INFERENCE_MOE_STATS").is_some()
            && let super::weights::ExpertStore::Cuda(inner) = &self.experts
            && let Ok(guard) = inner.lock()
        {
            let s = guard.cache.stats();
            let tot = (s.hits + s.misses).max(1);
            eprintln!(
                "QWEN4_MOE_SNAP hits={} misses={} ({:.1}% hit) ev={} h2d={:.1}MB d2h={:.1}MB wait={:.1}ms gpu_moe={:.1}ms",
                s.hits,
                s.misses,
                100.0 * s.hits as f64 / tot as f64,
                s.evictions,
                s.h2d_bytes as f64 / (1024.0 * 1024.0),
                s.d2h_bytes as f64 / (1024.0 * 1024.0),
                s.transfer_wait_ns as f64 / 1e6,
                s.gpu_moe_ns as f64 / 1e6,
            );
        }
    }

    pub(super) fn select_plain(
        &self,
        tokens: &[u32],
        position: usize,
        work: &mut Workspace<D>,
        host: &mut [f32],
        sampler: &mut Sampler,
    ) -> Result<u32> {
        if sampler.is_greedy() {
            let id = self.evaluate(tokens, position, work, Some(host), true)?;
            Ok(id.unwrap_or_else(|| crate::runtime::sampling::argmax(host)))
        } else {
            let draw = sampler.draw_unit();
            let id =
                self.evaluate_sampled(tokens, position, work, host, sampler.options(), draw)?;
            match id {
                Some(tok) => Ok(tok),
                None => sampler.sample_with_draw(host, draw),
            }
        }
    }
}

pub(super) struct Binding<'a, D: Qwen4Ops> {
    net: &'a Network<D>,
    mtp: &'a MtpWeights<D>,
    position: usize,
    work: &'a mut Workspace<D>,
    staging: Vec<f32>,
    snapshot: Option<([u32; 2], usize)>,
}
impl<'a, D: Qwen4Ops> Binding<'a, D> {
    pub(super) fn new(
        net: &'a Network<D>,
        mtp: &'a MtpWeights<D>,
        position: usize,
        work: &'a mut Workspace<D>,
    ) -> Self {
        let snapshot = work.ple_history.as_ref().map(PleTokenHistory::snapshot);
        Self {
            net,
            mtp,
            position,
            work,
            staging: Vec::new(),
            snapshot,
        }
    }
}
impl<D: Qwen4Ops + 'static> Head for Binding<'_, D>
where
    D::Buffer: 'static,
{
    fn predict(&mut self, input: u32, step: usize, greedy: bool) -> Result<Prediction<'_>> {
        let position = self.position - 1 + step;
        self.net
            .launch_mtp_step(self.mtp, input, step == 0, None, position, self.work, true)?;
        self.net
            .prefetch_ple_token(input, self.work, &mut self.staging)?;
        match self.net.read_mtp_step(self.work, greedy)? {
            Some(id) => Ok(Prediction::Token(id)),
            None if !greedy => Ok(Prediction::Scores(
                &self.work.mtp.as_ref().unwrap().draft_logits,
            )),
            None => Err(Error::invalid("missing greedy draft")),
        }
    }

    fn stage_state(&mut self, step: usize) -> Result<()> {
        let ms = self.work.mtp.as_mut().unwrap();
        if step == 0 {
            self.net
                .device
                .capture_indexer_snap(&ms.attn_state, &mut ms.snap_mtp_indexer)
        } else {
            self.net
                .device
                .restore_indexer(&mut ms.attn_state, &ms.snap_mtp_indexer)
        }
    }

    fn plain(
        &mut self,
        tok: u32,
        host: &mut [f32],
        sampler: &mut Sampler,
        keep_mtp_synced: bool,
    ) -> Result<(u32, f64)> {
        let (position, work, mtp) = (self.position, &mut *self.work, self.mtp);
        let sw = self.net.config.stream_width();
        let t_plain = std::time::Instant::now();
        self.net.run_step(
            crate::ops::Batch {
                start: position,
                count: 1,
            },
            &[tok],
            work,
        )?;
        // Score and save trunk hidden BEFORE optional `run_mtp_step` overwrites `work.scratch.hyper`.
        self.net.finish_logits(work, 1, host)?;

        let out = self.net.select_result(work, host, sampler)?;
        let plain_ms = t_plain.elapsed().as_secs_f64() * 1000.;
        if keep_mtp_synced {
            self.net
                .device
                .copy_row(&work.scratch.hyper, 0, sw, &mut work.scratch.ple_out)?;
            self.net
                .run_mtp_step(mtp, tok, true, None, position - 1, work, false, true)?;
            let ms = work.mtp.as_mut().unwrap();
            self.net
                .device
                .copy_row(&work.scratch.ple_out, 0, sw, &mut ms.last_trunk_hyper)?;
            ms.progress.advance(position);
        }

        Ok((out, plain_ms))
    }
    fn evaluate(&mut self, verify_tokens: &[u32], can_batch: bool) -> Result<()> {
        let (position, work, net) = (self.position, &mut *self.work, self.net);
        let sw = net.config.stream_width();
        let n = verify_tokens.len();
        if can_batch {
            net.run_step_with_snaps(
                Batch {
                    start: position,
                    count: n,
                },
                verify_tokens,
                &self.staging,
                work,
            )?;
            let vh = &mut work.mtp.as_mut().unwrap().verify_hyper;
            net.device.copy_rows(&work.scratch.hyper, 0, vh, 0, n, sw)?;
        } else {
            if let (Some(hist), Some(snap)) = (&mut work.ple_history, self.snapshot) {
                hist.restore(snap);
            }
            for (t, &vtok) in verify_tokens.iter().enumerate() {
                net.run_step(
                    Batch {
                        start: position + t,
                        count: 1,
                    },
                    std::slice::from_ref(&vtok),
                    work,
                )?;
                net.device
                    .copy_row(&work.scratch.hyper, 0, sw, &mut work.scratch.ple_out)?;
                let vh = &mut work.mtp.as_mut().unwrap().verify_hyper;
                net.device.write_row(&work.scratch.ple_out, t, sw, vh)?;
                if t + 1 < n {
                    net.capture_trunk_snap(work, t)?;
                }
            }
        }

        Ok(())
    }
    fn batch_winners(&mut self, rows: usize) -> Result<Option<Vec<u32>>> {
        self.net.score_verify_greedy_batch(self.work, rows)
    }
    fn score(&mut self, row: usize, host: &mut [f32], greedy: bool) -> Result<Option<u32>> {
        self.net.score_verify_row(self.work, row, host, greedy)
    }
    fn rewind(&mut self, committed: &[u32], batched: bool) -> Result<()> {
        self.net
            .rollback_trunk(self.work, committed.len(), batched)?;
        if let (Some(history), Some(snapshot)) = (&mut self.work.ple_history, self.snapshot) {
            history.restore(snapshot);
            let _ = history.advance_ngrams(committed);
        }
        Ok(())
    }
    fn sync(&mut self, committed: &[u32], include_input: bool) -> Result<()> {
        let start = usize::from(!include_input);
        if committed.len() > start {
            self.net.run_mtp_sync_batch(
                self.mtp,
                &committed[start..],
                include_input,
                self.position - 1 + start,
                self.work,
            )?;
        }
        let ms = self.work.mtp.as_mut().unwrap();
        self.net.device.copy_row(
            &ms.verify_hyper,
            committed.len() - 1,
            self.net.config.stream_width(),
            &mut ms.last_trunk_hyper,
        )?;
        ms.progress.advance(self.position + committed.len() - 1);
        Ok(())
    }

    fn record(&mut self, stats: StepStats) {
        let ms = self.work.mtp.as_mut().unwrap();
        ms.progress.record(stats);
        if matches!(ms.progress.steps, 30 | 100) {
            self.net.log_moe_stats();
        }
    }
}
