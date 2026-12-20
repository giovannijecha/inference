//! Batched cross-request prefill over shared `PagedKvArena` for `nanbeige`.

use super::{
    prefill_plan::TilePlan,
    weights::Network,
    workspace::{CudaScratch, CudaWorkspace},
};
use crate::{
    DecodeMode, Error, Result,
    cuda::{
        Cuda,
        attention::paged::{PagedGateMode, PagedPrefillArgs},
        device::buffer::Buffer,
    },
    ops::{Batch, DeviceBackend, Ops},
    runtime::{execution::CudaOut, kv::BLOCK_TOKENS},
};

impl Network<Cuda> {
    fn run_packed_layers(
        &self,
        tokens: &[u32],
        spans: &[(usize, usize, usize, usize)],
        works: &[&mut CudaWorkspace],
        scratch: &mut CudaScratch,
        bt_buf: &Buffer,
        max_blocks: usize,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let total = tokens.len();
        d.embedding(
            &self.embedding,
            cfg.width,
            tokens,
            &scratch.ids,
            &mut scratch.hidden,
        )?;
        d.run_batch_rotations(
            &self.rotations,
            &scratch.positions,
            &mut scratch.rotations,
            cfg.rotary_dim / 2,
            total,
        )?;
        let pool_arc = works[0].pool.clone();
        let mut pool = pool_arc
            .lock()
            .map_err(|_| Error::invalid("nanbeige pool lock"))?;
        let qw = cfg.heads.query_width();
        for (step, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers) {
            let arena = &mut pool.arenas[step.logical_layer];
            d.norm(
                &scratch.hidden,
                0..total,
                &layer.attn_norm,
                cfg.epsilon,
                &mut scratch.normed,
            )?;
            d.project_group(
                [&layer.q, &layer.k, &layer.v],
                &scratch.normed,
                [&mut scratch.q, &mut scratch.k, &mut scratch.v],
                total,
            )?;
            d.run_rope_qk_inplace(
                &mut scratch.q,
                &mut scratch.k,
                &scratch.rotations,
                cfg.heads,
                cfg.rotary_dim,
                total,
                cfg.rope_interleaved,
            )?;
            d.run_paged_kv_write(
                arena,
                &scratch.k,
                &scratch.v,
                &scratch.seq_ids,
                &scratch.positions,
                bt_buf,
                max_blocks,
                total,
            )?;
            for &(tok_off, cnt, st, lane) in spans {
                let q_view = scratch.q.slice_words(tok_off * qw, cnt * qw)?;
                let mut out_view = scratch.attended.slice_words(tok_off * qw, cnt * qw)?;
                d.run_paged_prefill(
                    arena,
                    PagedPrefillArgs {
                        q: &q_view,
                        gate: None,
                        gate_mode: PagedGateMode::None,
                        output: &mut out_view,
                        block_table: &works[lane].block_table_dev,
                        start_pos: st,
                        count: cnt,
                        window: None,
                    },
                )?;
            }
            d.project(&layer.o, &scratch.attended, &mut scratch.branch, total)?;
            d.add_residual_norm(
                &mut scratch.hidden,
                &scratch.branch,
                &layer.ffn_norm,
                cfg.epsilon,
                (cfg.width, total),
                &mut scratch.normed,
            )?;
            d.gated_projection(
                [&layer.gate, &layer.up],
                &scratch.normed,
                &mut scratch.gate,
                &mut scratch.up,
                total,
                total * cfg.hidden,
            )?;
            d.project(&layer.down, &scratch.gate, &mut scratch.branch, total)?;
            d.add_residual(&mut scratch.hidden, &scratch.branch, total * cfg.width)?;
            if step.is_loop_end && !step.is_final_pass && !cfg.skip_loop_final_norm {
                d.norm(
                    &scratch.hidden,
                    0..total,
                    &self.output_norm,
                    cfg.epsilon,
                    &mut scratch.normed,
                )?;
                scratch
                    .hidden
                    .copy_range_from(0, &scratch.normed, 0, total * cfg.width * 4)?;
            }
        }
        Ok(())
    }

    fn finish_packed_row(
        &self,
        last: usize,
        scratch: &mut CudaScratch,
        mode: DecodeMode,
        out: &mut [f32],
    ) -> Result<Option<u32>> {
        let d = &self.device;
        let cfg = &self.config;
        d.norm(
            &scratch.hidden,
            last..last + 1,
            &self.output_norm,
            cfg.epsilon,
            &mut scratch.normed,
        )?;
        d.logits(&self.output, &scratch.normed, &mut scratch.logits, out)?;
        let sample = match mode {
            DecodeMode::Sampled(opts, draw) => Some((opts, draw)),
            _ => None,
        };
        d.read_output(&scratch.logits, out, mode == DecodeMode::Greedy, sample)
    }

    /// Batched cross-request prefill: packs ragged prompts into ONE shared
    /// dense-projection pass when budget permits, or executes a pre-planned
    /// chunked schedule preserving lane ownership, positions, causality, and
    /// finish flags without mutating state before admission.
    pub(crate) fn prefill_cuda_batch(
        &self,
        mut batch: crate::cuda::cohort::Packed<'_, CudaWorkspace>,
    ) -> Result<Vec<Option<u32>>> {
        let d = &self.device;
        let _guard = d.enter()?;
        if batch.works.len() < 2 || batch.tokens.is_empty() || batch.lengths.contains(&0) {
            return Err(Error::invalid("invalid packed prefill"));
        }
        let pool_id = batch.works[0].pool_alloc_id;
        if batch.works.iter().any(|w| w.pool_alloc_id != pool_id) {
            return Err(Error::invalid(
                "nanbeige packed prefill lanes belong to different KV pools",
            ));
        }
        let lanes = batch.works.len();
        let total = batch.tokens.len();
        let mut planned_blocks = 1usize;
        for (i, work) in batch.works.iter().enumerate() {
            let need = (batch.starts[i] + batch.lengths[i]).div_ceil(BLOCK_TOKENS);
            planned_blocks = planned_blocks.max(need).max(work.blocks.len());
        }
        let packed_table_bytes = lanes.saturating_mul(planned_blocks).saturating_mul(4);
        let (tile, use_packed_table) = match self.plan_feasible_tile(total, packed_table_bytes)? {
            TilePlan::Fit(t) if t >= 2 || total == 1 => (t, true),
            TilePlan::Fit(_) | TilePlan::NoFit { .. } => {
                let max_lane = batch.lengths.iter().copied().max().unwrap_or(1);
                let t = self.plan_feasible_tile(max_lane, 0)?.into_result()?;
                (t, false)
            }
        };

        let max_blocks = batch.prepare(|work, end| {
            work.ensure_blocks(end)?;
            Ok(work.blocks.len())
        })?;

        // Fast path: full single-pass packed prefill (identical schedule to unconstrained).
        if use_packed_table && tile >= total {
            return self.with_scratch(total, |scratch| {
                self.ensure_device_budget(
                    lanes.saturating_mul(max_blocks).saturating_mul(4),
                    0,
                    "nanbeige packed prefill block table",
                )?;
                batch.execute(
                    d,
                    scratch,
                    max_blocks,
                    |s| (&mut s.ids, &s.seq_ids, &s.positions),
                    |w| w.blocks.as_slice(),
                    |batch, scratch, bt_buf| {
                        let spans: Vec<_> = batch
                            .spans()
                            .enumerate()
                            .map(|(lane, (off, cnt, st, _))| (off, cnt, st, lane))
                            .collect();
                        self.run_packed_layers(
                            &batch.tokens,
                            &spans,
                            &batch.works,
                            scratch,
                            bt_buf,
                            max_blocks,
                        )?;
                        batch.finish_rows(d, &mut scratch.logits, |last, logits, out| {
                            d.norm(
                                &scratch.hidden,
                                last..last + 1,
                                &self.output_norm,
                                self.config.epsilon,
                                &mut scratch.normed,
                            )?;
                            d.logits(&self.output, &scratch.normed, logits, out)
                        })
                    },
                )
            });
        }

        // Pre-planned chunked schedule under tight VRAM budget.
        let mut lane_offsets = Vec::with_capacity(lanes);
        let mut off = 0usize;
        for &len in &batch.lengths {
            lane_offsets.push(off);
            off += len;
        }
        self.with_scratch(tile, |scratch| {
            let mut selected = vec![None; lanes];
            if !use_packed_table {
                for lane in 0..lanes {
                    let lane_toks =
                        &batch.tokens[lane_offsets[lane]..lane_offsets[lane] + batch.lengths[lane]];
                    let mut last_count = 0usize;
                    for (b, chunk) in
                        crate::runtime::execution::tiles(lane_toks, batch.starts[lane], tile, true)
                    {
                        self.run_cuda_chunk(chunk, b.start, batch.works[lane], scratch)?;
                        last_count = b.count;
                    }
                    if batch.finish[lane] {
                        let out = match batch.modes[lane] {
                            DecodeMode::Greedy => CudaOut::Greedy(&mut *batch.outputs[lane]),
                            DecodeMode::Logits => CudaOut::Logits(&mut *batch.outputs[lane]),
                            DecodeMode::Sampled(opts, draw) => {
                                CudaOut::Sampled(&mut *batch.outputs[lane], opts, draw)
                            }
                        };
                        selected[lane] = self.finish_head(last_count, scratch, out)?;
                    }
                }
                return Ok(selected);
            }

            // Allocate and upload the combined block table once before any chunk mutates KV.
            self.ensure_device_budget(
                lanes.saturating_mul(max_blocks).saturating_mul(4),
                0,
                "nanbeige packed prefill block table",
            )?;
            let bt_buf = d.allocate(lanes * max_blocks, true)?;
            crate::cuda::cohort::upload_block_table(
                batch.works.iter().map(|w| w.blocks.as_slice()),
                max_blocks,
                &bt_buf,
            )?;

            let mut cursors = vec![0usize; lanes];
            let mut chunk_tokens = Vec::with_capacity(tile);
            let mut chunk_lanes = Vec::with_capacity(tile);
            let mut chunk_positions = Vec::with_capacity(tile);
            let mut spans = Vec::with_capacity(lanes);

            loop {
                let active: Vec<usize> = (0..lanes)
                    .filter(|&i| cursors[i] < batch.lengths[i])
                    .take(tile)
                    .collect();
                if active.is_empty() {
                    break;
                }
                if active.len() == 1 {
                    let lane = active[0];
                    let rem = batch.lengths[lane] - cursors[lane];
                    let cnt = rem.min(tile);
                    let start_idx = lane_offsets[lane] + cursors[lane];
                    let pos = batch.starts[lane] + cursors[lane];
                    self.run_cuda_chunk(
                        &batch.tokens[start_idx..start_idx + cnt],
                        pos,
                        batch.works[lane],
                        scratch,
                    )?;
                    cursors[lane] += cnt;
                    if cursors[lane] == batch.lengths[lane] && batch.finish[lane] {
                        let out = match batch.modes[lane] {
                            DecodeMode::Greedy => CudaOut::Greedy(&mut *batch.outputs[lane]),
                            DecodeMode::Logits => CudaOut::Logits(&mut *batch.outputs[lane]),
                            DecodeMode::Sampled(opts, draw) => {
                                CudaOut::Sampled(&mut *batch.outputs[lane], opts, draw)
                            }
                        };
                        selected[lane] = self.finish_head(cnt, scratch, out)?;
                    }
                    continue;
                }

                // Water-fill active lanes up to `tile` so lanes remain packed together.
                let mut takes = vec![0usize; active.len()];
                let mut left = tile;
                while left > 0 {
                    let mut progressed = false;
                    for (slot, &lane) in active.iter().enumerate() {
                        let rem = batch.lengths[lane] - cursors[lane] - takes[slot];
                        if rem == 0 {
                            continue;
                        }
                        let share = (left / (active.len() - slot)).max(1).min(rem);
                        takes[slot] += share;
                        left -= share;
                        progressed = true;
                        if left == 0 {
                            break;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }

                chunk_tokens.clear();
                chunk_lanes.clear();
                chunk_positions.clear();
                spans.clear();
                for (&lane, &cnt) in active.iter().zip(&takes) {
                    if cnt == 0 {
                        continue;
                    }
                    let tok_off = chunk_tokens.len();
                    let src = lane_offsets[lane] + cursors[lane];
                    let pos = batch.starts[lane] + cursors[lane];
                    chunk_tokens.extend_from_slice(&batch.tokens[src..src + cnt]);
                    chunk_lanes.extend(std::iter::repeat_n(lane as u32, cnt));
                    chunk_positions.extend((pos..pos + cnt).map(|p| p as u32));
                    spans.push((tok_off, cnt, pos, lane));
                }

                let chunk_total = chunk_tokens.len();
                d.prepare_batch(
                    Batch {
                        start: 0,
                        count: chunk_total,
                    },
                    &chunk_tokens,
                    &mut scratch.ids,
                )?;
                scratch.seq_ids.upload_ids(&chunk_lanes)?;
                scratch.positions.upload_ids(&chunk_positions)?;
                let layer_res = self.run_packed_layers(
                    &chunk_tokens,
                    &spans,
                    &batch.works,
                    scratch,
                    &bt_buf,
                    max_blocks,
                );
                // Always clear `seq_ids` back to single-sequence layout on success;
                // on error `with_scratch` discards `scratch`.
                layer_res?;
                scratch.seq_ids.clear()?;

                for &(tok_off, cnt, _pos, lane) in &spans {
                    cursors[lane] += cnt;
                    if cursors[lane] == batch.lengths[lane] && batch.finish[lane] {
                        selected[lane] = self.finish_packed_row(
                            tok_off + cnt - 1,
                            scratch,
                            batch.modes[lane],
                            &mut *batch.outputs[lane],
                        )?;
                    }
                }
            }
            Ok(selected)
        })
    }
}
