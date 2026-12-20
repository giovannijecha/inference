//! CUDA single-sequence prefill and CUDA-Graph decode execution for `nanbeige`.

use super::{
    weights::Network,
    workspace::{CudaScratch, CudaWorkspace},
};
use crate::{
    Result,
    cuda::{
        Cuda,
        attention::paged::{
            PagedDecodeArgs, PagedGateMode, PagedPrefillArgs, choose_paged_decode_splits,
        },
    },
    ops::DeviceBackend,
    ops::{Batch, Ops},
};

use crate::runtime::execution::CudaOut;

impl Network<Cuda> {
    pub(crate) fn execute(
        &self,
        request: crate::runtime::execution::Request<'_>,
        work: &mut CudaWorkspace,
    ) -> Result<Option<u32>> {
        self.evaluate_cuda(request.tokens, request.start, work, request.destination())
    }

    pub(crate) fn evaluate_cuda(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut CudaWorkspace,
        out: CudaOut<'_>,
    ) -> Result<Option<u32>> {
        let d = &self.device;
        let _guard = d.enter()?;
        // 1152 = 36 * 32: aligns each KV head's D=128 Q-tiles to exact 36-SM waves
        // and keeps MMQ 64/128-token tiles tail-free.
        let max_tile = if d.is_balanced() { 1152 } else { 256 };
        let want_tile = tokens.len().min(max_tile);
        let tile = self.plan_feasible_tile(want_tile, 0)?.into_result()?;
        work.ensure_blocks(start + tokens.len())?;
        self.with_scratch(tile, |scratch| {
            if tokens.len() == 1 && d.is_balanced() {
                return self.evaluate_decode_one(tokens[0], start, work, scratch, out);
            }
            let mut last_count = 0;
            for (batch, chunk) in crate::runtime::execution::tiles(tokens, start, tile, true) {
                let count = batch.count;
                let pos = batch.start;
                self.run_cuda_chunk(chunk, pos, work, scratch)?;
                last_count = count;
            }
            self.finish_head(last_count, scratch, out)
        })
    }

    fn evaluate_decode_one(
        &self,
        token: u32,
        pos: usize,
        work: &mut CudaWorkspace,
        scratch: &mut CudaScratch,
        out: CudaOut<'_>,
    ) -> Result<Option<u32>> {
        let d = &self.device;
        let batch = Batch {
            start: pos,
            count: 1,
        };
        d.prepare_batch(batch, std::slice::from_ref(&token), &mut scratch.ids)?;
        scratch.positions.upload_ids(&[pos as u32])?;
        scratch.seq_lens.upload_ids(&[(pos + 1) as u32])?;

        let splits = choose_paged_decode_splits(pos + 1, 1);
        let mode_tag: u8 = match out {
            CudaOut::State => 0,
            CudaOut::Logits(_) => 1,
            CudaOut::Greedy(_) => 2,
            CudaOut::Sampled(..) => 3,
        };
        let key = super::workspace::DecodeGraphKey {
            splits,
            mode_tag,
            scratch_alloc_id: scratch.alloc_id,
            pool_alloc_id: work.pool_alloc_id,
        };
        let max_cols = self
            .config
            .width
            .max(self.config.hidden)
            .max(self.config.heads.query_width());
        if mode_tag <= 2 && d.decode_packing_fits(max_cols) {
            let mut graph = work
                .decode_graph
                .take()
                .filter(|(k, _)| *k == key)
                .map(|(_, g)| g);
            let was_ready = graph.is_some();
            let mut out = out;
            let res = d.execute_schedule(&mut graph, || {
                self.run_cuda_decode_body(work, scratch, splits)?;
                match &mut out {
                    CudaOut::Logits(host) | CudaOut::Greedy(host) => {
                        self.run_head_logits(1, scratch, host)?;
                    }
                    CudaOut::State | CudaOut::Sampled(..) => {}
                }
                Ok(())
            });
            if res.is_ok()
                && let Some(g) = graph
            {
                if was_ready {
                    work.decode_graph_stats.replays += 1;
                } else {
                    work.decode_graph_stats.captures += 1;
                }
                work.decode_graph = Some((key, g));
            }
            res?;
            return match out {
                CudaOut::State => Ok(None),
                CudaOut::Logits(host) => {
                    d.read_logits(&scratch.logits, host)?;
                    Ok(None)
                }
                CudaOut::Greedy(host) => d.read_greedy(&scratch.logits, host),
                CudaOut::Sampled(..) => unreachable!(),
            };
        }
        self.run_cuda_decode_body(work, scratch, splits)?;
        self.finish_head(1, scratch, out)
    }

    pub(super) fn run_cuda_chunk(
        &self,
        chunk: &[u32],
        pos: usize,
        work: &mut CudaWorkspace,
        scratch: &mut CudaScratch,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let count = chunk.len();
        let batch = Batch { start: pos, count };
        d.prepare_batch(batch, chunk, &mut scratch.ids)?;
        let pos_ids: Vec<u32> = (pos..pos + count).map(|p| p as u32).collect();
        scratch.positions.upload_ids(&pos_ids)?;
        scratch.seq_lens.upload_ids(&[(pos + count) as u32])?;

        d.embedding(
            &self.embedding,
            cfg.width,
            chunk,
            &scratch.ids,
            &mut scratch.hidden,
        )?;
        d.run_batch_rotations(
            &self.rotations,
            &scratch.positions,
            &mut scratch.rotations,
            cfg.rotary_dim / 2,
            count,
        )?;

        let mut pool = work
            .pool
            .lock()
            .map_err(|_| crate::Error::invalid("nanbeige pool lock"))?;
        let splits = choose_paged_decode_splits(pos + count, 1);
        let total_steps = cfg.logical_layers();
        d.norm(
            &scratch.hidden,
            0..count,
            &self.layers[0].attn_norm,
            cfg.epsilon,
            &mut scratch.normed,
        )?;

        for (step, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers) {
            let arena = &mut pool.arenas[step.logical_layer];
            d.project_group(
                [&layer.q, &layer.k, &layer.v],
                &scratch.normed,
                [&mut scratch.q, &mut scratch.k, &mut scratch.v],
                count,
            )?;
            d.run_rope_qk_inplace(
                &mut scratch.q,
                &mut scratch.k,
                &scratch.rotations,
                cfg.heads,
                cfg.rotary_dim,
                count,
                cfg.rope_interleaved,
            )?;
            d.run_paged_kv_write(
                arena,
                &scratch.k,
                &scratch.v,
                &scratch.seq_ids,
                &scratch.positions,
                &work.block_table_dev,
                work.max_blocks,
                count,
            )?;
            if count == 1 {
                d.run_paged_decode(
                    arena,
                    PagedDecodeArgs {
                        q: &scratch.q,
                        gate: None,
                        gate_mode: PagedGateMode::None,
                        partials: &mut scratch.decode_partials,
                        output: &mut scratch.attended,
                        seq_lens: &scratch.seq_lens,
                        block_tables: &work.block_table_dev,
                        max_blocks: work.max_blocks,
                        batch: 1,
                        window: None,
                        num_splits: splits,
                    },
                )?;
            } else {
                d.run_paged_prefill(
                    arena,
                    PagedPrefillArgs {
                        q: &scratch.q,
                        gate: None,
                        gate_mode: PagedGateMode::None,
                        output: &mut scratch.attended,
                        block_table: &work.block_table_dev,
                        start_pos: pos,
                        count,
                        window: None,
                    },
                )?;
            }
            d.project(&layer.o, &scratch.attended, &mut scratch.branch, count)?;
            d.add_residual_norm(
                &mut scratch.hidden,
                &scratch.branch,
                &layer.ffn_norm,
                cfg.epsilon,
                (cfg.width, count),
                &mut scratch.normed,
            )?;
            d.gated_projection(
                [&layer.gate, &layer.up],
                &scratch.normed,
                &mut scratch.gate,
                &mut scratch.up,
                count,
                count * cfg.hidden,
            )?;
            d.project(&layer.down, &scratch.gate, &mut scratch.branch, count)?;
            if step.is_loop_end && !step.is_final_pass && !cfg.skip_loop_final_norm {
                d.add_residual_norm(
                    &mut scratch.hidden,
                    &scratch.branch,
                    &self.output_norm,
                    cfg.epsilon,
                    (cfg.width, count),
                    &mut scratch.normed,
                )?;
                scratch
                    .hidden
                    .copy_range_from(0, &scratch.normed, 0, count * cfg.width * 4)?;
                d.norm(
                    &scratch.hidden,
                    0..count,
                    &self.layers[0].attn_norm,
                    cfg.epsilon,
                    &mut scratch.normed,
                )?;
            } else if step.logical_layer + 1 < total_steps {
                let next_phys = (step.physical_layer + 1) % cfg.physical_layers();
                d.add_residual_norm(
                    &mut scratch.hidden,
                    &scratch.branch,
                    &self.layers[next_phys].attn_norm,
                    cfg.epsilon,
                    (cfg.width, count),
                    &mut scratch.normed,
                )?;
            } else {
                d.add_residual(&mut scratch.hidden, &scratch.branch, count * cfg.width)?;
            }
        }
        Ok(())
    }

    fn run_cuda_decode_body(
        &self,
        work: &CudaWorkspace,
        scratch: &mut CudaScratch,
        splits: usize,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        d.embedding(
            &self.embedding,
            cfg.width,
            &[0],
            &scratch.ids,
            &mut scratch.hidden,
        )?;
        d.run_batch_rotations(
            &self.rotations,
            &scratch.positions,
            &mut scratch.rotations,
            cfg.rotary_dim / 2,
            1,
        )?;
        let mut pool = work
            .pool
            .lock()
            .map_err(|_| crate::Error::invalid("nanbeige pool lock"))?;
        let total_steps = cfg.logical_layers();
        d.norm(
            &scratch.hidden,
            0..1,
            &self.layers[0].attn_norm,
            cfg.epsilon,
            &mut scratch.normed,
        )?;
        for (step, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers) {
            let arena = &mut pool.arenas[step.logical_layer];
            d.project_group(
                [&layer.q, &layer.k, &layer.v],
                &scratch.normed,
                [&mut scratch.q, &mut scratch.k, &mut scratch.v],
                1,
            )?;
            d.run_rope_qk_inplace(
                &mut scratch.q,
                &mut scratch.k,
                &scratch.rotations,
                cfg.heads,
                cfg.rotary_dim,
                1,
                cfg.rope_interleaved,
            )?;
            d.run_paged_kv_write(
                arena,
                &scratch.k,
                &scratch.v,
                &scratch.seq_ids,
                &scratch.positions,
                &work.block_table_dev,
                work.max_blocks,
                1,
            )?;
            d.run_paged_decode(
                arena,
                PagedDecodeArgs {
                    q: &scratch.q,
                    gate: None,
                    gate_mode: PagedGateMode::None,
                    partials: &mut scratch.decode_partials,
                    output: &mut scratch.attended,
                    seq_lens: &scratch.seq_lens,
                    block_tables: &work.block_table_dev,
                    max_blocks: work.max_blocks,
                    batch: 1,
                    window: None,
                    num_splits: splits,
                },
            )?;
            d.project(&layer.o, &scratch.attended, &mut scratch.branch, 1)?;
            d.add_residual_norm(
                &mut scratch.hidden,
                &scratch.branch,
                &layer.ffn_norm,
                cfg.epsilon,
                (cfg.width, 1),
                &mut scratch.normed,
            )?;
            d.gated_projection(
                [&layer.gate, &layer.up],
                &scratch.normed,
                &mut scratch.gate,
                &mut scratch.up,
                1,
                cfg.hidden,
            )?;
            d.project(&layer.down, &scratch.gate, &mut scratch.branch, 1)?;
            if step.is_loop_end && !step.is_final_pass && !cfg.skip_loop_final_norm {
                d.add_residual_norm(
                    &mut scratch.hidden,
                    &scratch.branch,
                    &self.output_norm,
                    cfg.epsilon,
                    (cfg.width, 1),
                    &mut scratch.normed,
                )?;
                scratch
                    .hidden
                    .copy_range_from(0, &scratch.normed, 0, cfg.width * 4)?;
                d.norm(
                    &scratch.hidden,
                    0..1,
                    &self.layers[0].attn_norm,
                    cfg.epsilon,
                    &mut scratch.normed,
                )?;
            } else if step.logical_layer + 1 < total_steps {
                let next_phys = (step.physical_layer + 1) % cfg.physical_layers();
                d.add_residual_norm(
                    &mut scratch.hidden,
                    &scratch.branch,
                    &self.layers[next_phys].attn_norm,
                    cfg.epsilon,
                    (cfg.width, 1),
                    &mut scratch.normed,
                )?;
            } else {
                d.add_residual(&mut scratch.hidden, &scratch.branch, cfg.width)?;
            }
        }
        Ok(())
    }

    fn run_head_logits(
        &self,
        count: usize,
        scratch: &mut CudaScratch,
        host: &mut [f32],
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        d.norm(
            &scratch.hidden,
            (count - 1)..count,
            &self.output_norm,
            cfg.epsilon,
            &mut scratch.normed,
        )?;
        d.logits(&self.output, &scratch.normed, &mut scratch.logits, host)
    }

    pub(super) fn finish_head(
        &self,
        count: usize,
        scratch: &mut CudaScratch,
        out: CudaOut<'_>,
    ) -> Result<Option<u32>> {
        let d = &self.device;
        let Some((host, output)) = out.target() else {
            return Ok(None);
        };
        self.run_head_logits(count, scratch, host)?;
        d.read_output(
            &scratch.logits,
            host,
            output == crate::runtime::execution::Output::Greedy,
            output.sample(),
        )
    }
}
