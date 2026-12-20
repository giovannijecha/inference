//! CUDA continuous-batching decode (`C = 2..=16`, CUDA Graph captured) and
//! batched cross-request prefill over shared `PagedKvArena` for `nanbeige`.

use super::{
    weights::Network,
    workspace::{CudaScratch, CudaWorkspace},
};
use crate::cuda::cohort::{DecodeShape, PagedBatch};
use crate::{
    DecodeMode, Error, Result,
    cuda::{
        Cuda,
        attention::paged::{PagedDecodeArgs, PagedGateMode, choose_paged_decode_splits},
    },
    ops::DeviceBackend,
    ops::{Batch, Ops},
};

pub(super) type BatchAux = PagedBatch<()>;

/// Exact tracked device bytes allocated by `BatchAux::acquire(max_batch, max_blocks)`.
pub(super) fn batch_aux_required_bytes(
    max_batch: usize,
    max_blocks: usize,
    heads: crate::ops::Heads,
    vocab: usize,
) -> usize {
    let groups = vocab.div_ceil(512).max(1);
    let words = max_batch.saturating_mul(
        3usize
            .saturating_add(max_blocks)
            .saturating_add(
                heads
                    .query
                    .saturating_mul(crate::cuda::attention::paged::MAX_PAGED_DECODE_SPLITS)
                    .saturating_mul(heads.width + 2),
            )
            .saturating_add(vocab)
            .saturating_add(groups.saturating_mul(2))
            .saturating_add(2),
    );
    words
        .saturating_mul(4)
        .saturating_add(super::workspace::logits_buffer_bytes(vocab))
}

impl Network<Cuda> {
    /// Executes one shared forward pass for `count = 2..=16` independent decode lanes
    /// over the shared `PagedKvArena` pool, captured in a CUDA Graph on `balanced`.
    pub(crate) fn evaluate_cuda_batch(
        &self,
        tokens: &[u32],
        positions: &[usize],
        works: &mut [&mut CudaWorkspace],
        outputs: &mut [&mut [f32]],
        modes: &[DecodeMode],
    ) -> Result<Vec<Option<u32>>> {
        let count = tokens.len();
        if positions.len() != count {
            return Err(Error::invalid("invalid decode positions"));
        }
        let d = &self.device;
        let _guard = d.enter()?;
        let cfg = &self.config;
        let shape = DecodeShape::prepare(tokens, modes, outputs, works, 2, |lane, w| {
            let len = positions[lane] + 1;
            w.ensure_blocks(len)?;
            Ok((len, w.blocks.len()))
        })?;
        let splits = choose_paged_decode_splits(shape.longest, count);
        self.with_scratch(count, |scratch| {
            let mut aux_guard = self
                .batch_aux
                .lock()
                .map_err(|_| Error::invalid("nanbeige batch aux lock"))?;
            if aux_guard
                .as_ref()
                .is_none_or(|a| a.max_batch < count || a.max_blocks < shape.blocks)
            {
                let max_batch = count.max(8);
                let max_blocks = shape.blocks.next_power_of_two().max(64);
                self.ensure_device_budget(
                    batch_aux_required_bytes(max_batch, max_blocks, cfg.heads, cfg.vocab),
                    0,
                    "nanbeige batch decode buffers",
                )?;
            }
            let aux = BatchAux::acquire(
                &mut aux_guard,
                d,
                cfg.heads,
                cfg.vocab,
                &shape,
                (8, 64),
                |_| true,
                |_| Ok(()),
            )?;
            let bt_stride = aux.max_blocks;

            let batch = Batch { start: 0, count };
            d.prepare_batch(batch, tokens, &mut scratch.ids)?;
            aux.stage(
                positions.iter().copied(),
                works.iter().map(|w| w.blocks.as_slice()),
            )?;
            let pool_id = works[0].pool_alloc_id;
            if works.iter().any(|w| w.pool_alloc_id != pool_id) {
                return Err(Error::invalid(
                    "nanbeige batch lanes belong to different KV pools",
                ));
            }
            let pool_arc = works[0].pool.clone();

            let run_body = |aux: &mut BatchAux, scratch: &mut CudaScratch| -> Result<()> {
                d.embedding(
                    &self.embedding,
                    cfg.width,
                    tokens,
                    &scratch.ids,
                    &mut scratch.hidden,
                )?;
                d.run_batch_rotations(
                    &self.rotations,
                    &aux.shared.positions,
                    &mut scratch.rotations,
                    cfg.rotary_dim / 2,
                    count,
                )?;
                let mut pool = pool_arc
                    .lock()
                    .map_err(|_| Error::invalid("nanbeige pool lock"))?;
                let total_steps = cfg.logical_layers();
                d.norm(
                    &scratch.hidden,
                    0..count,
                    &self.layers[0].attn_norm,
                    cfg.epsilon,
                    &mut scratch.normed,
                )?;
                for (step, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers)
                {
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
                        &aux.shared.seq_ids,
                        &aux.shared.positions,
                        &aux.block_tables,
                        bt_stride,
                        count,
                    )?;
                    d.run_paged_decode(
                        arena,
                        PagedDecodeArgs {
                            q: &scratch.q,
                            gate: None,
                            gate_mode: PagedGateMode::None,
                            partials: &mut aux.shared.partials,
                            output: &mut scratch.attended,
                            seq_lens: &aux.shared.seq_lens,
                            block_tables: &aux.block_tables,
                            max_blocks: bt_stride,
                            batch: count,
                            window: None,
                            num_splits: splits,
                        },
                    )?;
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
                        scratch.hidden.copy_range_from(
                            0,
                            &scratch.normed,
                            0,
                            count * cfg.width * 4,
                        )?;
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
                        d.add_residual_norm(
                            &mut scratch.hidden,
                            &scratch.branch,
                            &self.output_norm,
                            cfg.epsilon,
                            (cfg.width, count),
                            &mut scratch.normed,
                        )?;
                    }
                }
                d.project(
                    &self.output,
                    &scratch.normed,
                    &mut aux.shared.output.logits,
                    count,
                )?;
                Ok(())
            };
            let max_cols = cfg.width.max(cfg.hidden).max(cfg.heads.query_width());
            let can_capture = d.is_balanced()
                && d.decode_packing_fits(count.next_multiple_of(8).saturating_mul(max_cols));
            let capture = can_capture.then_some((splits, scratch.alloc_id, pool_id));
            aux.execute(d, modes, outputs, capture, |aux| run_body(aux, scratch))
        })
    }
}
