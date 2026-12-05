//! Layer-major causal execution shared by prefill and single-token decode.

use super::{Network, mixer};
use crate::{
    Error, Result,
    ops::{Batch, Ops, Sequence, TileSize},
};

pub(crate) struct Workspace<D: Ops> {
    // A captured schedule must be released before its bound allocations.
    schedule: D::Schedule,
    context: usize,
    tile: TileSize,
    memories: Vec<mixer::State<D>>,
    mixer: mixer::Scratch<D>,
    ids: D::Ids,
    tokens: D::Buffer,
    normalized: D::Buffer,
    branch: D::Buffer,
    gate: D::Buffer,
    up: D::Buffer,
    logits: D::Logits,
}

impl<D: Ops> Network<D> {
    pub(crate) fn workspace(&self, context: usize) -> Result<Box<Workspace<D>>> {
        let limit = self.context_limit();
        if !(1..=limit).contains(&context) {
            return Err(Error::invalid(format!("context must be in 1..={limit}")));
        }
        let d = &self.device;
        let _guard = d.enter()?;
        if d.reuse_workspace() {
            let pooled = self
                .pool
                .lock()
                .map_err(|_| Error::invalid("session workspace lock"))?
                .take();
            if let Some(mut work) = pooled
                && work.context == context
            {
                // KV positions are overwritten before becoming visible to
                // the new sequence. Convolution history must start at zero.
                for state in &mut work.memories {
                    if let mixer::State::Conv(history) = state {
                        d.reset_conv(history)?;
                    }
                }
                return Ok(work);
            }
        }
        let config = &self.config;
        let tile = d.tile_size(context);
        let size = tile.capacity;
        let rows = |width| d.scratch(size * width);
        let memories = self
            .layers
            .iter()
            .map(|layer| layer.mixer.state(d, config, context))
            .collect::<Result<_>>()?;
        Ok(Box::new(Workspace {
            schedule: Default::default(),
            context,
            tile,
            memories,
            mixer: mixer::Scratch::new(d, config, context, size)?,
            ids: d.ids(size)?,
            tokens: rows(config.width)?,
            normalized: rows(config.width)?,
            branch: rows(config.width)?,
            gate: rows(config.hidden)?,
            up: rows(config.hidden)?,
            logits: d.logits_buffer(self.vocab)?,
        }))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn recycle(&self, work: Box<Workspace<D>>) {
        if self.device.reuse_workspace()
            && let Ok(mut pool) = self.pool.lock()
            && pool.is_none()
        {
            *pool = Some(work);
        }
    }

    /// The session has already checked all IDs and the context budget.
    /// Each tile advances persistent state in increasing position order.
    pub(crate) fn evaluate(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut Workspace<D>,
        logits: Option<&mut [f32]>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        let d = &self.device;
        let _guard = d.enter()?;
        if tokens.len() == 1
            && let Some(host) = logits
        {
            let batch = Batch { start, count: 1 };
            d.prepare_batch(batch, tokens, &mut work.ids)?;
            // The schedule is kept separate from the buffers borrowed by
            // the same layer recipe during capture.
            let mut schedule = std::mem::take(&mut work.schedule);
            let result = d.decode(&mut schedule, || {
                self.eval_batch(batch, tokens, work)?;
                self.finish_logits(work, 1, host)
            });
            work.schedule = schedule;
            result?;
            return self.read_output(work, host, greedy);
        }
        let mut offset = 0;
        let mut last_count = 0;
        while offset < tokens.len() {
            let remaining = tokens.len() - offset;
            let capacity = work.tile.capacity;
            let count = if work.tile.partial || remaining >= capacity {
                remaining.min(capacity)
            } else {
                1
            };
            let batch = Batch {
                start: start + offset,
                count,
            };
            let input = &tokens[offset..offset + count];
            d.prepare_batch(batch, input, &mut work.ids)?;
            self.eval_batch(batch, input, work)?;
            last_count = count;
            offset += count;
        }
        if let Some(host) = logits {
            self.finish_logits(work, last_count, host)?;
            self.read_output(work, host, greedy)
        } else {
            d.synchronize()?;
            Ok(None)
        }
    }

    fn read_output(
        &self,
        work: &Workspace<D>,
        host: &mut [f32],
        greedy: bool,
    ) -> Result<Option<u32>> {
        if greedy {
            self.device.read_greedy(&work.logits, host)
        } else {
            self.device.read_logits(&work.logits, host)?;
            Ok(None)
        }
    }

    fn finish_logits(&self, work: &mut Workspace<D>, count: usize, host: &mut [f32]) -> Result<()> {
        let d = &self.device;
        d.norm(
            &work.tokens,
            count - 1..count,
            &self.output_norm,
            self.config.epsilon,
            &mut work.normalized,
        )?;
        d.logits(&self.embedding, &work.normalized, &mut work.logits, host)
    }

    fn eval_batch(&self, batch: Batch, tokens: &[u32], work: &mut Workspace<D>) -> Result<()> {
        let d = &self.device;
        let epsilon = self.config.epsilon;
        let count = batch.count;
        let sequence = Sequence {
            batch,
            ids: &work.ids,
        };
        d.embedding(
            &self.embedding,
            self.config.width,
            tokens,
            &work.ids,
            &mut work.tokens,
        )?;
        d.rotations(
            &self.global_freqs,
            sequence,
            &mut work.mixer.global_rotations,
        )?;
        d.rotations(
            &self.sliding_freqs,
            sequence,
            &mut work.mixer.sliding_rotations,
        )?;
        d.norm(
            &work.tokens,
            0..count,
            &self.layers[0].pre_mixer,
            epsilon,
            &mut work.normalized,
        )?;
        for (index, (layer, memory)) in self.layers.iter().zip(&mut work.memories).enumerate() {
            layer.mixer.forward(
                d,
                memory,
                &self.config,
                sequence,
                &work.normalized,
                &mut work.branch,
                &mut work.mixer,
            )?;
            d.residual_norm(
                &mut work.tokens,
                &mut work.branch,
                [&layer.post_mixer, &layer.pre_ffn],
                epsilon,
                count,
                &mut work.normalized,
            )?;
            d.gated_projection(
                [&layer.gate, &layer.up],
                &work.normalized,
                &mut work.gate,
                &mut work.up,
                count,
                count * self.config.hidden,
            )?;
            d.project(&layer.down, &work.gate, &mut work.branch, count)?;
            if let Some(next) = self.layers.get(index + 1) {
                d.residual_norm(
                    &mut work.tokens,
                    &mut work.branch,
                    [&layer.post_ffn, &next.pre_mixer],
                    epsilon,
                    count,
                    &mut work.normalized,
                )?;
            } else {
                d.residual(
                    &mut work.tokens,
                    &mut work.branch,
                    &layer.post_ffn,
                    epsilon,
                    count,
                )?;
            }
        }
        Ok(())
    }
}
