//! Layer-major causal execution shared by prefill and single-token decode.

use super::{Network, config::Config, mixer};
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
    buffers: Option<Box<WorkBuffers<D>>>,
    logits: D::Logits,
}

struct WorkBuffers<D: Ops> {
    capacity: usize,
    mixer: mixer::Scratch<D>,
    ids: D::Ids,
    tokens: D::Buffer,
    normalized: D::Buffer,
    branch: D::Buffer,
}

impl<D: Ops> WorkBuffers<D> {
    fn new(device: &D, config: &Config, context: usize, size: usize) -> Result<Self> {
        let rows = |width| device.scratch(size * width);
        Ok(Self {
            capacity: size,
            mixer: mixer::Scratch::new(device, config, context, size)?,
            ids: device.ids(size)?,
            tokens: rows(config.width)?,
            normalized: device.normalized_input(config.width, size)?,
            branch: rows(config.width)?,
        })
    }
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
        let size = if d.lazy_scratch() { 1 } else { tile.capacity };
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
            buffers: Some(Box::new(WorkBuffers::new(d, config, context, size)?)),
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
        if d.lazy_scratch() {
            let needed = tokens.len().min(work.tile.capacity);
            if work
                .buffers
                .as_ref()
                .is_none_or(|buffers| buffers.capacity < needed)
            {
                // A captured graph refers to the old addresses. Release it
                // and the old scratch before allocating a larger populated
                // tile; persistent sequence state is not moved.
                work.schedule = Default::default();
                drop(work.buffers.take());
                work.buffers = Some(Box::new(WorkBuffers::new(
                    d,
                    &self.config,
                    work.context,
                    needed,
                )?));
            }
        }
        if tokens.len() == 1
            && let Some(host) = logits
        {
            let batch = Batch { start, count: 1 };
            d.prepare_batch(
                batch,
                tokens,
                &mut work.buffers.as_mut().expect("live scratch").ids,
            )?;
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
            d.prepare_batch(
                batch,
                input,
                &mut work.buffers.as_mut().expect("live scratch").ids,
            )?;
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
        let buffers = work.buffers.as_mut().expect("live scratch");
        d.norm(
            &buffers.tokens,
            count - 1..count,
            &self.output_norm,
            self.config.epsilon,
            &mut buffers.normalized,
        )?;
        d.logits(&self.embedding, &buffers.normalized, &mut work.logits, host)
    }

    fn eval_batch(&self, batch: Batch, tokens: &[u32], work: &mut Workspace<D>) -> Result<()> {
        let d = &self.device;
        let buffers = work.buffers.as_mut().expect("live scratch");
        let epsilon = self.config.epsilon;
        let count = batch.count;
        let sequence = Sequence {
            batch,
            ids: &buffers.ids,
        };
        d.embedding(
            &self.embedding,
            self.config.width,
            tokens,
            &buffers.ids,
            &mut buffers.tokens,
        )?;
        d.rotations(
            &self.global_freqs,
            sequence,
            &mut buffers.mixer.global_rotations,
        )?;
        d.rotations(
            &self.sliding_freqs,
            sequence,
            &mut buffers.mixer.sliding_rotations,
        )?;
        d.norm(
            &buffers.tokens,
            0..count,
            &self.layers[0].pre_mixer,
            epsilon,
            &mut buffers.normalized,
        )?;
        for (index, (layer, memory)) in self.layers.iter().zip(&mut work.memories).enumerate() {
            layer.mixer.forward(
                d,
                memory,
                &self.config,
                sequence,
                &buffers.normalized,
                &mut buffers.branch,
                &mut buffers.mixer,
            )?;
            d.residual_norm(
                &mut buffers.tokens,
                &mut buffers.branch,
                [&layer.post_mixer, &layer.pre_ffn],
                epsilon,
                count,
                &mut buffers.normalized,
            )?;
            d.gated_projection(
                [&layer.gate, &layer.up],
                &buffers.normalized,
                &mut buffers.mixer.layers.gate,
                &mut buffers.mixer.layers.up,
                count,
                count * self.config.hidden,
            )?;
            d.project(
                &layer.down,
                &buffers.mixer.layers.gate,
                &mut buffers.branch,
                count,
            )?;
            if let Some(next) = self.layers.get(index + 1) {
                d.residual_norm(
                    &mut buffers.tokens,
                    &mut buffers.branch,
                    [&layer.post_ffn, &next.pre_mixer],
                    epsilon,
                    count,
                    &mut buffers.normalized,
                )?;
            } else {
                d.residual(
                    &mut buffers.tokens,
                    &mut buffers.branch,
                    &layer.post_ffn,
                    epsilon,
                    count,
                )?;
            }
        }
        Ok(())
    }
}
