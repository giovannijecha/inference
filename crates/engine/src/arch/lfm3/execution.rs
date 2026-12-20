//! Layer-major causal execution shared by prefill and single-token decode.

use super::{Network, config::Config, mixer};
use crate::ops::rows::{Rows, TileRows};
use crate::{
    Error, Result,
    ops::{Batch, Ops, Sequence, TileSize},
};

#[cfg(feature = "cuda")]
mod cohort;
mod cpu_cohort;

pub(crate) struct Workspace<D: Ops> {
    // Captured schedules must be released before scratch, state, and logits.
    schedule: D::Schedule,
    prefill_schedule: Option<(usize, D::Schedule)>,
    context: usize,
    tile: TileSize,
    memories: Vec<mixer::State<D>>,
    // CUDA binds size-one decode addresses to the graph. CPU keeps its one
    // tile-sized buffer here and never allocates a separate prefill buffer.
    decode: Box<WorkBuffers<D>>,
    // CUDA prefill grows to the largest actually populated tile and may be
    // replaced without invalidating the captured decode schedule.
    prefill: Option<Box<WorkBuffers<D>>>,
    logits: D::Logits,
}

impl<D: Ops> Workspace<D> {
    pub(crate) fn tile_capacity(&self) -> usize {
        self.tile.capacity
    }

    #[cfg(feature = "cuda")]
    pub(super) fn context_len(&self) -> usize {
        self.context
    }

    #[cfg(feature = "cuda")]
    pub(super) fn memories_ref(&self) -> &[mixer::State<D>] {
        &self.memories
    }

    #[cfg(feature = "cuda")]
    pub(super) fn memories_mut(&mut self) -> &mut [mixer::State<D>] {
        &mut self.memories
    }
}

struct WorkBuffers<D: Ops> {
    capacity: usize,
    ids: D::Ids,
    activations: Activations<D>,
}

pub(super) struct Activations<D: Ops> {
    mixer: mixer::Scratch<D>,
    tokens: D::Buffer,
    normalized: D::Buffer,
    branch: D::Buffer,
}

impl<D: Ops> WorkBuffers<D> {
    fn new(device: &D, config: &Config, context: usize, size: usize) -> Result<Self> {
        let mixer = mixer::Scratch::new(device, config, context, size)?;
        Ok(Self {
            capacity: size,
            ids: device.ids(size)?,
            activations: Activations::new(device, config, size, mixer)?,
        })
    }
}

impl<D: Ops> Activations<D> {
    fn new(device: &D, config: &Config, size: usize, mixer: mixer::Scratch<D>) -> Result<Self> {
        let rows = |width| device.scratch(size * width);
        Ok(Self {
            mixer,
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
            let pooled = {
                let mut pool = self
                    .pool
                    .lock()
                    .map_err(|_| Error::invalid("session workspace lock"))?;
                pool.iter()
                    .rposition(|w| w.context == context)
                    .map(|idx| pool.swap_remove(idx))
            };
            if let Some(mut work) = pooled {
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
        let decode_size = if d.lazy_scratch() { 1 } else { tile.capacity };
        let memories = self
            .layers
            .iter()
            .map(|layer| layer.mixer.state(d, config, context))
            .collect::<Result<_>>()?;
        Ok(Box::new(Workspace {
            schedule: Default::default(),
            prefill_schedule: None,
            context,
            tile,
            memories,
            decode: Box::new(WorkBuffers::new(d, config, context, decode_size)?),
            prefill: None,
            logits: d.logits_buffer(self.vocab)?,
        }))
    }

    pub(crate) fn recycle(&self, work: Box<Workspace<D>>) {
        const MAX_POOLED_WORKSPACES: usize = 8;
        if self.device.reuse_workspace()
            && let Ok(mut pool) = self.pool.lock()
            && pool.len() < MAX_POOLED_WORKSPACES
        {
            pool.push(work);
        }
    }

    /// The session has already checked all IDs and the context budget.
    /// Each tile advances persistent state in increasing position order.
    pub(crate) fn execute(
        &self,
        request: crate::runtime::execution::Request<'_>,
        work: &mut Workspace<D>,
    ) -> Result<Option<u32>> {
        use crate::runtime::execution::Output;
        let sampled = request.output.sample();
        let greedy = request.output == Output::Greedy;
        self.evaluate_mode(
            request.tokens,
            request.start,
            work,
            request.host(),
            greedy,
            sampled,
        )
    }

    fn evaluate_mode(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut Workspace<D>,
        logits: Option<&mut [f32]>,
        greedy: bool,
        sampled: Option<(crate::SamplingOptions, f64)>,
    ) -> Result<Option<u32>> {
        let d = &self.device;
        let _guard = d.enter()?;
        let use_prefill = d.lazy_scratch() && tokens.len() > 1;
        if use_prefill {
            let needed = tokens
                .len()
                .next_power_of_two()
                .max(128)
                .min(work.tile.capacity);
            if work
                .prefill
                .as_ref()
                .is_none_or(|buffers| buffers.capacity < needed)
            {
                work.prefill_schedule = None;
                drop(work.prefill.take());
                work.prefill = Some(Box::new(WorkBuffers::new(
                    d,
                    &self.config,
                    work.context,
                    needed,
                )?));
            }
        }
        let Workspace {
            schedule,
            prefill_schedule,
            tile,
            memories,
            decode,
            prefill,
            logits: device_logits,
            ..
        } = work;
        let buffers = if use_prefill {
            prefill.as_deref_mut().expect("allocated prefill scratch")
        } else {
            decode.as_mut()
        };
        if tokens.len() == 1
            && let Some(host) = logits
        {
            let batch = Batch { start, count: 1 };
            d.prepare_batch(batch, tokens, &mut buffers.ids)?;
            d.execute_schedule(schedule, || {
                self.eval_batch(batch, tokens, memories, buffers)?;
                self.finish_logits(buffers, device_logits, 1, host)
            })?;
            return self
                .device
                .read_output(device_logits, host, greedy, sampled);
        }
        if use_prefill
            && tokens.len() >= 32
            && tokens.len() <= tile.capacity
            && d.schedules_prefill()
            && let Some(host) = logits
        {
            let count = tokens.len();
            let batch = Batch { start, count };
            d.prepare_batch(batch, tokens, &mut buffers.ids)?;
            let mut operation = || {
                self.eval_batch(batch, tokens, memories, buffers)?;
                self.finish_logits(buffers, device_logits, count, host)
            };
            // Do not pay capture cost for a new shape used only once.
            // The next evaluation of this shape can retain its schedule.
            if let Some((shape, schedule)) = prefill_schedule
                && *shape == count
            {
                d.execute_schedule(schedule, operation)?;
            } else {
                *prefill_schedule = Some((count, Default::default()));
                operation()?;
            }
            return self
                .device
                .read_output(device_logits, host, greedy, sampled);
        }
        let mut last_count = 0;
        for (batch, input) in
            crate::runtime::execution::tiles(tokens, start, tile.capacity, tile.partial)
        {
            let count = batch.count;
            d.prepare_batch(batch, input, &mut buffers.ids)?;
            self.eval_batch(batch, input, memories, buffers)?;
            last_count = count;
        }
        if let Some(host) = logits {
            self.finish_logits(buffers, device_logits, last_count, host)?;
            self.device
                .read_output(device_logits, host, greedy, sampled)
        } else {
            d.synchronize()?;
            Ok(None)
        }
    }

    fn finish_logits(
        &self,
        buffers: &mut WorkBuffers<D>,
        logits: &mut D::Logits,
        count: usize,
        host: &mut [f32],
    ) -> Result<()> {
        let d = &self.device;
        let buffers = &mut buffers.activations;
        d.norm(
            &buffers.tokens,
            count - 1..count,
            &self.output_norm,
            self.config.epsilon,
            &mut buffers.normalized,
        )?;
        d.logits(&self.embedding, &buffers.normalized, logits, host)
    }

    fn eval_batch(
        &self,
        batch: Batch,
        tokens: &[u32],
        memories: &mut [mixer::State<D>],
        buffers: &mut WorkBuffers<D>,
    ) -> Result<()> {
        let sequence = Sequence {
            batch,
            ids: &buffers.ids,
        };
        self.eval_rows(
            tokens,
            &mut TileRows { sequence, memories },
            &mut buffers.activations,
        )
    }

    fn eval_rows<R: Rows<D>>(
        &self,
        tokens: &[u32],
        rows: &mut R,
        buffers: &mut Activations<D>,
    ) -> Result<()> {
        let d = &self.device;
        let epsilon = self.config.epsilon;
        let count = rows.count();
        d.embedding(
            &self.embedding,
            self.config.width,
            tokens,
            rows.ids(),
            &mut buffers.tokens,
        )?;
        rows.rotations(d, &self.global_freqs, &mut buffers.mixer.global_rotations)?;
        rows.rotations(d, &self.sliding_freqs, &mut buffers.mixer.sliding_rotations)?;
        d.norm(
            &buffers.tokens,
            0..count,
            &self.layers[0].pre_mixer,
            epsilon,
            &mut buffers.normalized,
        )?;
        for (index, layer) in self.layers.iter().enumerate() {
            layer.mixer.forward(
                d,
                rows,
                index,
                &self.config,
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
            rows.gated_projection(
                d,
                [&layer.gate, &layer.up],
                &buffers.normalized,
                &mut buffers.mixer.layers.gate,
                &mut buffers.mixer.layers.up,
                count * self.config.hidden,
            )?;
            rows.project(
                d,
                &layer.down,
                &buffers.mixer.layers.gate,
                &mut buffers.branch,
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
