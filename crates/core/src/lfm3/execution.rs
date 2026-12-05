//! Layer-major causal execution shared by prefill and single-token decode.

use super::{Network, mixer};
use crate::{
    Error, Result,
    ops::{Batch, Ops, TileSize},
};

pub(crate) struct Workspace<D: Ops> {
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
    pub(crate) fn workspace(&self, context: usize) -> Result<Workspace<D>> {
        let limit = self.context_limit();
        if !(1..=limit).contains(&context) {
            return Err(Error::invalid(format!("context must be in 1..={limit}")));
        }
        let d = &self.device;
        let _guard = d.enter()?;
        let config = &self.config;
        let tile = d.tile_size(context);
        let size = tile.capacity;
        let rows = |width| d.scratch(size * width);
        let memories = self
            .layers
            .iter()
            .map(|layer| layer.mixer.state(d, config, context))
            .collect::<Result<_>>()?;
        Ok(Workspace {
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
        })
    }

    /// The session has already checked all IDs and the context budget.
    /// Each tile advances persistent state in increasing position order.
    pub(crate) fn evaluate(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut Workspace<D>,
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        let d = &self.device;
        let _guard = d.enter()?;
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
            self.eval_batch(
                Batch {
                    start: start + offset,
                    count,
                },
                &tokens[offset..offset + count],
                work,
            )?;
            last_count = count;
            offset += count;
        }
        if let Some(host) = logits {
            let epsilon = self.config.epsilon;
            d.norm(
                &work.tokens,
                last_count - 1..last_count,
                &self.output_norm,
                epsilon,
                &mut work.normalized,
            )?;
            d.logits(&self.embedding, &work.normalized, &mut work.logits, host)
        } else {
            d.synchronize()
        }
    }

    fn eval_batch(&self, batch: Batch, tokens: &[u32], work: &mut Workspace<D>) -> Result<()> {
        let d = &self.device;
        let epsilon = self.config.epsilon;
        let count = batch.count;
        d.embedding(
            &self.embedding,
            self.config.width,
            tokens,
            &mut work.ids,
            &mut work.tokens,
        )?;
        d.rotations(&self.global_freqs, batch, &mut work.mixer.global_rotations)?;
        d.rotations(
            &self.sliding_freqs,
            batch,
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
                batch,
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
