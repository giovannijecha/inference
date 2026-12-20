//! Bind hybrid layer state and the tied output head to shared CUDA operations.
use super::{Activations, Network, Workspace, mixer};
use crate::{
    PrefixCacheStats, Result,
    cuda::{
        Cuda,
        kv_cache::{CudaPrefixCache, Layout},
    },
    ops::rows::CohortRows,
    ops::{CohortOps, LaneOutput, StateRef},
};
impl Workspace<Cuda> {
    fn prefix_layout(&self) -> Layout<'_> {
        let mut layout = Layout::default();
        for state in &self.memories {
            match state {
                mixer::State::Conv(c) => layout.tail(c.history_buf()),
                mixer::State::Attention(kv) if kv.is_full() => {
                    layout.full(kv.keys_buf(), kv.values_buf(), kv.row_bytes())
                }
                mixer::State::Attention(kv) => {
                    layout.tail(kv.keys_buf());
                    layout.tail(kv.values_buf());
                }
            }
        }
        layout
    }
}
impl Network<Cuda> {
    pub(crate) fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(CudaPrefixCache::stats))
            .unwrap_or_default()
    }

    pub(crate) fn restore_prefix(
        &self,
        tokens: &[u32],
        work: &mut Workspace<Cuda>,
    ) -> Result<usize> {
        work.prefix_layout()
            .restore(&self.device, &self.prefix_cache, tokens)
    }
    pub(crate) fn save_prefix(&self, tokens: &[u32], work: &Workspace<Cuda>) -> Result<()> {
        work.prefix_layout()
            .save(&self.device, &self.prefix_cache, tokens)
    }
}
impl<D: CohortOps> Network<D> {
    pub(crate) fn evaluate_cohort(
        &self,
        tokens: &[u32],
        positions: &[usize],
        works: &mut [&mut Workspace<D>],
        outputs: &mut [LaneOutput<'_>],
    ) -> Result<()> {
        let d = &self.device;
        self.cohorts.execute(
            d,
            tokens,
            positions,
            works,
            outputs,
            self.layers.len(),
            self.vocab,
            |w| w.context,
            |w, layer| match &w.memories[layer] {
                mixer::State::Conv(history) => StateRef::Conv(history),
                mixer::State::Attention(cache) => StateRef::Attention(cache),
            },
            |context, count| {
                Activations::new(
                    d,
                    &self.config,
                    count,
                    mixer::Scratch::new_cohort(d, &self.config, context, count)?,
                )
            },
            |control, buffers, logits| {
                let count = control.count;
                self.eval_rows(tokens, &mut CohortRows { control }, buffers)?;
                d.norm(
                    &buffers.tokens,
                    0..count,
                    &self.output_norm,
                    self.config.epsilon,
                    &mut buffers.normalized,
                )?;
                d.cohort_logits(&self.embedding, &buffers.normalized, logits, count)
            },
        )
    }
}
