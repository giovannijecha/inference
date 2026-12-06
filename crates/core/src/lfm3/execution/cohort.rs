//! Bounded shared scratch for a true independent-sequence decode step.

use super::{Activations, Network, Workspace, mixer};
use crate::{
    Error, Result,
    lfm3::rows::CohortRows,
    ops::{Cohort, CohortOps, LaneOutput, Ops, StateRef},
};

/// One captured shape per supported lane count. A graph only references the
/// stable controls and scratch; session state pointers are uploaded afresh.
pub(crate) struct CohortWorkspace<D: Ops> {
    schedule: D::Schedule,
    context: usize,
    ids: D::Ids,
    activations: Activations<D>,
    logits: D::Logits,
}

impl<D: CohortOps> Network<D> {
    pub(crate) fn evaluate_cohort(
        &self,
        tokens: &[u32],
        positions: &[usize],
        works: &mut [&mut Workspace<D>],
        outputs: &mut [LaneOutput<'_>],
    ) -> Result<()> {
        let count = tokens.len();
        if !(2..=8).contains(&count)
            || positions.len() != count
            || works.len() != count
            || outputs.len() != count
            || positions
                .iter()
                .zip(works.iter())
                .any(|(&pos, work)| pos >= work.context)
        {
            return Err(Error::invalid("invalid decode cohort shape"));
        }
        let context = works
            .iter()
            .map(|work| work.context)
            .max()
            .expect("nonempty cohort");
        let d = &self.device;
        let _guard = d.enter()?;
        let mut pool = self
            .cohorts
            .lock()
            .map_err(|_| Error::invalid("cohort workspace lock"))?;
        let slot = &mut pool[count - 2];
        if slot.as_ref().is_none_or(|work| work.context != context) {
            // Release any graph before the referenced storage is replaced.
            drop(slot.take());
            *slot = Some(Box::new(CohortWorkspace {
                schedule: Default::default(),
                context,
                ids: d.cohort_control(count, self.layers.len())?,
                activations: Activations::new(
                    d,
                    &self.config,
                    count,
                    mixer::Scratch::new_cohort(d, &self.config, context, count)?,
                )?,
                logits: d.cohort_logits_buffer(self.vocab, count)?,
            }));
        }
        let workspace = slot.as_mut().expect("allocated cohort workspace");
        let mut states = Vec::with_capacity(self.layers.len() * count);
        for layer in 0..self.layers.len() {
            for session in &*works {
                states.push(match &session.memories[layer] {
                    mixer::State::Conv(history) => StateRef::Conv(history),
                    mixer::State::Attention(cache) => StateRef::Attention(cache),
                });
            }
        }
        // The mutable session borrows remain live through synchronous output
        // completion. No captured kernel embeds any session pointer directly.
        d.prepare_cohort(positions, tokens, &states, &mut workspace.ids)?;
        let control = Cohort {
            count,
            context,
            ids: &workspace.ids,
            layer: 0,
        };
        d.cohort_schedule(&mut workspace.schedule, count, || {
            let buffers = &mut workspace.activations;
            self.eval_rows(tokens, &mut CohortRows { control }, buffers)?;
            d.norm(
                &buffers.tokens,
                0..count,
                &self.output_norm,
                self.config.epsilon,
                &mut buffers.normalized,
            )?;
            d.cohort_logits(
                &self.embedding,
                &buffers.normalized,
                &mut workspace.logits,
                count,
            )
        })?;
        d.read_cohort_outputs(&workspace.logits, outputs)
    }
}
