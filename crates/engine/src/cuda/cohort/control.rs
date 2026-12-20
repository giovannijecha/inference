//! Reusable controls and graph slots for independent sequence state pointers.
use crate::{
    Error, Result,
    ops::{Cohort, CohortOps, LaneOutput, Ops, StateRef},
};
use std::sync::Mutex;

struct Slot<D: Ops, A> {
    // Release captured schedules before the referenced storage.
    schedule: D::Schedule,
    context: usize,
    ids: D::Ids,
    activations: A,
    logits: D::Logits,
}

type Slots<D, A> = [Option<Box<Slot<D, A>>>; super::MAX_LANES - 1];

pub(crate) struct Controls<D: Ops, A> {
    slots: Mutex<Slots<D, A>>,
}

impl<D: Ops, A> Default for Controls<D, A> {
    fn default() -> Self {
        Self {
            slots: Default::default(),
        }
    }
}

impl<D: CohortOps, A> Controls<D, A> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute<W>(
        &self,
        device: &D,
        tokens: &[u32],
        positions: &[usize],
        lanes: &mut [&mut W],
        outputs: &mut [LaneOutput<'_>],
        layers: usize,
        vocab: usize,
        capacity: impl Fn(&W) -> usize,
        state: impl Fn(&W, usize) -> StateRef<'_, D>,
        allocate: impl FnOnce(usize, usize) -> Result<A>,
        forward: impl FnOnce(Cohort<'_, D>, &mut A, &mut D::Logits) -> Result<()>,
    ) -> Result<()> {
        let count = tokens.len();
        if !(2..=super::MAX_LANES).contains(&count)
            || positions.len() != count
            || lanes.len() != count
            || outputs.len() != count
            || positions
                .iter()
                .zip(lanes.iter())
                .any(|(&pos, lane)| pos >= capacity(lane))
        {
            return Err(Error::invalid("invalid decode cohort shape"));
        }
        let context = lanes
            .iter()
            .map(|lane| capacity(lane))
            .max()
            .expect("nonempty cohort");
        let _guard = device.enter()?;
        let mut pool = self
            .slots
            .lock()
            .map_err(|_| Error::invalid("cohort workspace lock"))?;
        let slot = &mut pool[count - 2];
        if slot.as_ref().is_none_or(|work| work.context != context) {
            drop(slot.take());
            *slot = Some(Box::new(Slot {
                schedule: Default::default(),
                context,
                ids: device.cohort_control(count, layers)?,
                activations: allocate(context, count)?,
                logits: device.cohort_logits_buffer(vocab, count)?,
            }));
        }
        let work = slot.as_mut().expect("allocated cohort slot");
        let mut states = Vec::with_capacity(layers * count);
        for layer in 0..layers {
            for lane in &*lanes {
                states.push(state(lane, layer));
            }
        }
        // Graphs refer to stable control addresses. Rebind the live state on every visit.
        device.prepare_cohort(positions, tokens, &states, &mut work.ids)?;
        let control = Cohort {
            count,
            context,
            ids: &work.ids,
            layer: 0,
        };
        device.cohort_schedule(&mut work.schedule, count, || {
            forward(control, &mut work.activations, &mut work.logits)
        })?;
        device.read_cohort_outputs(&work.logits, outputs)
    }
}
