//! Two independent sequences share matrix and expert launches. Their
//! absolute positions, rotary tables and KV allocations remain independent.

use super::{
    Attention, Batch, HEADS, Head, Network, Ops, RoutedOps, Sequence, Stage, WIDTH, WINDOW,
    Workspace,
};
use crate::{Error, Result, cuda::Cuda};

impl Network<Cuda> {
    pub(crate) fn decode_pair(
        &self,
        tokens: [u32; 2],
        positions: [usize; 2],
        a: &mut Workspace<Cuda>,
        b: &mut Workspace<Cuda>,
        outputs: [&mut [f32]; 2],
        greedy: [bool; 2],
    ) -> Result<[Option<u32>; 2]> {
        let d = &self.device;
        let _guard = d.enter()?;
        d.prepare_batch(Batch { start: 0, count: 2 }, &tokens, &mut a.ids)?;
        d.embedding(&self.embedding, WIDTH, &tokens, &a.ids, &mut a.hidden)?;
        self.stage
            .decode_pair(d, &self.output, tokens, positions, a, b, outputs, greedy)
    }
}

impl Stage<Cuda> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::mellum) fn decode_pair(
        &self,
        d: &Cuda,
        head: &Head<Cuda>,
        tokens: [u32; 2],
        positions: [usize; 2],
        a: &mut Workspace<Cuda>,
        b: &mut Workspace<Cuda>,
        outputs: [&mut [f32]; 2],
        greedy: [bool; 2],
    ) -> Result<[Option<u32>; 2]> {
        if a.capacity < 2 {
            return Err(Error::invalid("Mellum decode lane scratch capacity"));
        }
        for (i, w) in [&mut *a, &mut *b].into_iter().enumerate() {
            let batch = Batch {
                start: positions[i],
                count: 1,
            };
            d.prepare_batch(batch, &tokens[i..i + 1], &mut w.ids)?;
            let sequence = Sequence { batch, ids: &w.ids };
            d.rotations(&self.full_freqs, sequence, &mut w.full)?;
            d.rotations(&self.local_freqs, sequence, &mut w.local)?;
        }
        for (index, (layer, &local)) in self.layers.iter().zip(&self.sliding).enumerate() {
            layer.project_attention(d, a, 2, self.epsilon)?;
            for (i, &position) in positions.iter().enumerate() {
                let q_width = HEADS.query_width();
                let kv_width = HEADS.kv_width();
                let mut query = a.query.view(i * q_width, q_width)?;
                let mut key = a.key.view(i * kv_width, kv_width)?;
                let value = a.value.view(i * kv_width, kv_width)?;
                let mut attended = a.attended.view(i * q_width, q_width)?;
                let w = if i == 0 { &mut *a } else { &mut *b };
                d.attend_row(
                    &mut w.cache[index],
                    Attention {
                        sequence: Sequence {
                            batch: Batch {
                                start: position,
                                count: 1,
                            },
                            ids: &w.ids,
                        },
                        window: local.then_some(WINDOW),
                        epsilon: self.epsilon,
                        amplitude: if local { 1.0 } else { self.amplitude },
                        query_norm: &layer.query_norm,
                        key_norm: &layer.key_norm,
                        rotations: if local { &w.local } else { &w.full },
                        query: &mut query,
                        key: &mut key,
                        value: &value,
                        scores: &mut w.scores,
                        output: &mut attended,
                    },
                )?;
            }
            #[cfg(test)]
            layer.finish_attention(d, a, 2, self.epsilon, index, None)?;
            #[cfg(not(test))]
            layer.finish_attention(d, a, 2, self.epsilon)?;
        }
        let mut selected = [None; 2];
        for (i, host) in outputs.into_iter().enumerate() {
            let hidden = a.hidden.view(i * WIDTH, WIDTH)?;
            let lane = if i == 0 { &mut *a } else { &mut *b };
            d.norm(
                &hidden,
                0..1,
                &head.norm,
                self.epsilon,
                &mut lane.normalized,
            )?;
            d.logits(&head.matrix, &lane.normalized, &mut lane.logits, host)?;
            if greedy[i] {
                selected[i] = d.read_greedy(&lane.logits, host)?;
            } else {
                d.read_logits(&lane.logits, host)?;
            }
            lane.last_count = 1;
        }
        Ok(selected)
    }
}
