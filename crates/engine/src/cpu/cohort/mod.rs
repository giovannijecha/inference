//! Independent positions and state for a paired CPU projection.
use crate::{
    Result,
    cpu::{self, Cpu, Prepared},
    ops::{
        Attention, Batch, Ops, Sequence,
        rows::{ConvShape, Rows, State},
    },
    runtime::sampling::argmax,
};
pub(crate) struct PairRows<'a> {
    pub positions: [usize; 2],
    pub ids: &'a (),
    pub memories: [&'a mut [State<Cpu>]; 2],
}

#[cfg(test)]
impl Clone for State<Cpu> {
    fn clone(&self) -> Self {
        match self {
            Self::Conv(history) => Self::Conv(history.clone()),
            Self::Attention(cache) => Self::Attention(cache.clone()),
        }
    }
}

impl Rows<Cpu> for PairRows<'_> {
    fn count(&self) -> usize {
        2
    }

    fn ids(&self) -> &() {
        self.ids
    }

    fn rotations(&self, d: &Cpu, frequencies: &Vec<f32>, out: &mut Vec<(f32, f32)>) -> Result<()> {
        let pairs = frequencies.len();
        let mut lane = vec![(0.0, 0.0); pairs];
        for (i, &position) in self.positions.iter().enumerate() {
            d.rotations(
                frequencies,
                Sequence {
                    batch: Batch {
                        start: position,
                        count: 1,
                    },
                    ids: self.ids,
                },
                &mut lane,
            )?;
            out[i * pairs..(i + 1) * pairs].copy_from_slice(&lane);
        }
        Ok(())
    }

    fn conv(
        &mut self,
        _d: &Cpu,
        layer: usize,
        config: ConvShape,
        filter: &Vec<f32>,
        packed: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let width = config.width;
        if width.checked_mul(config.taps) != Some(filter.len()) {
            return Err(crate::Error::invalid("invalid paired convolution shape"));
        }
        for (i, state) in self.memories.iter_mut().enumerate() {
            let State::Conv(history) = &mut state[layer] else {
                unreachable!("convolution state matches the loaded layer")
            };
            let row = &mut packed[i * 3 * width..(i + 1) * 3 * width];
            let (b, cx) = row.split_at_mut(width);
            let (c, x) = cx.split_at(width);
            b.iter_mut().zip(x).for_each(|(b, x)| *b *= *x);
            let result = &mut output[i * width..(i + 1) * width];
            history.step(self.positions[i], b, filter, result);
            result.iter_mut().zip(c).for_each(|(y, c)| *y *= *c);
        }
        Ok(())
    }

    fn attention(&mut self, d: &Cpu, layer: usize, args: Attention<'_, Cpu, ()>) -> Result<()> {
        let Attention {
            heads,
            window,
            epsilon,
            q_norm,
            k_norm,
            rotations,
            q,
            k,
            v,
            gates,
            output,
            scores,
            ..
        } = args;
        let query_width = heads.query_width();
        let key_width = heads.kv_width();
        let pairs = heads.width / 2;
        for (i, state) in self.memories.iter_mut().enumerate() {
            let State::Attention(cache) = &mut state[layer] else {
                unreachable!("attention state matches the loaded layer")
            };
            let query = &mut q[i * query_width..(i + 1) * query_width];
            let key = &mut k[i * key_width..(i + 1) * key_width];
            let rotation = &rotations[i * pairs..(i + 1) * pairs];
            cpu::rms_norm_heads(query, q_norm, epsilon);
            cpu::rms_norm_heads(key, k_norm, epsilon);
            cpu::rope(query, rotation);
            cpu::rope(key, rotation);
            d.attend_prepared(
                cache,
                Prepared {
                    batch: Batch {
                        start: self.positions[i],
                        count: 1,
                    },
                    heads,
                    window,
                    query,
                    key,
                    value: &v[i * key_width..(i + 1) * key_width],
                    gates: Some(&gates[i * heads.query..(i + 1) * heads.query]),
                    scores,
                    output: &mut output[i * query_width..(i + 1) * query_width],
                },
            )?;
        }
        Ok(())
    }
}

pub(crate) fn finish_pair(
    joint: &[f32],
    outputs: [&mut [f32]; 2],
    greedy: [bool; 2],
) -> Result<[Option<u32>; 2]> {
    if joint.iter().any(|value| !value.is_finite()) {
        return Err(crate::Error::invalid("model produced non-finite logits"));
    }
    let mut selected = [None; 2];
    let vocab = outputs[0].len();
    for (i, host) in outputs.into_iter().enumerate() {
        host.copy_from_slice(&joint[i * vocab..(i + 1) * vocab]);
        selected[i] = greedy[i].then(|| argmax(host));
    }
    Ok(selected)
}
