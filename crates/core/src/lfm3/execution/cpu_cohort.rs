//! Independent CPU decode rows with shared packed projections.

use super::{Network, WorkBuffers, Workspace, mixer};
use crate::{
    Error, Result,
    cpu::{self, Cpu, Prepared},
    lfm3::{config::Config, rows::Rows},
    ops::{Attention, Batch, Ops, Sequence},
    sampling::argmax,
};

struct PairRows<'a> {
    positions: [usize; 2],
    ids: &'a (),
    memories: [&'a mut [mixer::State<Cpu>]; 2],
}

#[cfg(test)]
impl Clone for mixer::State<Cpu> {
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
        config: &Config,
        filter: &Vec<f32>,
        packed: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let width = config.width;
        for (i, state) in self.memories.iter_mut().enumerate() {
            let mixer::State::Conv(history) = &mut state[layer] else {
                unreachable!("LFM3 convolution state matches the loaded layer")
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
            let mixer::State::Attention(cache) = &mut state[layer] else {
                unreachable!("LFM3 attention state matches the loaded layer")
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

impl Network<Cpu> {
    #[cfg(test)]
    pub(crate) fn clone_cpu_state(
        &self,
        source: &Workspace<Cpu>,
        target: &mut Workspace<Cpu>,
    ) -> Result<()> {
        if source.context != target.context
            || source.memories.len() != self.layers.len()
            || target.memories.len() != self.layers.len()
        {
            return Err(Error::invalid("CPU state snapshot shape mismatch"));
        }
        target.memories.clone_from(&source.memories);
        Ok(())
    }

    pub(crate) fn cpu_cohort_supported(&self) -> bool {
        self.device.kernel() == crate::CpuKernel::Avx2Packed
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_cpu_pair(
        &self,
        tokens: [u32; 2],
        positions: [usize; 2],
        a: &mut Workspace<Cpu>,
        b: &mut Workspace<Cpu>,
        outputs: [&mut [f32]; 2],
        greedy: [bool; 2],
    ) -> Result<[Option<u32>; 2]> {
        if !self.cpu_cohort_supported()
            || positions[0] >= a.context
            || positions[1] >= b.context
            || outputs.iter().any(|out| out.len() != self.vocab)
        {
            return Err(Error::invalid("invalid CPU decode pair shape"));
        }
        let d = &self.device;
        let _guard = d.enter()?;
        let context = a.context.max(b.context);
        let use_a = a.context >= b.context;
        let Workspace {
            memories: a_memories,
            decode: a_decode,
            ..
        } = a;
        let Workspace {
            memories: b_memories,
            decode: b_decode,
            ..
        } = b;
        // The larger session already owns enough CPU scratch for both rows.
        // A one-position context is the only shape with a one-row buffer.
        let mut spare = None;
        let work = if context < 2 {
            spare.insert(WorkBuffers::new(d, &self.config, context, 2)?)
        } else if use_a {
            a_decode.as_mut()
        } else {
            b_decode.as_mut()
        };
        let mut rows = PairRows {
            positions,
            ids: &work.ids,
            memories: [a_memories.as_mut_slice(), b_memories.as_mut_slice()],
        };
        self.eval_rows(&tokens, &mut rows, &mut work.activations)?;
        d.norm(
            &work.activations.tokens,
            0..2,
            &self.output_norm,
            self.config.epsilon,
            &mut work.activations.normalized,
        )?;
        let mut joint = vec![0.0; 2 * self.vocab];
        d.project(&self.embedding, &work.activations.normalized, &mut joint, 2)?;
        if joint.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid("model produced non-finite logits"));
        }
        let mut selected = [None; 2];
        for (i, host) in outputs.into_iter().enumerate() {
            host.copy_from_slice(&joint[i * self.vocab..(i + 1) * self.vocab]);
            selected[i] = greedy[i].then(|| argmax(host));
        }
        Ok(selected)
    }
}
