//! Bind paired backend rows to the hybrid recipe.
use super::{Network, WorkBuffers, Workspace};
use crate::{
    Error, Result,
    cpu::{
        Cpu,
        cohort::{PairRows, finish_pair},
    },
    ops::Ops,
};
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
        finish_pair(&joint, outputs, greedy)
    }
}
