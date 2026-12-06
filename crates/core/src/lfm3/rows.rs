//! One layer recipe over causal tiles or independent decode rows.

use super::{config::Config, mixer::State};
use crate::{
    Result,
    ops::{Attention, Ops, Sequence},
};

pub(super) trait Rows<D: Ops> {
    fn count(&self) -> usize;
    fn ids(&self) -> &D::Ids;

    fn project(
        &self,
        d: &D,
        matrix: &D::Matrix,
        input: &D::Buffer,
        output: &mut D::Buffer,
    ) -> Result<()> {
        d.project(matrix, input, output, self.count())
    }

    fn project_group<const N: usize>(
        &self,
        d: &D,
        matrices: [&D::Matrix; N],
        input: &D::Buffer,
        outputs: [&mut D::Buffer; N],
    ) -> Result<()> {
        d.project_group(matrices, input, outputs, self.count())
    }

    fn gated_projection(
        &self,
        d: &D,
        matrices: [&D::Matrix; 2],
        input: &D::Buffer,
        gate: &mut D::Buffer,
        up: &mut D::Buffer,
        len: usize,
    ) -> Result<()> {
        d.gated_projection(matrices, input, gate, up, self.count(), len)
    }

    fn rotations(&self, d: &D, frequencies: &D::Vector, out: &mut D::Rotations) -> Result<()>;

    fn conv(
        &mut self,
        d: &D,
        layer: usize,
        config: &Config,
        filter: &D::Vector,
        packed: &mut D::Buffer,
        output: &mut D::Buffer,
    ) -> Result<()>;

    fn attention(&mut self, d: &D, layer: usize, args: Attention<'_, D, ()>) -> Result<()>;
}

pub(super) struct TileRows<'a, D: Ops> {
    pub(super) sequence: Sequence<'a, D>,
    pub(super) memories: &'a mut [State<D>],
}

impl<D: Ops> Rows<D> for TileRows<'_, D> {
    fn count(&self) -> usize {
        self.sequence.batch.count
    }

    fn ids(&self) -> &D::Ids {
        self.sequence.ids
    }

    fn rotations(&self, d: &D, frequencies: &D::Vector, out: &mut D::Rotations) -> Result<()> {
        d.rotations(frequencies, self.sequence, out)
    }

    fn conv(
        &mut self,
        d: &D,
        layer: usize,
        config: &Config,
        filter: &D::Vector,
        packed: &mut D::Buffer,
        output: &mut D::Buffer,
    ) -> Result<()> {
        match &mut self.memories[layer] {
            State::Conv(history) => {
                d.short_conv(history, self.sequence, config.width, filter, packed, output)
            }
            _ => unreachable!("LFM3 convolution state matches the loaded layer"),
        }
    }

    fn attention(&mut self, d: &D, layer: usize, args: Attention<'_, D, ()>) -> Result<()> {
        match &mut self.memories[layer] {
            State::Attention(cache) => d.attention(cache, args.with_sequence(self.sequence)),
            _ => unreachable!("LFM3 attention state matches the loaded layer"),
        }
    }
}

#[cfg(feature = "cuda")]
pub(super) struct CohortRows<'a, D: crate::ops::CohortOps> {
    pub(super) control: crate::ops::Cohort<'a, D>,
}

#[cfg(feature = "cuda")]
impl<D: crate::ops::CohortOps> Rows<D> for CohortRows<'_, D> {
    fn count(&self) -> usize {
        self.control.count
    }

    fn ids(&self) -> &D::Ids {
        self.control.ids
    }

    fn project(
        &self,
        d: &D,
        matrix: &D::Matrix,
        input: &D::Buffer,
        output: &mut D::Buffer,
    ) -> Result<()> {
        d.cohort_project(matrix, input, output, self.count())
    }

    fn project_group<const N: usize>(
        &self,
        d: &D,
        matrices: [&D::Matrix; N],
        input: &D::Buffer,
        outputs: [&mut D::Buffer; N],
    ) -> Result<()> {
        d.cohort_project_group(matrices, input, outputs, self.count())
    }

    fn gated_projection(
        &self,
        d: &D,
        matrices: [&D::Matrix; 2],
        input: &D::Buffer,
        gate: &mut D::Buffer,
        up: &mut D::Buffer,
        len: usize,
    ) -> Result<()> {
        d.cohort_gated_projection(matrices, input, gate, up, self.count(), len)
    }

    fn rotations(&self, d: &D, frequencies: &D::Vector, out: &mut D::Rotations) -> Result<()> {
        d.cohort_rotations(frequencies, self.control, out)
    }

    fn conv(
        &mut self,
        d: &D,
        layer: usize,
        config: &Config,
        filter: &D::Vector,
        packed: &mut D::Buffer,
        output: &mut D::Buffer,
    ) -> Result<()> {
        let rows = crate::ops::Cohort {
            layer,
            ..self.control
        };
        d.cohort_short_conv(rows, config.width, config.taps, filter, packed, output)
    }

    fn attention(&mut self, d: &D, layer: usize, args: Attention<'_, D, ()>) -> Result<()> {
        let rows = crate::ops::Cohort {
            layer,
            ..self.control
        };
        d.cohort_attention(args.with_sequence(rows))
    }
}
