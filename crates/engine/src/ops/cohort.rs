//! Device operations for one token from each independent sequence.

use super::{Attention, Heads, Ops};
use crate::Result;

/// A stable device control buffer describes the live lanes. Position and
/// sequence state are per lane; the layer index selects the state table.
pub(crate) struct Cohort<'a, D: Ops> {
    pub(crate) count: usize,
    pub(crate) context: usize,
    pub(crate) ids: &'a D::Ids,
    pub(crate) layer: usize,
}

impl<D: Ops> Copy for Cohort<'_, D> {}

impl<D: Ops> Clone for Cohort<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) enum StateRef<'a, D: Ops> {
    Conv(&'a D::Conv),
    Attention(&'a D::Kv),
}

pub(crate) struct LaneOutput<'a> {
    pub(crate) host: &'a mut [f32],
    pub(crate) greedy: bool,
    pub(crate) selected: Option<u32>,
}

/// The same stateless Ops contract processes all activation rows. Only
/// stateful operations and output selection need per-sequence semantics.
pub(crate) trait CohortOps: Ops {
    /// Independent-row projection dispatch may use a small-batch kernel,
    /// without changing the causal-tile or single-sequence path.
    fn cohort_project(
        &self,
        matrix: &Self::Matrix,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        count: usize,
    ) -> Result<()> {
        self.project(matrix, input, output, count)
    }

    fn cohort_project_group<const N: usize>(
        &self,
        matrices: [&Self::Matrix; N],
        input: &Self::Buffer,
        outputs: [&mut Self::Buffer; N],
        count: usize,
    ) -> Result<()> {
        self.project_group(matrices, input, outputs, count)
    }

    fn cohort_gated_projection(
        &self,
        matrices: [&Self::Matrix; 2],
        input: &Self::Buffer,
        gate: &mut Self::Buffer,
        up: &mut Self::Buffer,
        count: usize,
        len: usize,
    ) -> Result<()> {
        self.gated_projection(matrices, input, gate, up, count, len)
    }

    fn cohort_control(&self, count: usize, layers: usize) -> Result<Self::Ids>;

    /// Upload token/position control and layer-major, lane-minor state
    /// descriptors. The caller retains exclusive access to every state
    /// through completion; captures must reference only stable control and
    /// scratch addresses, never a particular session's state pointer.
    fn prepare_cohort(
        &self,
        positions: &[usize],
        tokens: &[u32],
        states: &[StateRef<'_, Self>],
        ids: &mut Self::Ids,
    ) -> Result<()>;

    fn cohort_attention_scratch(
        &self,
        context: usize,
        heads: Heads,
        count: usize,
    ) -> Result<Self::Buffer>;

    fn cohort_rotations(
        &self,
        frequencies: &Self::Vector,
        rows: Cohort<'_, Self>,
        dst: &mut Self::Rotations,
    ) -> Result<()>;

    fn cohort_short_conv(
        &self,
        rows: Cohort<'_, Self>,
        width: usize,
        taps: usize,
        filter: &Self::Vector,
        packed: &mut Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<()>;

    fn cohort_attention(&self, args: Attention<'_, Self, Cohort<'_, Self>>) -> Result<()>;

    fn cohort_logits_buffer(&self, vocab: usize, count: usize) -> Result<Self::Logits>;

    fn cohort_logits(
        &self,
        matrix: &Self::Matrix,
        input: &Self::Buffer,
        scratch: &mut Self::Logits,
        count: usize,
    ) -> Result<()>;

    fn read_cohort_outputs(
        &self,
        scratch: &Self::Logits,
        outputs: &mut [LaneOutput<'_>],
    ) -> Result<()>;

    fn cohort_schedule(
        &self,
        schedule: &mut Self::Schedule,
        count: usize,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()>;
}
