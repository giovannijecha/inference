//! Internal device contract for token-major numerical operations and state.

use std::ops::Range;

use crate::Result;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WeightType {
    F32,
    Q8_0,
}

impl WeightType {
    pub(crate) fn row_bytes(self, columns: usize) -> Option<usize> {
        match self {
            Self::F32 => columns.checked_mul(4),
            Self::Q8_0 if columns.is_multiple_of(32) => (columns / 32).checked_mul(34),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Heads {
    pub(crate) query: usize,
    pub(crate) kv: usize,
    pub(crate) width: usize,
}

impl Heads {
    pub(crate) fn query_width(self) -> usize {
        self.query * self.width
    }

    pub(crate) fn kv_width(self) -> usize {
        self.kv * self.width
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Batch {
    pub(crate) start: usize,
    pub(crate) count: usize,
}

pub(crate) struct TileSize {
    pub(crate) capacity: usize,
    pub(crate) partial: bool,
}

pub(crate) struct Attention<'a, D: Ops> {
    pub(crate) batch: Batch,
    pub(crate) heads: Heads,
    pub(crate) window: Option<usize>,
    pub(crate) epsilon: f32,
    pub(crate) q_norm: &'a D::Vector,
    pub(crate) k_norm: &'a D::Vector,
    pub(crate) rotations: &'a D::Rotations,
    pub(crate) q: &'a mut D::Buffer,
    pub(crate) k: &'a mut D::Buffer,
    pub(crate) v: &'a D::Buffer,
    pub(crate) gates: &'a D::Buffer,
    pub(crate) output: &'a mut D::Buffer,
    pub(crate) scores: &'a mut D::Buffer,
}

/// Storage and computation for a layer-major causal batch, including count
/// one. All activations, logits and sequence state have F32 semantics.
/// Associated storage keeps placement explicit without dynamic dispatch
/// in the inner CPU path or host access to device-resident activations.
pub(crate) trait Ops: Sized {
    type Matrix;
    type Vector;
    type Buffer;
    type Ids;
    type Rotations;
    type Conv;
    type Kv;
    type Logits;
    type Guard<'a>
    where
        Self: 'a;

    fn enter(&self) -> Result<Self::Guard<'_>>;
    fn tile_size(&self, context: usize) -> TileSize;

    fn matrix(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        bytes: Vec<u8>,
    ) -> Result<Self::Matrix>;
    fn vector(&self, values: Vec<f32>) -> Result<Self::Vector>;
    fn scratch(&self, len: usize) -> Result<Self::Buffer>;
    fn ids(&self, capacity: usize) -> Result<Self::Ids>;
    fn rotation_buffer(&self, pairs: usize) -> Result<Self::Rotations>;
    fn conv_state(&self, width: usize, taps: usize) -> Result<Self::Conv>;
    fn kv_state(&self, context: usize, heads: Heads) -> Result<Self::Kv>;
    fn logits_buffer(&self, vocab: usize) -> Result<Self::Logits>;

    fn embedding(
        &self,
        matrix: &Self::Matrix,
        width: usize,
        tokens: &[u32],
        ids: &mut Self::Ids,
        out: &mut Self::Buffer,
    ) -> Result<()>;
    fn rotations(
        &self,
        frequencies: &Self::Vector,
        batch: Batch,
        dst: &mut Self::Rotations,
    ) -> Result<()>;
    fn project(
        &self,
        matrix: &Self::Matrix,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        count: usize,
    ) -> Result<()>;
    /// Independent projections sharing one input batch.
    fn project_group<const N: usize>(
        &self,
        matrices: [&Self::Matrix; N],
        input: &Self::Buffer,
        outputs: [&mut Self::Buffer; N],
        count: usize,
    ) -> Result<()> {
        for (matrix, output) in matrices.into_iter().zip(outputs) {
            self.project(matrix, input, output, count)?;
        }
        Ok(())
    }
    fn gated_projection(
        &self,
        matrices: [&Self::Matrix; 2],
        input: &Self::Buffer,
        gate: &mut Self::Buffer,
        up: &mut Self::Buffer,
        count: usize,
        len: usize,
    ) -> Result<()> {
        self.project_group(matrices, input, [&mut *gate, &mut *up], count)?;
        self.swiglu(gate, up, len)
    }
    fn norm(
        &self,
        input: &Self::Buffer,
        rows: Range<usize>,
        weights: &Self::Vector,
        epsilon: f32,
        output: &mut Self::Buffer,
    ) -> Result<()>;
    fn residual(
        &self,
        input: &mut Self::Buffer,
        branch: &mut Self::Buffer,
        weights: &Self::Vector,
        epsilon: f32,
        count: usize,
    ) -> Result<()>;
    /// Post-normalize a residual branch, add it, then normalize the resulting
    /// state for the next operation. Devices may share loads and dispatch.
    fn residual_norm(
        &self,
        input: &mut Self::Buffer,
        branch: &mut Self::Buffer,
        weights: [&Self::Vector; 2],
        epsilon: f32,
        count: usize,
        normalized: &mut Self::Buffer,
    ) -> Result<()> {
        self.residual(input, branch, weights[0], epsilon, count)?;
        self.norm(input, 0..count, weights[1], epsilon, normalized)
    }
    fn swiglu(&self, gate: &mut Self::Buffer, up: &Self::Buffer, len: usize) -> Result<()>;
    fn short_conv(
        &self,
        history: &mut Self::Conv,
        batch: Batch,
        width: usize,
        filter: &Self::Vector,
        packed: &mut Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<()>;
    fn attention(&self, cache: &mut Self::Kv, args: Attention<'_, Self>) -> Result<()>;

    /// Complete the device work and return full vocabulary-order logits.
    fn logits(
        &self,
        matrix: &Self::Matrix,
        input: &Self::Buffer,
        scratch: &mut Self::Logits,
        host: &mut [f32],
    ) -> Result<()>;
    /// Complete an evaluation even if the caller did not request logits.
    fn synchronize(&self) -> Result<()>;
}
