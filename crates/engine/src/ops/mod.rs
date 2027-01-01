//! Internal device contract for token-major numerical operations and state.

mod backend;
pub(crate) mod rows;
pub(crate) use backend::{DeltaNet, DeviceBackend};
use std::ops::Range;

use crate::Result;

#[cfg(feature = "cuda")]
mod cohort;
#[cfg(feature = "cuda")]
pub(crate) use cohort::{Cohort, CohortOps, LaneOutput, StateRef};

pub(crate) use crate::format::weights::WeightType;

/// Returns the first maximum. Callers provide nonempty, finite scores.
pub(crate) fn argmax(scores: &[f32]) -> u32 {
    let mut winner = 0;
    for index in 1..scores.len() {
        if scores[index] > scores[winner] {
            winner = index;
        }
    }
    winner as u32
}

#[derive(Clone, Copy, Debug)]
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

/// Host-validated span and device-resident sequence control for that span.
pub(crate) struct Sequence<'a, D: Ops> {
    pub(crate) batch: Batch,
    pub(crate) ids: &'a D::Ids,
}

impl<D: Ops> Copy for Sequence<'_, D> {}

impl<D: Ops> Clone for Sequence<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) struct TileSize {
    pub(crate) capacity: usize,
    pub(crate) partial: bool,
}

/// Scratch groups with non-overlapping lifetimes: convolution, attention,
/// and feed-forward. A device may alias storage between groups, but never
/// between buffers in one group or across concurrently live sessions.
pub(crate) struct LayerScratch<D: Ops> {
    pub(crate) conv_in: D::Buffer,
    pub(crate) conv_out: D::Buffer,
    pub(crate) q: D::Buffer,
    pub(crate) k: D::Buffer,
    pub(crate) v: D::Buffer,
    pub(crate) gates: D::Buffer,
    pub(crate) attended: D::Buffer,
    pub(crate) gate: D::Buffer,
    pub(crate) up: D::Buffer,
}

pub(crate) struct Attention<'a, D: Ops, S = Sequence<'a, D>> {
    pub(crate) sequence: S,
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

impl<'a, D: Ops, S> Attention<'a, D, S> {
    pub(crate) fn with_sequence<T>(self, sequence: T) -> Attention<'a, D, T> {
        Attention {
            sequence,
            heads: self.heads,
            window: self.window,
            epsilon: self.epsilon,
            q_norm: self.q_norm,
            k_norm: self.k_norm,
            rotations: self.rotations,
            q: self.q,
            k: self.k,
            v: self.v,
            gates: self.gates,
            output: self.output,
            scores: self.scores,
        }
    }
}

/// Storage and computation for a layer-major causal batch, including count
/// one. All activations, logits and sequence state have F32 semantics.
/// Associated storage keeps placement explicit without dynamic dispatch
/// in the inner CPU path or host access to device-resident activations.
pub(crate) trait Ops: Sized {
    type Matrix;
    #[cfg(feature = "cuda")]
    type ExpertTable: Default;
    type Vector;
    type Buffer;
    type Ids;
    type Rotations;
    type Conv;
    type Kv;
    type Logits;
    type Schedule: Default;
    type Guard<'a>
    where
        Self: 'a;

    fn enter(&self) -> Result<Self::Guard<'_>>;
    fn verified_context_limit(&self) -> usize {
        4096
    }
    fn tile_size(&self, context: usize) -> TileSize;
    fn reuse_workspace(&self) -> bool {
        false
    }
    fn lazy_scratch(&self) -> bool {
        false
    }
    fn reset_conv(&self, history: &mut Self::Conv) -> Result<()>;

    fn begin_weights(&self) -> Result<()> {
        Ok(())
    }
    fn finish_weights(&self) -> Result<()> {
        Ok(())
    }
    fn releases_weight_cache(&self) -> bool {
        false
    }

    fn matrix(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        bytes: Vec<u8>,
    ) -> Result<Self::Matrix>;
    /// Loads a matrix directly from a borrowed byte slice (e.g., an `mmap` view).
    /// Backends that stage directly into device memory override this to avoid an
    /// intermediate heap copy.
    fn matrix_slice(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        bytes: &[u8],
    ) -> Result<Self::Matrix> {
        self.matrix(kind, columns, rows, bytes.to_vec())
    }
    fn vector(&self, values: Vec<f32>) -> Result<Self::Vector>;
    fn rotary_frequencies(&self, values: Vec<f32>) -> Result<Self::Vector> {
        self.vector(values)
    }
    fn scratch(&self, len: usize) -> Result<Self::Buffer>;
    fn projection_input(&self, width: usize, count: usize) -> Result<Self::Buffer> {
        self.scratch(width * count)
    }
    fn normalized_input(&self, width: usize, count: usize) -> Result<Self::Buffer> {
        self.projection_input(width, count)
    }
    fn layer_scratch(
        &self,
        width: usize,
        hidden: usize,
        heads: Heads,
        count: usize,
    ) -> Result<LayerScratch<Self>> {
        let rows = |cols| self.scratch(count * cols);
        Ok(LayerScratch {
            conv_in: rows(3 * width)?,
            conv_out: rows(width)?,
            q: rows(heads.query_width())?,
            k: rows(heads.kv_width())?,
            v: rows(heads.kv_width())?,
            gates: rows(heads.query)?,
            attended: rows(heads.query_width())?,
            gate: rows(hidden)?,
            up: rows(hidden)?,
        })
    }
    fn ids(&self, capacity: usize) -> Result<Self::Ids>;
    fn rotation_buffer(&self, pairs: usize) -> Result<Self::Rotations>;
    fn conv_state(&self, width: usize, taps: usize) -> Result<Self::Conv>;
    fn kv_state(&self, context: usize, heads: Heads) -> Result<Self::Kv>;
    fn kv_state_window(
        &self,
        context: usize,
        heads: Heads,
        _window: Option<usize>,
    ) -> Result<Self::Kv> {
        self.kv_state(context, heads)
    }
    fn attention_scratch(&self, context: usize, _heads: Heads) -> Result<Self::Buffer> {
        self.scratch(context)
    }
    #[cfg_attr(not(all(test, feature = "cuda")), allow(dead_code))]
    fn attention_scratch_batch(
        &self,
        context: usize,
        heads: Heads,
        _batch: usize,
    ) -> Result<Self::Buffer> {
        self.attention_scratch(context, heads)
    }
    fn logits_buffer(&self, vocab: usize) -> Result<Self::Logits>;

    /// Prepare only sequence control, outside any captured compute schedule.
    fn prepare_batch(&self, _batch: Batch, _tokens: &[u32], _ids: &mut Self::Ids) -> Result<()> {
        Ok(())
    }
    /// Whether a repeated multi-token shape can use a captured device recipe.
    fn schedules_prefill(&self) -> bool {
        false
    }
    /// Execute the same recipe, optionally replaying a device schedule
    /// bound to this workspace's stable buffer addresses.
    fn execute_schedule(
        &self,
        _schedule: &mut Self::Schedule,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        operation()
    }

    fn embedding(
        &self,
        matrix: &Self::Matrix,
        width: usize,
        tokens: &[u32],
        ids: &Self::Ids,
        out: &mut Self::Buffer,
    ) -> Result<()>;
    fn rotations(
        &self,
        frequencies: &Self::Vector,
        sequence: Sequence<'_, Self>,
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
        sequence: Sequence<'_, Self>,
        width: usize,
        filter: &Self::Vector,
        packed: &mut Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<()>;
    fn attention(&self, cache: &mut Self::Kv, args: Attention<'_, Self>) -> Result<()>;

    /// Compute full vocabulary-order logits, on-device when supported.
    fn logits(
        &self,
        matrix: &Self::Matrix,
        input: &Self::Buffer,
        scratch: &mut Self::Logits,
        host: &mut [f32],
    ) -> Result<()>;
    /// Complete any pending logit work and expose the full host result.
    fn read_logits(&self, _scratch: &Self::Logits, _host: &mut [f32]) -> Result<()> {
        Ok(())
    }
    fn read_output(
        &self,
        logits: &Self::Logits,
        host: &mut [f32],
        greedy: bool,
        sampled: Option<(crate::SamplingOptions, f64)>,
    ) -> Result<Option<u32>> {
        if greedy {
            self.read_greedy(logits, host)
        } else if let Some((options, draw)) = sampled {
            if let Some(id) = self.read_sampled(logits, options, draw)? {
                Ok(Some(id))
            } else {
                self.read_logits(logits, host)?;
                Ok(None)
            }
        } else {
            self.read_logits(logits, host)?;
            Ok(None)
        }
    }

    /// Return a verified device-side greedy ID when available. The CPU
    /// default exposes the already computed host logits to shared sampling.
    fn read_greedy(&self, scratch: &Self::Logits, host: &mut [f32]) -> Result<Option<u32>> {
        self.read_logits(scratch, host)?;
        Ok(None)
    }
    /// Return a verified device-side sampled ID when available. Returns
    /// `Ok(None)` when the backend has no device sampler or requests host
    /// fallback (in which case the caller reads full host logits).
    fn read_sampled(
        &self,
        _scratch: &Self::Logits,
        _options: crate::SamplingOptions,
        _draw: f64,
    ) -> Result<Option<u32>> {
        Ok(None)
    }
    /// Complete an evaluation even if the caller did not request logits.
    fn synchronize(&self) -> Result<()>;
}

#[cfg_attr(not(all(test, feature = "cuda")), allow(dead_code))]
pub(crate) fn routed_plan_groups(cap: usize, active: usize, experts: usize) -> usize {
    let routes = cap * active;
    routes.min((routes + 3 * experts).div_ceil(4))
}

#[cfg_attr(not(all(test, feature = "cuda")), allow(dead_code))]
pub(crate) fn routed_plan_words(cap: usize, active: usize, experts: usize) -> usize {
    let routes = cap * active;
    routes + 3 * routed_plan_groups(cap, active, experts) + 1
}
