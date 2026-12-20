//! The three LFM3 sequence mixers over the shared device operations.

use super::{
    config::{Config, LayerKind},
    matrix, vector,
};
pub(super) use crate::ops::rows::State;
use crate::ops::rows::{ConvShape, Rows};
use crate::{
    Result,
    format::gguf::Gguf,
    ops::{Attention as AttentionBatch, LayerScratch, Ops},
};

pub(super) struct Convolution<D: Ops> {
    input: D::Matrix,
    filter: D::Vector,
    output: D::Matrix,
}

pub(super) struct Attention<D: Ops> {
    q: D::Matrix,
    k: D::Matrix,
    v: D::Matrix,
    q_norm: D::Vector,
    k_norm: D::Vector,
    gate: D::Matrix,
    output: D::Matrix,
    sliding: bool,
}

pub(super) enum Mixer<D: Ops> {
    Conv(Convolution<D>),
    Attention(Box<Attention<D>>),
}

impl<D: Ops> Mixer<D> {
    pub(super) fn read(
        d: &D,
        gguf: &mut Gguf,
        config: &Config,
        index: usize,
        kind: LayerKind,
    ) -> Result<Self> {
        let name = |stem: &str| format!("blk.{index}.{stem}.weight");
        let width = config.width;
        let h = config.heads;
        Ok(match kind {
            LayerKind::ShortConv => Self::Conv(Convolution {
                input: matrix(d, gguf, &name("shortconv.in_proj"), width, width * 3)?,
                filter: vector(d, gguf, &name("shortconv.conv"), &[config.taps, width])?,
                output: matrix(d, gguf, &name("shortconv.out_proj"), width, width)?,
            }),
            LayerKind::GlobalAttention | LayerKind::SlidingAttention => {
                Self::Attention(Box::new(Attention {
                    q: matrix(d, gguf, &name("attn_q"), width, h.query_width())?,
                    k: matrix(d, gguf, &name("attn_k"), width, h.kv_width())?,
                    v: matrix(d, gguf, &name("attn_v"), width, h.kv_width())?,
                    q_norm: vector(d, gguf, &name("attn_q_norm"), &[h.width])?,
                    k_norm: vector(d, gguf, &name("attn_k_norm"), &[h.width])?,
                    gate: matrix(d, gguf, &name("attn_gate"), width, h.query)?,
                    output: matrix(d, gguf, &name("attn_output"), h.query_width(), width)?,
                    sliding: matches!(kind, LayerKind::SlidingAttention),
                }))
            }
        })
    }

    pub(super) fn state(&self, d: &D, config: &Config, context: usize) -> Result<State<D>> {
        Ok(match self {
            Self::Conv(_) => State::Conv(d.conv_state(config.width, config.taps)?),
            Self::Attention(op) => State::Attention(d.kv_state_window(
                context,
                config.heads,
                op.sliding.then_some(config.window),
            )?),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward<R: Rows<D>>(
        &self,
        d: &D,
        rows: &mut R,
        layer: usize,
        config: &Config,
        input: &D::Buffer,
        output: &mut D::Buffer,
        work: &mut Scratch<D>,
    ) -> Result<()> {
        match self {
            Self::Conv(op) => {
                rows.project(d, &op.input, input, &mut work.layers.conv_in)?;
                rows.conv(
                    d,
                    layer,
                    ConvShape {
                        width: config.width,
                        taps: config.taps,
                    },
                    &op.filter,
                    &mut work.layers.conv_in,
                    &mut work.layers.conv_out,
                )?;
                rows.project(d, &op.output, &work.layers.conv_out, output)
            }
            Self::Attention(op) => {
                rows.project_group(
                    d,
                    [&op.q, &op.k, &op.v, &op.gate],
                    input,
                    [
                        &mut work.layers.q,
                        &mut work.layers.k,
                        &mut work.layers.v,
                        &mut work.layers.gates,
                    ],
                )?;
                let rotations = if op.sliding {
                    &work.sliding_rotations
                } else {
                    &work.global_rotations
                };
                rows.attention(
                    d,
                    layer,
                    AttentionBatch {
                        sequence: (),
                        heads: config.heads,
                        window: op.sliding.then_some(config.window),
                        epsilon: config.epsilon,
                        q_norm: &op.q_norm,
                        k_norm: &op.k_norm,
                        rotations,
                        q: &mut work.layers.q,
                        k: &mut work.layers.k,
                        v: &work.layers.v,
                        gates: &work.layers.gates,
                        output: &mut work.layers.attended,
                        scores: &mut work.scores,
                    },
                )?;
                rows.project(d, &op.output, &work.layers.attended, output)
            }
        }
    }
}

/// Scratch for one causal tile; history is retained separately per layer.
pub(super) struct Scratch<D: Ops> {
    pub(super) layers: LayerScratch<D>,
    scores: D::Buffer,
    pub(super) global_rotations: D::Rotations,
    pub(super) sliding_rotations: D::Rotations,
}

impl<D: Ops> Scratch<D> {
    pub(super) fn new(d: &D, config: &Config, context: usize, size: usize) -> Result<Self> {
        Self::with_scores(d, config, size, || {
            d.attention_scratch(context, config.heads)
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn new_cohort(d: &D, config: &Config, context: usize, size: usize) -> Result<Self>
    where
        D: crate::ops::CohortOps,
    {
        Self::with_scores(d, config, size, || {
            d.cohort_attention_scratch(context, config.heads, size)
        })
    }

    fn with_scores(
        d: &D,
        config: &Config,
        size: usize,
        scores: impl FnOnce() -> Result<D::Buffer>,
    ) -> Result<Self> {
        let rotary = || d.rotation_buffer(size * (config.heads.width / 2));
        Ok(Self {
            layers: d.layer_scratch(config.width, config.hidden, config.heads, size)?,
            scores: scores()?,
            global_rotations: rotary()?,
            sliding_rotations: rotary()?,
        })
    }
}
