//! The three LFM3 sequence mixers over the shared device operations.

use super::{
    config::{Config, LayerKind},
    matrix, vector,
};
use crate::{
    Result,
    gguf::Gguf,
    ops::{Attention as AttentionBatch, Ops, Sequence},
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

pub(super) enum State<D: Ops> {
    Conv(D::Conv),
    Attention(D::Kv),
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
            Self::Attention(_) => State::Attention(d.kv_state(context, config.heads)?),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        d: &D,
        memory: &mut State<D>,
        config: &Config,
        sequence: Sequence<'_, D>,
        input: &D::Buffer,
        output: &mut D::Buffer,
        work: &mut Scratch<D>,
    ) -> Result<()> {
        let batch = sequence.batch;
        match (self, memory) {
            (Self::Conv(op), State::Conv(history)) => {
                d.project(&op.input, input, &mut work.conv_in, batch.count)?;
                d.short_conv(
                    history,
                    sequence,
                    config.width,
                    &op.filter,
                    &mut work.conv_in,
                    &mut work.conv_out,
                )?;
                d.project(&op.output, &work.conv_out, output, batch.count)
            }
            (Self::Attention(op), State::Attention(cache)) => {
                d.project_group(
                    [&op.q, &op.k, &op.v, &op.gate],
                    input,
                    [&mut work.q, &mut work.k, &mut work.v, &mut work.gates],
                    batch.count,
                )?;
                let rotations = if op.sliding {
                    &work.sliding_rotations
                } else {
                    &work.global_rotations
                };
                d.attention(
                    cache,
                    AttentionBatch {
                        sequence,
                        heads: config.heads,
                        window: op.sliding.then_some(config.window),
                        epsilon: config.epsilon,
                        q_norm: &op.q_norm,
                        k_norm: &op.k_norm,
                        rotations,
                        q: &mut work.q,
                        k: &mut work.k,
                        v: &work.v,
                        gates: &work.gates,
                        output: &mut work.attended,
                        scores: &mut work.scores,
                    },
                )?;
                d.project(&op.output, &work.attended, output, batch.count)
            }
            _ => unreachable!("LFM3 state is constructed for the loaded layer order"),
        }
    }
}

/// Scratch for one causal tile; history is retained separately per layer.
pub(super) struct Scratch<D: Ops> {
    conv_in: D::Buffer,
    conv_out: D::Buffer,
    q: D::Buffer,
    k: D::Buffer,
    v: D::Buffer,
    gates: D::Buffer,
    attended: D::Buffer,
    scores: D::Buffer,
    pub(super) global_rotations: D::Rotations,
    pub(super) sliding_rotations: D::Rotations,
}

impl<D: Ops> Scratch<D> {
    pub(super) fn new(d: &D, config: &Config, context: usize, size: usize) -> Result<Self> {
        let rows = |cols| d.scratch(size * cols);
        let rotary = || d.rotation_buffer(size * (config.heads.width / 2));
        Ok(Self {
            conv_in: rows(3 * config.width)?,
            conv_out: rows(config.width)?,
            q: rows(config.heads.query_width())?,
            k: rows(config.heads.kv_width())?,
            v: rows(config.heads.kv_width())?,
            gates: rows(config.heads.query)?,
            attended: rows(config.heads.query_width())?,
            scores: d.attention_scratch(context, config.heads)?,
            global_rotations: rotary()?,
            sliding_rotations: rotary()?,
        })
    }
}
