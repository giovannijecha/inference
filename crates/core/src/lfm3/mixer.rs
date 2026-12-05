//! The three LFM3 sequence mixers over shared scalar CPU primitives.

use super::{
    config::{Config, LayerKind},
    row, row_mut,
};
use crate::{
    Result,
    cpu::{self, KvCache, Matrix, ShortConv},
    gguf::Gguf,
};

pub(super) struct Convolution {
    input: Matrix,
    filter: Vec<f32>,
    output: Matrix,
}

pub(super) struct Attention {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: Matrix,
    output: Matrix,
    sliding: bool,
}

pub(super) enum Mixer {
    Conv(Convolution),
    Attention(Box<Attention>),
}

pub(super) enum State {
    Conv(ShortConv),
    Attention(KvCache),
}

pub(super) struct Scratch {
    conv_in: Vec<f32>,
    conv_out: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gates: Vec<f32>,
    attended: Vec<f32>,
    scores: Vec<f32>,
    pub(super) global_rotations: Vec<(f32, f32)>,
    pub(super) sliding_rotations: Vec<(f32, f32)>,
}

impl Scratch {
    pub(super) fn new(config: &Config, context: usize) -> Self {
        Self {
            conv_in: vec![0.0; 3 * config.width],
            conv_out: vec![0.0; config.width],
            q: vec![0.0; config.heads.query_width()],
            k: vec![0.0; config.heads.kv_width()],
            v: vec![0.0; config.heads.kv_width()],
            gates: vec![0.0; config.heads.query],
            attended: vec![0.0; config.heads.query_width()],
            scores: vec![0.0; context],
            global_rotations: vec![(0.0, 0.0); config.heads.width / 2],
            sliding_rotations: vec![(0.0, 0.0); config.heads.width / 2],
        }
    }
}

impl Mixer {
    pub(super) fn read(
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
                input: gguf.matrix(&name("shortconv.in_proj"), width, width * 3)?,
                filter: gguf.floats(&name("shortconv.conv"), &[config.taps, width])?,
                output: gguf.matrix(&name("shortconv.out_proj"), width, width)?,
            }),
            LayerKind::GlobalAttention | LayerKind::SlidingAttention => {
                Self::Attention(Box::new(Attention {
                    q: gguf.matrix(&name("attn_q"), width, h.query_width())?,
                    k: gguf.matrix(&name("attn_k"), width, h.kv_width())?,
                    v: gguf.matrix(&name("attn_v"), width, h.kv_width())?,
                    q_norm: gguf.floats(&name("attn_q_norm"), &[h.width])?,
                    k_norm: gguf.floats(&name("attn_k_norm"), &[h.width])?,
                    gate: gguf.matrix(&name("attn_gate"), width, h.query)?,
                    output: gguf.matrix(&name("attn_output"), h.query_width(), width)?,
                    sliding: matches!(kind, LayerKind::SlidingAttention),
                }))
            }
        })
    }

    pub(super) fn state(&self, config: &Config, context: usize) -> Result<State> {
        Ok(match self {
            Self::Conv(_) => State::Conv(ShortConv::new(config.width, config.taps)),
            Self::Attention(_) => State::Attention(KvCache::new(context, config.heads)?),
        })
    }

    pub(super) fn forward(
        &self,
        memory: &mut State,
        config: &Config,
        position: usize,
        input: &[f32],
        output: &mut [f32],
        work: &mut Scratch,
    ) {
        match (self, memory) {
            (Self::Conv(op), State::Conv(history)) => {
                op.input.project(input, &mut work.conv_in);
                op.mix(
                    history,
                    config.width,
                    position,
                    &mut work.conv_in,
                    &mut work.conv_out,
                );
                op.output.project(&work.conv_out, output);
            }
            (Self::Attention(op), State::Attention(cache)) => {
                op.q.project(input, &mut work.q);
                op.k.project(input, &mut work.k);
                op.v.project(input, &mut work.v);
                op.gate.project(input, &mut work.gates);
                let rotations = if op.sliding {
                    &work.sliding_rotations
                } else {
                    &work.global_rotations
                };
                op.mix(
                    cache,
                    config,
                    position,
                    AttentionRow {
                        q: &mut work.q,
                        k: &mut work.k,
                        v: &work.v,
                        gates: &work.gates,
                        attended: &mut work.attended,
                    },
                    rotations,
                    &mut work.scores,
                );
                op.output.project(&work.attended, output);
            }
            _ => unreachable!("LFM3 state is constructed for the loaded layer order"),
        }
    }

    pub(super) fn forward_tile(
        &self,
        memory: &mut State,
        config: &Config,
        start: usize,
        input: &[f32],
        output: &mut [f32],
        work: &mut TileScratch,
    ) {
        let size = input.len() / config.width;
        match (self, memory) {
            (Self::Conv(op), State::Conv(history)) => {
                let conv_in = &mut work.conv_in[..size * 3 * config.width];
                let conv_out = &mut work.conv_out[..size * config.width];
                op.input.project_tile(input, conv_in);
                for i in 0..size {
                    op.mix(
                        history,
                        config.width,
                        start + i,
                        row_mut(conv_in, 3 * config.width, i),
                        row_mut(conv_out, config.width, i),
                    );
                }
                op.output.project_tile(conv_out, output);
            }
            (Self::Attention(op), State::Attention(cache)) => {
                let heads = config.heads;
                let q = &mut work.q[..size * heads.query_width()];
                let k = &mut work.k[..size * heads.kv_width()];
                let v = &mut work.v[..size * heads.kv_width()];
                let gates = &mut work.gates[..size * heads.query];
                let attended = &mut work.attended[..size * heads.query_width()];
                op.q.project_tile(input, q);
                op.k.project_tile(input, k);
                op.v.project_tile(input, v);
                op.gate.project_tile(input, gates);
                let angles = if op.sliding {
                    &work.sliding_rotations
                } else {
                    &work.global_rotations
                };
                for i in 0..size {
                    op.mix(
                        cache,
                        config,
                        start + i,
                        AttentionRow {
                            q: row_mut(q, heads.query_width(), i),
                            k: row_mut(k, heads.kv_width(), i),
                            v: row(v, heads.kv_width(), i),
                            gates: row(gates, heads.query, i),
                            attended: row_mut(attended, heads.query_width(), i),
                        },
                        row(angles, heads.width / 2, i),
                        &mut work.scores,
                    );
                }
                op.output.project_tile(attended, output);
            }
            _ => unreachable!("LFM3 state is constructed for the loaded layer order"),
        }
    }
}

impl Convolution {
    fn mix(
        &self,
        history: &mut ShortConv,
        width: usize,
        position: usize,
        packed: &mut [f32],
        output: &mut [f32],
    ) {
        let (b, cx) = packed.split_at_mut(width);
        let (c, x) = cx.split_at(width);
        b.iter_mut().zip(x).for_each(|(b, x)| *b *= *x);
        history.step(position, b, &self.filter, output);
        output.iter_mut().zip(c).for_each(|(y, c)| *y *= *c);
    }
}

struct AttentionRow<'a> {
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a [f32],
    gates: &'a [f32],
    attended: &'a mut [f32],
}

impl Attention {
    fn mix(
        &self,
        cache: &mut KvCache,
        config: &Config,
        position: usize,
        state: AttentionRow<'_>,
        rotations: &[(f32, f32)],
        scores: &mut [f32],
    ) {
        cpu::rms_norm_heads(state.q, &self.q_norm, config.epsilon);
        cpu::rms_norm_heads(state.k, &self.k_norm, config.epsilon);
        let first = if self.sliding {
            (position + 1).saturating_sub(config.window)
        } else {
            0
        };
        cpu::rope(state.q, rotations);
        cpu::rope(state.k, rotations);
        cache.store(position, state.k, state.v);
        config.heads.attend(
            cache,
            first,
            state.q,
            &mut scores[first..=position],
            state.attended,
        );
        for (head, gate) in state
            .attended
            .chunks_exact_mut(config.heads.width)
            .zip(state.gates)
        {
            let scale = (1.0 + (-*gate).exp()).recip();
            for value in head {
                *value *= scale;
            }
        }
    }
}

/// One tile of temporary projections. Persistent state remains in `State`.
pub(super) struct TileScratch {
    conv_in: Vec<f32>,
    conv_out: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gates: Vec<f32>,
    attended: Vec<f32>,
    scores: Vec<f32>,
    pub(super) global_rotations: Vec<(f32, f32)>,
    pub(super) sliding_rotations: Vec<(f32, f32)>,
}

impl TileScratch {
    pub(super) fn new(config: &Config, context: usize, size: usize) -> Self {
        let rows = |cols| vec![0.0; size * cols];
        let rotary = || vec![(0.0, 0.0); size * (config.heads.width / 2)];
        Self {
            conv_in: rows(3 * config.width),
            conv_out: rows(config.width),
            q: rows(config.heads.query_width()),
            k: rows(config.heads.kv_width()),
            v: rows(config.heads.kv_width()),
            gates: rows(config.heads.query),
            attended: rows(config.heads.query_width()),
            scores: vec![0.0; context],
            global_rotations: rotary(),
            sliding_rotations: rotary(),
        }
    }
}
