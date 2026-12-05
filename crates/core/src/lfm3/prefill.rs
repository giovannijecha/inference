//! Layer-major processing of one bounded causal tile at a time.

use super::{Network, Workspace, config::Config, mixer, rotations, row, row_mut};
use crate::cpu;

pub(super) struct Tile {
    pub(super) size: usize,
    pub(super) partial: bool,
    mixer: mixer::TileScratch,
    tokens: Vec<f32>,
    normalized: Vec<f32>,
    branch: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl Tile {
    pub(super) fn new(config: &Config, context: usize, size: usize, partial: bool) -> Self {
        let rows = |cols| vec![0.0; size * cols];
        Self {
            size,
            partial,
            mixer: mixer::TileScratch::new(config, context, size),
            tokens: rows(config.width),
            normalized: rows(config.width),
            branch: rows(config.width),
            gate: rows(config.hidden),
            up: rows(config.hidden),
        }
    }
}

impl Network {
    /// Call only after Session has validated all IDs and the context budget.
    pub(crate) fn prefill_tiles(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut Workspace,
        logits: &mut [f32],
    ) {
        let batch = work
            .tile
            .as_mut()
            .expect("tile scratch on the selected prefill path");
        let size = batch.size;
        let tiled = if batch.partial {
            tokens.len()
        } else {
            tokens.len() / size * size
        };
        debug_assert!(tiled > 0);
        let remainder = &tokens[tiled..];
        let mut last_size = 0;
        for (ix, tile) in tokens[..tiled].chunks(size).enumerate() {
            self.eval_tile(tile, start + ix * size, &mut work.memories, batch);
            last_size = tile.len();
        }
        if remainder.is_empty() {
            self.output_logits(
                row(&batch.tokens, self.config.width, last_size - 1),
                &mut work.normalized,
                logits,
            );
        } else {
            let from = start + tokens.len() - remainder.len();
            for (i, &token) in remainder.iter().enumerate() {
                let output = (i + 1 == remainder.len()).then_some(&mut *logits);
                self.forward(token, from + i, work, output);
            }
        }
    }

    fn eval_tile(
        &self,
        tokens: &[u32],
        start: usize,
        memories: &mut [mixer::State],
        work: &mut Tile,
    ) {
        let config = &self.config;
        let width = config.width;
        let epsilon = config.epsilon;
        let rotary = config.heads.width / 2;
        let count = tokens.len();
        let states = &mut work.tokens[..count * width];
        let normalized = &mut work.normalized[..count * width];
        let branch = &mut work.branch[..count * width];
        let gate = &mut work.gate[..count * config.hidden];
        let up = &mut work.up[..count * config.hidden];
        for (i, &token) in tokens.iter().enumerate() {
            self.embedding
                .read_row(token as usize, row_mut(states, width, i));
            rotations(
                start + i,
                &self.global_freqs,
                row_mut(&mut work.mixer.global_rotations, rotary, i),
            );
            rotations(
                start + i,
                &self.sliding_freqs,
                row_mut(&mut work.mixer.sliding_rotations, rotary, i),
            );
        }
        // Each layer consumes the entire tile from the previous layer. The
        // mixer updates its KV/conv state in increasing position order.
        for (layer, memory) in self.layers.iter().zip(memories) {
            norm_rows(states, &layer.pre_mixer, epsilon, normalized);
            layer
                .mixer
                .forward_tile(memory, config, start, normalized, branch, &mut work.mixer);
            residual_rows(states, branch, &layer.post_mixer, epsilon);

            norm_rows(states, &layer.pre_ffn, epsilon, normalized);
            layer.gate.project_tile(normalized, gate);
            layer.up.project_tile(normalized, up);
            cpu::swiglu(gate, up);
            layer.down.project_tile(gate, branch);
            residual_rows(states, branch, &layer.post_ffn, epsilon);
        }
    }
}

fn norm_rows(input: &[f32], norm: &[f32], epsilon: f32, output: &mut [f32]) {
    for (from, to) in input
        .chunks_exact(norm.len())
        .zip(output.chunks_exact_mut(norm.len()))
    {
        cpu::rms_norm(from, norm, epsilon, to);
    }
}

fn residual_rows(input: &mut [f32], branch: &mut [f32], norm: &[f32], epsilon: f32) {
    cpu::rms_norm_heads(branch, norm, epsilon);
    cpu::add_in_place(input, branch);
}
