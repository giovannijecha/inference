//! LFM3 CPU adapter: sandwich-normalized tri-hybrid layers and tied logits.

mod config;
mod mixer;
mod prefill;

use crate::{
    Error, Result,
    cpu::{self, Matrix},
    gguf::Gguf,
};
use config::Config;
use mixer::Mixer;

struct Layer {
    pre_mixer: Vec<f32>,
    post_mixer: Vec<f32>,
    mixer: Mixer,
    pre_ffn: Vec<f32>,
    post_ffn: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

pub(crate) struct Network {
    config: Config,
    embedding: Matrix,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    global_freqs: Vec<f32>,
    sliding_freqs: Vec<f32>,
}

pub(crate) struct Workspace {
    memories: Vec<mixer::State>,
    scratch: mixer::Scratch,
    tile: Option<Box<prefill::Tile>>,
    tokens: Vec<f32>,
    normalized: Vec<f32>,
    branch: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl Network {
    pub(crate) fn load(mut gguf: Gguf, vocab: usize) -> Result<Self> {
        let config = Config::read(&gguf)?;
        let width = config.width;
        let hidden = config.hidden;
        let embedding = gguf.matrix("token_embd.weight", width, vocab)?;
        let output_norm = gguf.floats("output_norm.weight", &[width])?;
        let head = config.heads.width;
        let factors = gguf.floats("rope_freqs.weight", &[head / 2])?;
        if factors.iter().any(|&factor| factor < 1.0) {
            return Err(Error::unsupported("LFM3 RoPE factors below 1"));
        }
        let frequency = |base: f32, pair: usize| base.powf(-((2 * pair) as f32) / head as f32);
        let global_freqs = factors
            .into_iter()
            .enumerate()
            .map(|(pair, factor)| frequency(config.full_base, pair) / factor)
            .collect();
        let sliding_freqs = (0..head / 2)
            .map(|pair| frequency(config.sliding_base, pair))
            .collect();
        let mut layers = Vec::with_capacity(config.kinds.len());
        for (index, &kind) in config.kinds.iter().enumerate() {
            let name = |stem: &str| format!("blk.{index}.{stem}.weight");
            layers.push(Layer {
                pre_mixer: gguf.floats(&name("attn_norm"), &[width])?,
                post_mixer: gguf.floats(&name("post_attention_norm"), &[width])?,
                mixer: Mixer::read(&mut gguf, &config, index, kind)?,
                pre_ffn: gguf.floats(&name("ffn_norm"), &[width])?,
                post_ffn: gguf.floats(&name("post_ffw_norm"), &[width])?,
                gate: gguf.matrix(&name("ffn_gate"), width, hidden)?,
                up: gguf.matrix(&name("ffn_up"), width, hidden)?,
                down: gguf.matrix(&name("ffn_down"), hidden, width)?,
            });
        }
        gguf.finish()?;
        Ok(Self {
            config,
            embedding,
            output_norm,
            layers,
            global_freqs,
            sliding_freqs,
        })
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.config.context_limit
    }

    pub(crate) fn workspace(
        &self,
        context: usize,
        tile_size: Option<usize>,
        partial_tiles: bool,
    ) -> Result<Workspace> {
        let config = &self.config;
        let limit = self.context_limit();
        if !(1..=limit).contains(&context) {
            return Err(Error::invalid(format!("context must be in 1..={limit}")));
        }
        let memories = self
            .layers
            .iter()
            .map(|layer| layer.mixer.state(config, context))
            .collect::<Result<_>>()?;
        Ok(Workspace {
            memories,
            scratch: mixer::Scratch::new(config, context),
            tile: tile_size
                .map(|size| Box::new(prefill::Tile::new(config, context, size, partial_tiles))),
            tokens: vec![0.0; config.width],
            normalized: vec![0.0; config.width],
            branch: vec![0.0; config.width],
            gate: vec![0.0; config.hidden],
            up: vec![0.0; config.hidden],
        })
    }

    pub(crate) fn forward(
        &self,
        token: u32,
        position: usize,
        work: &mut Workspace,
        logits: Option<&mut [f32]>,
    ) {
        let epsilon = self.config.epsilon;
        rotations(
            position,
            &self.global_freqs,
            &mut work.scratch.global_rotations,
        );
        rotations(
            position,
            &self.sliding_freqs,
            &mut work.scratch.sliding_rotations,
        );
        self.embedding.read_row(token as usize, &mut work.tokens);
        for (layer, memory) in self.layers.iter().zip(&mut work.memories) {
            cpu::rms_norm(
                &work.tokens,
                &layer.pre_mixer,
                epsilon,
                &mut work.normalized,
            );
            layer.mixer.forward(
                memory,
                &self.config,
                position,
                &work.normalized,
                &mut work.branch,
                &mut work.scratch,
            );
            cpu::rms_norm_in_place(&mut work.branch, &layer.post_mixer, epsilon);
            cpu::add_in_place(&mut work.tokens, &work.branch);

            cpu::rms_norm(&work.tokens, &layer.pre_ffn, epsilon, &mut work.normalized);
            layer.gate.project(&work.normalized, &mut work.gate);
            layer.up.project(&work.normalized, &mut work.up);
            cpu::swiglu(&mut work.gate, &work.up);
            layer.down.project(&work.gate, &mut work.branch);
            cpu::rms_norm_in_place(&mut work.branch, &layer.post_ffn, epsilon);
            cpu::add_in_place(&mut work.tokens, &work.branch);
        }
        if let Some(logits) = logits {
            self.output_logits(&work.tokens, &mut work.normalized, logits);
        }
    }

    fn output_logits(&self, input: &[f32], normalized: &mut [f32], logits: &mut [f32]) {
        cpu::rms_norm(input, &self.output_norm, self.config.epsilon, normalized);
        self.embedding.project(normalized, logits);
    }
}

impl Workspace {
    pub(crate) fn tile_min(&self) -> Option<usize> {
        self.tile
            .as_ref()
            .map(|tile| if tile.partial { 2 } else { tile.size })
    }
}

fn row<T>(rows: &[T], stride: usize, index: usize) -> &[T] {
    &rows[index * stride..(index + 1) * stride]
}

fn row_mut<T>(rows: &mut [T], stride: usize, index: usize) -> &mut [T] {
    &mut rows[index * stride..(index + 1) * stride]
}

fn rotations(position: usize, frequencies: &[f32], dst: &mut [(f32, f32)]) {
    for (dst, &frequency) in dst.iter_mut().zip(frequencies) {
        *dst = (position as f32 * frequency).sin_cos();
    }
}
