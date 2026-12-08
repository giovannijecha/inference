//! LFM3: sandwich-normalized tri-hybrid layers and tied logits.

mod config;
#[cfg(all(test, feature = "cuda"))]
mod diagnostic;
mod execution;
mod memory;
mod mixer;
mod rows;

use crate::{Error, Result, gguf::Gguf, ops::Ops};
use config::Config;
#[cfg(feature = "cuda")]
use execution::CohortWorkspace;
pub(crate) use execution::Workspace;
use mixer::Mixer;

struct Layer<D: Ops> {
    pre_mixer: D::Vector,
    post_mixer: D::Vector,
    mixer: Mixer<D>,
    pre_ffn: D::Vector,
    post_ffn: D::Vector,
    gate: D::Matrix,
    up: D::Matrix,
    down: D::Matrix,
}

pub(crate) struct Network<D: Ops> {
    // A dormant device workspace owns its captured schedule; drop it
    // before releasing the model weights referenced by that schedule.
    pool: std::sync::Mutex<Option<Box<Workspace<D>>>>,
    // Cohort graphs bind their own scratch/control addresses, not any
    // particular session. Keep at most one workspace per live lane count.
    #[cfg(feature = "cuda")]
    cohorts: std::sync::Mutex<[Option<Box<CohortWorkspace<D>>>; 7]>,
    device: D,
    config: Config,
    vocab: usize,
    embedding: D::Matrix,
    output_norm: D::Vector,
    layers: Vec<Layer<D>>,
    global_freqs: D::Vector,
    sliding_freqs: D::Vector,
}

impl<D: Ops> Network<D> {
    pub(crate) fn load(mut gguf: Gguf, vocab: usize, device: D) -> Result<Self> {
        let guard = device.enter()?;
        let config = Config::read(&gguf)?;
        device.begin_weights()?;
        let width = config.width;
        let hidden = config.hidden;
        let embedding = matrix(&device, &mut gguf, "token_embd.weight", width, vocab)?;
        let output_norm = vector(&device, &mut gguf, "output_norm.weight", &[width])?;
        let head = config.heads.width;
        let factors = gguf.floats("rope_freqs.weight", &[head / 2])?;
        if factors.iter().any(|&factor| factor < 1.0) {
            return Err(Error::unsupported("LFM3 RoPE factors below 1"));
        }
        let frequency = |base: f32, pair: usize| base.powf(-((2 * pair) as f32) / head as f32);
        let global_freqs = device.rotary_frequencies(
            factors
                .into_iter()
                .enumerate()
                .map(|(pair, factor)| frequency(config.full_base, pair) / factor)
                .collect(),
        )?;
        let sliding_freqs = device.rotary_frequencies(
            (0..head / 2)
                .map(|pair| frequency(config.sliding_base, pair))
                .collect(),
        )?;
        let mut layers = Vec::with_capacity(config.kinds.len());
        for (index, &kind) in config.kinds.iter().enumerate() {
            let name = |stem: &str| format!("blk.{index}.{stem}.weight");
            layers.push(Layer {
                pre_mixer: vector(&device, &mut gguf, &name("attn_norm"), &[width])?,
                post_mixer: vector(&device, &mut gguf, &name("post_attention_norm"), &[width])?,
                mixer: Mixer::read(&device, &mut gguf, &config, index, kind)?,
                pre_ffn: vector(&device, &mut gguf, &name("ffn_norm"), &[width])?,
                post_ffn: vector(&device, &mut gguf, &name("post_ffw_norm"), &[width])?,
                gate: matrix(&device, &mut gguf, &name("ffn_gate"), width, hidden)?,
                up: matrix(&device, &mut gguf, &name("ffn_up"), width, hidden)?,
                down: matrix(&device, &mut gguf, &name("ffn_down"), hidden, width)?,
            });
        }
        gguf.finish()?;
        device.finish_weights()?;
        drop(guard);
        Ok(Self {
            pool: Default::default(),
            #[cfg(feature = "cuda")]
            cohorts: Default::default(),
            device,
            config,
            vocab,
            embedding,
            output_norm,
            layers,
            global_freqs,
            sliding_freqs,
        })
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.config
            .context_limit
            .min(self.device.verified_context_limit())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn device(&self) -> &D {
        &self.device
    }
}

fn matrix<D: Ops>(
    device: &D,
    gguf: &mut Gguf,
    name: &str,
    columns: usize,
    rows: usize,
) -> Result<D::Matrix> {
    let (kind, bytes) = gguf.matrix_data(name, columns, rows)?;
    device.matrix(kind, columns, rows, bytes)
}

fn vector<D: Ops>(device: &D, gguf: &mut Gguf, name: &str, shape: &[usize]) -> Result<D::Vector> {
    device.vector(gguf.floats(name, shape)?)
}
