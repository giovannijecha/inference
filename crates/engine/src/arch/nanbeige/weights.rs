//! Immutable weights and shared CUDA pool ownership for looped dense GQA (`nanbeige`).

#[cfg(feature = "cuda")]
use std::sync::Mutex;

use super::config::Config;
#[cfg(feature = "cuda")]
use super::{cuda_batch::BatchAux, cuda_pool::SharedPagedPool, workspace::ScratchState};
use crate::{LoadOptions, Result, format::gguf::Gguf, ops::DeviceBackend, ops::Ops};
#[cfg(feature = "cuda")]
use std::sync::Arc;

pub(crate) struct LayerWeights<D: Ops> {
    pub(crate) attn_norm: D::Vector,
    pub(crate) q: D::Matrix,
    pub(crate) k: D::Matrix,
    pub(crate) v: D::Matrix,
    pub(crate) o: D::Matrix,
    pub(crate) ffn_norm: D::Vector,
    pub(crate) gate: D::Matrix,
    pub(crate) up: D::Matrix,
    pub(crate) down: D::Matrix,
}

pub(crate) struct Network<D: DeviceBackend> {
    pub(crate) device: D,
    pub(crate) config: Config,
    pub(crate) embedding: D::Matrix,
    pub(crate) layers: Vec<LayerWeights<D>>,
    pub(crate) output_norm: D::Vector,
    pub(crate) output: D::Matrix,
    pub(crate) rotations: D::Vector,
    pub(crate) options: LoadOptions,
    #[cfg(feature = "cuda")]
    pub(super) shared_pool: Mutex<Option<Arc<Mutex<SharedPagedPool>>>>,
    #[cfg(feature = "cuda")]
    pub(super) shared_scratch: Mutex<ScratchState>,
    #[cfg(feature = "cuda")]
    pub(super) batch_aux: Mutex<Option<BatchAux>>,
}

impl<D: DeviceBackend> Network<D> {
    #[cfg(feature = "cuda")]
    pub(crate) fn device(&self) -> &D {
        &self.device
    }

    pub(crate) fn config(&self) -> &Config {
        &self.config
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.config.context
    }

    pub(crate) fn with_load_options(mut self, options: LoadOptions) -> Self {
        self.options = options;
        self
    }

    pub(crate) fn load_gguf(mut gguf: Gguf, vocab: usize, device: D) -> Result<Self> {
        let config = Config::from_gguf(&gguf, vocab)?;
        let (embedding, output_norm, output, layers, rotations) = {
            let _guard = device.enter()?;
            device.begin_weights()?;
            let embedding =
                load_matrix(&mut gguf, &device, "token_embd.weight", config.width, vocab)?;
            let output_norm = device.vector(gguf.floats("output_norm.weight", &[config.width])?)?;
            let output = load_matrix(&mut gguf, &device, "output.weight", config.width, vocab)?;

            let qw = config.heads.query_width();
            let kvw = config.heads.kv_width();
            let mut layers = Vec::with_capacity(config.physical_layers());
            for i in 0..config.physical_layers() {
                let p = format!("blk.{i}");
                layers.push(LayerWeights {
                    attn_norm: device
                        .vector(gguf.floats(&format!("{p}.attn_norm.weight"), &[config.width])?)?,
                    q: load_matrix(
                        &mut gguf,
                        &device,
                        &format!("{p}.attn_q.weight"),
                        config.width,
                        qw,
                    )?,
                    k: load_matrix(
                        &mut gguf,
                        &device,
                        &format!("{p}.attn_k.weight"),
                        config.width,
                        kvw,
                    )?,
                    v: load_matrix(
                        &mut gguf,
                        &device,
                        &format!("{p}.attn_v.weight"),
                        config.width,
                        kvw,
                    )?,
                    o: load_matrix(
                        &mut gguf,
                        &device,
                        &format!("{p}.attn_output.weight"),
                        qw,
                        config.width,
                    )?,
                    ffn_norm: device
                        .vector(gguf.floats(&format!("{p}.ffn_norm.weight"), &[config.width])?)?,
                    gate: load_matrix(
                        &mut gguf,
                        &device,
                        &format!("{p}.ffn_gate.weight"),
                        config.width,
                        config.hidden,
                    )?,
                    up: load_matrix(
                        &mut gguf,
                        &device,
                        &format!("{p}.ffn_up.weight"),
                        config.width,
                        config.hidden,
                    )?,
                    down: load_matrix(
                        &mut gguf,
                        &device,
                        &format!("{p}.ffn_down.weight"),
                        config.hidden,
                        config.width,
                    )?,
                });
            }
            let rotations = device.rotary_frequencies(config.rope_frequencies())?;
            gguf.validate_catalog()?;
            device.finish_weights()?;
            if device.releases_weight_cache() {
                gguf.finish_release_read_cache()?;
            } else {
                gguf.finish()?;
            }
            (embedding, output_norm, output, layers, rotations)
        };
        Ok(Self {
            device,
            config,
            embedding,
            layers,
            output_norm,
            output,
            rotations,
            options: LoadOptions::default(),
            #[cfg(feature = "cuda")]
            shared_pool: Mutex::new(None),
            #[cfg(feature = "cuda")]
            shared_scratch: Mutex::new(ScratchState::default()),
            #[cfg(feature = "cuda")]
            batch_aux: Mutex::new(None),
        })
    }
}

fn load_matrix<D: Ops>(
    gguf: &mut Gguf,
    device: &D,
    name: &str,
    columns: usize,
    rows: usize,
) -> Result<D::Matrix> {
    let tensor = gguf.take_matrix(name, columns, rows)?;
    gguf.with_matrix_slice(&tensor, |slice| {
        device.matrix_slice(tensor.kind(), columns, rows, slice)
    })
}
