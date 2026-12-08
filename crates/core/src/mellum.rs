//! Mellum's pre-normalized decoder, grouped-query attention and routed SwiGLU experts.

mod config;
#[cfg(test)]
mod cpu_tiling;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(all(test, feature = "cuda"))]
mod diagnostic;
mod draft;
mod execution;
mod experts;
#[cfg(feature = "cuda")]
pub(crate) use experts::{group_plan_groups, group_plan_words};
#[cfg(feature = "cuda")]
mod hybrid;
#[cfg(all(test, feature = "cuda"))]
mod route_attribution;
#[cfg(all(test, feature = "cuda"))]
pub(crate) mod route_trace;
mod routing;
mod speculative;
pub(crate) use draft::{Draft, require_greedy};
pub(crate) use speculative::Lookahead;

use crate::{
    Error, Result,
    gguf::{Gguf, GgufTensor},
    ops::{Ops, WeightType},
};
use config::{Config, EXPERTS, HEADS, INNER, LAYERS, VOCAB, WIDTH};
pub(crate) use execution::Workspace;

pub(crate) fn retained_prefix(position: usize, desired: usize, context: usize) -> usize {
    let first_present = position.saturating_sub(context.min(config::WINDOW));
    let first_needed = (desired + 1).saturating_sub(config::WINDOW);
    if first_present <= first_needed {
        desired
    } else {
        0
    }
}
#[cfg(feature = "cuda")]
pub(crate) use hybrid::{Hybrid, HybridWorkspace};

pub(crate) struct Layer<D: Ops> {
    #[cfg(feature = "cuda")]
    table: D::ExpertTable,
    attention_norm: D::Vector,
    query_norm: D::Vector,
    key_norm: D::Vector,
    query: D::Matrix,
    key: D::Matrix,
    value: D::Matrix,
    output: D::Matrix,
    ffn_norm: D::Vector,
    router: D::Matrix,
    gate: Vec<D::Matrix>,
    up: Vec<D::Matrix>,
    down: Vec<D::Matrix>,
}

pub(crate) struct Network<D: Ops> {
    device: D,
    context_limit: usize,
    embedding: D::Matrix,
    stage: Stage<D>,
    output: Head<D>,
}

pub(crate) struct Head<D: Ops> {
    norm: D::Vector,
    matrix: D::Matrix,
}

struct Stage<D: Ops> {
    layers: Vec<Layer<D>>,
    sliding: Vec<bool>,
    epsilon: f32,
    amplitude: f32,
    full_freqs: D::Vector,
    local_freqs: D::Vector,
}

#[derive(Clone, Copy)]
enum Role {
    Projection,
    Value,
    Output,
    Router,
    ExpertDown,
}

/// File-level quantization identifies the supported profile. Every projection
/// still uses the encoding of its own tensor, including the 896-wide down rows.
fn binding(kind: WeightType, file_type: u32, role: Role, name: &str) -> Result<()> {
    use WeightType::*;
    let allowed = match (file_type, role) {
        (_, Role::Router) => kind == F32,
        (32, _) => kind == Bf16,
        (7, _) => kind == Q8_0,
        (18, Role::ExpertDown) => kind == Q8_0,
        (18, _) => kind == Q6K,
        (15, Role::ExpertDown) => matches!(kind, Q8_0 | Q5_0),
        (15, Role::Value) => matches!(kind, Q4K | Q6K),
        (15, Role::Output) => kind == Q6K,
        (15, _) => kind == Q4K,
        _ => false,
    };
    if allowed {
        Ok(())
    } else {
        Err(Error::unsupported(format!(
            "Mellum file type {file_type}, {name} has encoding {kind:?}"
        )))
    }
}

struct Loader<'a, D: Ops> {
    gguf: &'a mut Gguf,
    device: &'a D,
    file_type: u32,
}

impl<D: Ops> Loader<'_, D> {
    fn embedding(&mut self) -> Result<D::Matrix> {
        self.matrix("token_embd.weight", WIDTH, VOCAB, Role::Projection)
    }

    fn output(&mut self) -> Result<Head<D>> {
        Ok(Head {
            norm: self.vector("output_norm.weight", WIDTH)?,
            matrix: self.matrix("output.weight", WIDTH, VOCAB, Role::Output)?,
        })
    }

    fn stage(&mut self, config: &Config, indices: std::ops::Range<usize>) -> Result<Stage<D>> {
        let sliding = config.sliding[indices.clone()].to_vec();
        Ok(Stage {
            layers: indices
                .map(|index| self.layer(index))
                .collect::<Result<_>>()?,
            sliding,
            epsilon: config.epsilon,
            amplitude: config.amplitude,
            full_freqs: self.device.rotary_frequencies(config.full_freqs.clone())?,
            local_freqs: self.device.rotary_frequencies(config.local_freqs.clone())?,
        })
    }

    fn matrix(&mut self, name: &str, columns: usize, rows: usize, role: Role) -> Result<D::Matrix> {
        let tensor = self.gguf.take_matrix(name, columns, rows)?;
        binding(tensor.kind(), self.file_type, role, name)?;
        let bytes = self.gguf.read_matrix(&tensor)?;
        Self::upload(self.device, &tensor, columns, rows, bytes)
    }

    fn experts(
        &mut self,
        name: &str,
        columns: usize,
        rows: usize,
        role: Role,
    ) -> Result<Vec<D::Matrix>> {
        let tensor = self.gguf.take_experts(name, columns, rows, EXPERTS)?;
        binding(tensor.kind(), self.file_type, role, name)?;
        let device = self.device;
        let mut matrices = Vec::with_capacity(EXPERTS);
        self.gguf.for_each_expert(&tensor, |bytes| {
            matrices.push(Self::upload(device, &tensor, columns, rows, bytes)?);
            Ok(())
        })?;
        Ok(matrices)
    }

    fn upload(
        device: &D,
        tensor: &GgufTensor,
        columns: usize,
        rows: usize,
        bytes: Vec<u8>,
    ) -> Result<D::Matrix> {
        let kind = tensor.kind();
        if matches!(kind, WeightType::F32 | WeightType::Q8_0) {
            kind.validate(&bytes)?;
        }
        device.matrix(kind, columns, rows, bytes)
    }

    fn vector(&mut self, name: &str, width: usize) -> Result<D::Vector> {
        self.device.vector(self.gguf.floats(name, &[width])?)
    }

    fn layer(&mut self, index: usize) -> Result<Layer<D>> {
        let name = |role| format!("blk.{index}.{role}.weight");
        Ok(Layer {
            #[cfg(feature = "cuda")]
            table: Default::default(),
            attention_norm: self.vector(&name("attn_norm"), WIDTH)?,
            query_norm: self.vector(&name("attn_q_norm"), HEADS.width)?,
            key_norm: self.vector(&name("attn_k_norm"), HEADS.width)?,
            query: self.matrix(
                &name("attn_q"),
                WIDTH,
                HEADS.query_width(),
                Role::Projection,
            )?,
            key: self.matrix(&name("attn_k"), WIDTH, HEADS.kv_width(), Role::Projection)?,
            value: self.matrix(&name("attn_v"), WIDTH, HEADS.kv_width(), Role::Value)?,
            output: self.matrix(
                &name("attn_output"),
                HEADS.query_width(),
                WIDTH,
                Role::Projection,
            )?,
            ffn_norm: self.vector(&name("ffn_norm"), WIDTH)?,
            router: self.matrix(&name("ffn_gate_inp"), WIDTH, EXPERTS, Role::Router)?,
            gate: self.experts(&name("ffn_gate_exps"), WIDTH, INNER, Role::Projection)?,
            up: self.experts(&name("ffn_up_exps"), WIDTH, INNER, Role::Projection)?,
            down: self.experts(&name("ffn_down_exps"), INNER, WIDTH, Role::ExpertDown)?,
        })
    }
}

impl<D: routing::RoutedOps> Network<D> {
    pub(crate) fn device(&self) -> &D {
        &self.device
    }

    pub(crate) fn load(mut gguf: Gguf, vocab: usize, device: D) -> Result<Self> {
        let config = Config::read(&gguf, vocab)?;
        let context_limit = device.target_context_limit(config.file_type);
        let guard = device.enter()?;
        device.begin_weights()?;
        let mut loader = Loader {
            device: &device,
            gguf: &mut gguf,
            file_type: config.file_type,
        };
        let embedding = loader.embedding()?;
        let output = loader.output()?;
        let stage = loader.stage(&config, 0..LAYERS)?;
        gguf.finish()?;
        device.finish_weights()?;
        drop(guard);
        Ok(Self {
            device,
            context_limit,
            embedding,
            stage,
            output,
        })
    }
}
