//! Safetensors BF16/F32 weight loader for dense GQA / looped (`nanbeige` / `llama`) checkpoints.

#[cfg(feature = "cuda")]
use std::sync::Mutex;

use super::{
    config::Config,
    weights::{LayerWeights, Network},
};
use crate::json::Value as JsonValue;
use crate::{
    Error, LoadOptions, Result,
    execution::looped::LoopSpec,
    format::{limits::MAX_CONTEXT_TOKENS, safetensors::SafeTensors},
    ops::DeviceBackend,
    ops::Heads,
};

const MAX_LAYERS: usize = 128;
const MAX_WIDTH: usize = 16_384;
const MAX_HIDDEN: usize = 65_536;
const MAX_HEADS: usize = 128;
const MAX_HEAD_DIM: usize = 256;

impl Config {
    pub(crate) fn from_hf_json(doc: &JsonValue, vocab: usize) -> Result<Self> {
        let model_type = doc
            .get("model_type")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid("config.json missing string model_type"))?;
        if !matches!(model_type, "nanbeige" | "llama") {
            return Err(Error::unsupported(format!(
                "safetensors model_type {model_type:?}"
            )));
        }
        let layers = req_dim(doc, "num_hidden_layers", MAX_LAYERS)?;
        let num_loops = opt_dim(doc, "num_loops", 16)?.unwrap_or(1);
        let loop_spec = LoopSpec::new(layers, 0, layers, num_loops)?;
        let skip_loop_final_norm = doc
            .get("skip_loop_final_norm")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let width = req_dim(doc, "hidden_size", MAX_WIDTH)?;
        let hidden = req_dim(doc, "intermediate_size", MAX_HIDDEN)?;
        let query = req_dim(doc, "num_attention_heads", MAX_HEADS)?;
        let kv = opt_dim(doc, "num_key_value_heads", MAX_HEADS)?.unwrap_or(query);
        if query % kv != 0 {
            return Err(Error::invalid(
                "nanbeige query heads must be a multiple of KV heads",
            ));
        }
        let head_dim = match opt_dim(doc, "head_dim", MAX_HEAD_DIM)? {
            Some(d) => d,
            None => {
                if !width.is_multiple_of(query) {
                    return Err(Error::invalid(
                        "hidden_size must be divisible by num_attention_heads",
                    ));
                }
                width / query
            }
        };
        if head_dim == 0 || !head_dim.is_multiple_of(32) || head_dim > MAX_HEAD_DIM {
            return Err(Error::unsupported(
                "nanbeige requires head_dim divisible by 32",
            ));
        }
        let context = opt_dim(doc, "max_position_embeddings", MAX_CONTEXT_TOKENS)?
            .unwrap_or(4096)
            .min(MAX_CONTEXT_TOKENS);
        let rope_base = doc
            .get("rope_theta")
            .and_then(JsonValue::as_f64)
            .unwrap_or(10_000.0) as f32;
        let epsilon = doc
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .unwrap_or(1e-5) as f32;
        if !rope_base.is_finite() || rope_base <= 0.0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(Error::invalid(
                "invalid nanbeige rope_theta or rms_norm_eps",
            ));
        }
        if let Some(cfg_vocab) = opt_dim(doc, "vocab_size", 1_048_576)?
            && cfg_vocab != vocab
        {
            return Err(Error::invalid(format!(
                "config vocab_size {cfg_vocab} differs from tokenizer vocab {vocab}"
            )));
        }
        Ok(Self {
            width,
            hidden,
            heads: Heads {
                query,
                kv,
                width: head_dim,
            },
            rotary_dim: head_dim,
            rope_base,
            // HuggingFace Safetensors checkpoints use split-half (NeoX) RoPE layout.
            rope_interleaved: false,
            epsilon,
            context,
            vocab,
            loop_spec,
            skip_loop_final_norm,
        })
    }
}

impl<D: DeviceBackend> Network<D> {
    pub(crate) fn load_safetensors(
        tensors: &SafeTensors,
        config_doc: &JsonValue,
        vocab: usize,
        device: D,
    ) -> Result<Self> {
        let config = Config::from_hf_json(config_doc, vocab)?;
        let (embedding, output_norm, output, layers, rotations) = {
            let _guard = device.enter()?;
            device.begin_weights()?;
            let qw = config.heads.query_width();
            let kvw = config.heads.kv_width();
            let embedding = load_st_matrix(
                &device,
                tensors,
                "model.embed_tokens.weight",
                vocab,
                config.width,
            )?;
            let output_norm =
                device.vector(tensors.tensor_f32("model.norm.weight", &[config.width])?)?;
            let output_name = if tensors.contains("lm_head.weight") {
                "lm_head.weight"
            } else {
                "model.embed_tokens.weight"
            };
            let output = load_st_matrix(&device, tensors, output_name, vocab, config.width)?;
            let mut layers = Vec::with_capacity(config.physical_layers());
            for i in 0..config.physical_layers() {
                let p = format!("model.layers.{i}");
                layers.push(LayerWeights {
                    attn_norm: device.vector(
                        tensors
                            .tensor_f32(&format!("{p}.input_layernorm.weight"), &[config.width])?,
                    )?,
                    q: load_st_matrix(
                        &device,
                        tensors,
                        &format!("{p}.self_attn.q_proj.weight"),
                        qw,
                        config.width,
                    )?,
                    k: load_st_matrix(
                        &device,
                        tensors,
                        &format!("{p}.self_attn.k_proj.weight"),
                        kvw,
                        config.width,
                    )?,
                    v: load_st_matrix(
                        &device,
                        tensors,
                        &format!("{p}.self_attn.v_proj.weight"),
                        kvw,
                        config.width,
                    )?,
                    o: load_st_matrix(
                        &device,
                        tensors,
                        &format!("{p}.self_attn.o_proj.weight"),
                        config.width,
                        qw,
                    )?,
                    ffn_norm: device.vector(tensors.tensor_f32(
                        &format!("{p}.post_attention_layernorm.weight"),
                        &[config.width],
                    )?)?,
                    gate: load_st_matrix(
                        &device,
                        tensors,
                        &format!("{p}.mlp.gate_proj.weight"),
                        config.hidden,
                        config.width,
                    )?,
                    up: load_st_matrix(
                        &device,
                        tensors,
                        &format!("{p}.mlp.up_proj.weight"),
                        config.hidden,
                        config.width,
                    )?,
                    down: load_st_matrix(
                        &device,
                        tensors,
                        &format!("{p}.mlp.down_proj.weight"),
                        config.width,
                        config.hidden,
                    )?,
                });
            }
            let rotations = device.rotary_frequencies(config.rope_frequencies())?;
            device.finish_weights()?;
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
            shared_scratch: Mutex::new(super::workspace::ScratchState::default()),
            #[cfg(feature = "cuda")]
            batch_aux: Mutex::new(None),
        })
    }
}

fn load_st_matrix<D: DeviceBackend>(
    device: &D,
    tensors: &SafeTensors,
    name: &str,
    rows: usize,
    columns: usize,
) -> Result<D::Matrix> {
    let (kind, slice) = tensors.matrix_bytes(name, rows, columns)?;
    device.matrix_slice(kind, columns, rows, slice)
}

fn req_dim(doc: &JsonValue, key: &str, max: usize) -> Result<usize> {
    opt_dim(doc, key, max)?.ok_or_else(|| Error::invalid(format!("config.json missing {key}")))
}

fn opt_dim(doc: &JsonValue, key: &str, max: usize) -> Result<Option<usize>> {
    let Some(val) = doc.get(key) else {
        return Ok(None);
    };
    let n = val
        .as_u64()
        .ok_or_else(|| Error::invalid(format!("config.json {key} must be a positive integer")))?;
    let n = usize::try_from(n)
        .map_err(|_| Error::invalid(format!("config.json {key} exceeds platform size")))?;
    if n == 0 || n > max {
        return Err(Error::invalid(format!(
            "config.json {key}={n} outside 1..={max}"
        )));
    }
    Ok(Some(n))
}
