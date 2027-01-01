//! Validated hyperparameters for looped dense GQA (`nanbeige`) checkpoints.

use crate::{
    Error, Result,
    execution::looped::LoopSpec,
    format::{gguf::Gguf, limits::MAX_CONTEXT_TOKENS},
    ops::Heads,
};

const MAX_LAYERS: usize = 128;
const MAX_WIDTH: usize = 16_384;
const MAX_HIDDEN: usize = 65_536;
const MAX_HEADS: usize = 128;
const MAX_HEAD_DIM: usize = 256;

#[derive(Clone, Debug)]
pub(crate) struct Config {
    pub(crate) width: usize,
    pub(crate) hidden: usize,
    pub(crate) heads: Heads,
    pub(crate) rotary_dim: usize,
    pub(crate) rope_base: f32,
    pub(crate) rope_interleaved: bool,
    pub(crate) epsilon: f32,
    pub(crate) context: usize,
    pub(crate) vocab: usize,
    pub(crate) loop_spec: LoopSpec,
    pub(crate) skip_loop_final_norm: bool,
}

impl Config {
    pub(crate) fn from_gguf(gguf: &Gguf, vocab: usize) -> Result<Self> {
        let p = "nanbeige";
        let layers = gguf.dimension(&format!("{p}.block_count"), MAX_LAYERS)?;
        let num_loops = if gguf.contains_key(&format!("{p}.num_loops")) {
            gguf.dimension(&format!("{p}.num_loops"), 16)?
        } else {
            1
        };
        let loop_spec = LoopSpec::new(layers, 0, layers, num_loops)?;
        let skip_loop_final_norm = gguf.flag(&format!("{p}.skip_loop_final_norm"))?;
        let context = gguf.dimension(&format!("{p}.context_length"), MAX_CONTEXT_TOKENS)?;
        let width = gguf.dimension(&format!("{p}.embedding_length"), MAX_WIDTH)?;
        let hidden = gguf.dimension(&format!("{p}.feed_forward_length"), MAX_HIDDEN)?;
        let query = gguf.dimension(&format!("{p}.attention.head_count"), MAX_HEADS)?;
        let kv = gguf.dimension(&format!("{p}.attention.head_count_kv"), MAX_HEADS)?;
        if query % kv != 0 {
            return Err(Error::invalid(
                "nanbeige query heads must be a multiple of KV heads",
            ));
        }
        let key_len = gguf.dimension(&format!("{p}.attention.key_length"), MAX_HEAD_DIM)?;
        let val_len = gguf.dimension(&format!("{p}.attention.value_length"), MAX_HEAD_DIM)?;
        if key_len != val_len || !key_len.is_multiple_of(32) {
            return Err(Error::unsupported(
                "nanbeige requires equal key/value head dims divisible by 32",
            ));
        }
        let rotary_dim = if gguf.contains_key(&format!("{p}.rope.dimension_count")) {
            gguf.dimension(&format!("{p}.rope.dimension_count"), key_len)?
        } else {
            key_len
        };
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > key_len {
            return Err(Error::invalid("invalid nanbeige rotary dimension"));
        }
        let rope_base = gguf.f32(&format!("{p}.rope.freq_base"))?;
        let epsilon = gguf.f32(&format!("{p}.attention.layer_norm_rms_epsilon"))?;
        if !rope_base.is_finite() || rope_base <= 0.0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(Error::invalid("invalid nanbeige rope_base or epsilon"));
        }
        if gguf.contains_key(&format!("{p}.vocab_size")) {
            let meta_vocab = gguf.u32(&format!("{p}.vocab_size"))? as usize;
            if meta_vocab != vocab {
                return Err(Error::invalid(format!(
                    "nanbeige vocab_size {meta_vocab} differs from tokenizer vocab {vocab}"
                )));
            }
        }
        Ok(Self {
            width,
            hidden,
            heads: Heads {
                query,
                kv,
                width: key_len,
            },
            rotary_dim,
            rope_base,
            // Llama-derived GGUF checkpoints store Q/K in interleaved RoPE order.
            rope_interleaved: true,
            epsilon,
            context,
            vocab,
            loop_spec,
            skip_loop_final_norm,
        })
    }

    pub(crate) fn physical_layers(&self) -> usize {
        self.loop_spec.physical_layers()
    }

    pub(crate) fn logical_layers(&self) -> usize {
        self.loop_spec.logical_layers()
    }

    pub(crate) fn rope_frequencies(&self) -> Vec<f32> {
        let pairs = self.rotary_dim / 2;
        let base = f64::from(self.rope_base);
        (0..pairs)
            .map(|i| base.powf(-2.0 * (i as f64) / (self.rotary_dim as f64)) as f32)
            .collect()
    }
}
