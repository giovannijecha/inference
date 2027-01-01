//! Configuration parsing and untrusted-input validation for `inkling2_loop`.

use crate::{
    Error, Result,
    execution::looped::LoopSpec,
    format::{gguf::Gguf, limits::MAX_CONTEXT_TOKENS},
    ops::Heads,
};

/// Validated hyperparameters for an `inkling2_loop` checkpoint.
#[derive(Clone, Debug)]
pub(crate) struct Config {
    pub(crate) physical_layers: usize,
    pub(crate) loop_spec: LoopSpec,
    pub(crate) context_limit: usize,
    pub(crate) width: usize,
    pub(crate) expert_ffn: usize,
    pub(crate) heads: Heads,
    pub(crate) vocab: usize,
    pub(crate) vocab_padded: usize,
    pub(crate) epsilon: f32,
    pub(crate) expert_count: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_weights_scale: f32,
    pub(crate) situ_beta: f32,
    pub(crate) situ_linear_beta: f32,
    pub(crate) attn_res_block_size: usize,
    pub(crate) softcap: f32,
    pub(crate) window: usize,
    pub(crate) swa_pattern: Vec<bool>,
    pub(crate) l_cache: usize,
    pub(crate) d_rel: usize,
    pub(crate) rel_extent: usize,
    pub(crate) qk_clip: f32,
    pub(crate) rel_clip: f32,
    pub(crate) log_scale_floor: usize,
    pub(crate) log_scale_alpha: f32,
    pub(crate) loop_gate_rank: usize,
}

impl Config {
    pub(crate) fn read(gguf: &Gguf, vocab: usize) -> Result<Self> {
        // Explicitly reject multimodal/vision checkpoints or tensors.
        for (name, _) in gguf.tensor_sizes() {
            if name.starts_with("v.")
                || name.starts_with("mm.")
                || name.starts_with("vision.")
                || name.contains("mmproj")
            {
                return Err(Error::unsupported(format!(
                    "inkling2_loop vision/mmproj tensor {name:?} is not supported"
                )));
            }
        }
        // Explicitly reject varying-loop checkpoints (`loop.varying == true`).
        if gguf.flag("inkling2_loop.loop.varying")? {
            return Err(Error::unsupported(
                "inkling2_loop.loop.varying=true is not supported",
            ));
        }

        let physical_layers = gguf.dimension("inkling2_loop.block_count", 128)?;
        let context_limit = gguf.dimension("inkling2_loop.context_length", MAX_CONTEXT_TOKENS)?;
        let width = gguf.dimension("inkling2_loop.embedding_length", 32_768)?;
        let expert_ffn = if gguf.contains_key("inkling2_loop.expert_feed_forward_length") {
            gguf.dimension("inkling2_loop.expert_feed_forward_length", 65_536)?
        } else {
            gguf.dimension("inkling2_loop.feed_forward_length", 65_536)?
        };
        let query =
            gguf.u32_or_uniform("inkling2_loop.attention.head_count", physical_layers)? as usize;
        let kv =
            gguf.u32_or_uniform("inkling2_loop.attention.head_count_kv", physical_layers)? as usize;
        let head_dim = gguf.dimension("inkling2_loop.attention.key_length", 128)?;
        let val_dim = gguf.dimension("inkling2_loop.attention.value_length", 128)?;
        if head_dim != val_dim || !head_dim.is_multiple_of(32) {
            return Err(Error::unsupported(
                "inkling2_loop requires equal key/value head_dim multiple of 32 and <= 128",
            ));
        }
        if query == 0 || kv == 0 || !query.is_multiple_of(kv) {
            return Err(Error::invalid("invalid inkling2_loop GQA head counts"));
        }
        let heads = Heads {
            query,
            kv,
            width: head_dim,
        };

        let epsilon = gguf.f32("inkling2_loop.attention.layer_norm_rms_epsilon")?;
        let expert_count = gguf.dimension("inkling2_loop.expert_count", 256)?;
        let top_k = gguf.dimension("inkling2_loop.expert_used_count", 16)?;
        if top_k > expert_count {
            return Err(Error::invalid(
                "inkling2_loop expert_used_count exceeds expert_count",
            ));
        }
        let expert_weights_scale = gguf.f32("inkling2_loop.expert_weights_scale")?;
        let situ_beta = gguf.f32("inkling2_loop.activation.situ_beta")?;
        let situ_linear_beta = gguf.f32("inkling2_loop.activation.situ_linear_beta")?;
        let attn_res_block_size = gguf.dimension("inkling2_loop.attn_res.block_size", 64)?;
        let softcap = gguf.f32("inkling2_loop.final_logit_softcapping")?;
        let window = gguf.dimension("inkling2_loop.attention.sliding_window", 65_536)?;
        if !window.is_multiple_of(16) {
            return Err(Error::unsupported(
                "inkling2_loop sliding_window must be a multiple of 16",
            ));
        }
        let swa_pattern = gguf
            .bool_array("inkling2_loop.attention.sliding_window_pattern")?
            .to_vec();
        if swa_pattern.len() != physical_layers {
            return Err(Error::invalid(
                "inkling2_loop sliding_window_pattern length mismatch",
            ));
        }
        let l_cache = gguf.dimension("inkling2_loop.shortconv.l_cache", 9)?;
        if l_cache < 2 {
            return Err(Error::invalid(
                "inkling2_loop shortconv.l_cache must be >= 2",
            ));
        }
        let d_rel = gguf.dimension("inkling2_loop.attention.relative_length", 32)?;
        let rel_extent = gguf.dimension("inkling2_loop.attention.relative_extent", 65_536)?;
        let qk_clip = gguf.f32("inkling2_loop.attention.qk_clip")?;
        let rel_clip = gguf.f32("inkling2_loop.attention.relative_clip")?;
        let log_scale_floor =
            gguf.dimension("inkling2_loop.attention.log_scale_floor", 1_048_576)?;
        let log_scale_alpha = gguf.f32("inkling2_loop.attention.log_scale_alpha")?;

        let loop_start = gguf.u32("inkling2_loop.loop.start")? as usize;
        let loop_end = gguf.u32("inkling2_loop.loop.end")? as usize;
        let loop_count = gguf.dimension("inkling2_loop.loop.count", 16)?;
        let loop_gate_rank = gguf.dimension("inkling2_loop.loop.gate_rank", 1024)?;
        let loop_spec = LoopSpec::new(physical_layers, loop_start, loop_end, loop_count)?;
        if !loop_start.is_multiple_of(attn_res_block_size)
            || !(loop_end - loop_start).is_multiple_of(attn_res_block_size)
            || !physical_layers.is_multiple_of(attn_res_block_size)
        {
            return Err(Error::unsupported(
                "inkling2_loop loop boundaries and block_count must align to attn_res.block_size",
            ));
        }
        if 1 + physical_layers / attn_res_block_size > 16 {
            return Err(Error::unsupported(
                "inkling2_loop AttnRes bank depth exceeds supported limit of 16",
            ));
        }
        for v in [
            epsilon,
            expert_weights_scale,
            situ_beta,
            situ_linear_beta,
            softcap,
            qk_clip,
            rel_clip,
            log_scale_alpha,
        ] {
            if !v.is_finite() {
                return Err(Error::invalid("non-finite inkling2_loop metadata float"));
            }
        }
        if epsilon <= 0.0
            || situ_beta <= 0.0
            || situ_linear_beta <= 0.0
            || softcap <= 0.0
            || qk_clip <= 0.0
            || rel_clip <= 0.0
        {
            return Err(Error::invalid("non-positive inkling2_loop hyperparameter"));
        }

        // Real checkpoints pad output/embd rows (`vocab_padded >= tokenizer vocab`).
        let vocab_padded = if let Some(shape) = gguf.tensor_shape("output.weight") {
            if shape.len() != 2 || shape[0] != width || shape[1] < vocab {
                return Err(Error::invalid("inkling2_loop output.weight shape mismatch"));
            }
            shape[1]
        } else {
            vocab
        };

        Ok(Self {
            physical_layers,
            loop_spec,
            context_limit,
            width,
            expert_ffn,
            heads,
            vocab,
            vocab_padded,
            epsilon,
            expert_count,
            top_k,
            expert_weights_scale,
            situ_beta,
            situ_linear_beta,
            attn_res_block_size,
            softcap,
            window,
            swa_pattern,
            l_cache,
            d_rel,
            rel_extent,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            loop_gate_rank,
        })
    }

    pub(crate) fn logical_layers(&self) -> usize {
        self.loop_spec.logical_layers()
    }

    pub(crate) fn is_global(&self, phys: usize) -> bool {
        !self.swa_pattern[phys]
    }

    pub(crate) fn rel_extent_for(&self, phys: usize) -> usize {
        if self.is_global(phys) {
            self.rel_extent
        } else {
            self.window
        }
    }

    pub(crate) fn prelude_banks(&self) -> usize {
        1 + self.loop_spec.start() / self.attn_res_block_size
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn loop_banks(&self) -> usize {
        (self.loop_spec.end() - self.loop_spec.start()) / self.attn_res_block_size
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn max_main_banks(&self) -> usize {
        1 + self.physical_layers / self.attn_res_block_size
    }

    /// Checked element upper bound for single-token balanced row packing inside
    /// an outer dense-prefix CUDA Graph (`count == 1`).
    #[cfg(feature = "cuda")]
    pub(crate) fn outer_decode_packing_elems(&self) -> Option<usize> {
        let q_width = self.heads.query.checked_mul(self.heads.width)?;
        Some(self.width.max(q_width))
    }

    /// Checked element upper bound for single-token balanced row packing inside
    /// the resident looped-core CUDA Graph (`count == 1`).
    #[cfg(feature = "cuda")]
    pub(crate) fn core_decode_packing_elems(&self) -> Option<usize> {
        let outer = self.outer_decode_packing_elems()?;
        let ctrl_width = if self.loop_spec.count() > 1 {
            self.width.checked_mul(2)?.max(self.loop_gate_rank)
        } else {
            self.width
        };
        let moe_down = self.top_k.checked_mul(self.expert_ffn)?;
        Some(outer.max(ctrl_width).max(moe_down))
    }

    /// Maps each logical layer `0..logical_layers()` to `(is_global, sub_index)` where
    /// `sub_index` indexes either the global KV arenas or the sliding-window KV arenas.
    pub(crate) fn logical_kv_map(&self) -> (Vec<(bool, usize)>, usize, usize) {
        let mut map = Vec::with_capacity(self.logical_layers());
        let mut g_idx = 0usize;
        let mut w_idx = 0usize;
        for step in self.loop_spec.steps() {
            if self.is_global(step.physical_layer) {
                map.push((true, g_idx));
                g_idx += 1;
            } else {
                map.push((false, w_idx));
                w_idx += 1;
            }
        }
        (map, g_idx, w_idx)
    }
}
