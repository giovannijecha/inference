//! Metadata decoding and structural validation for `qwen4exp` GGUF checkpoints.

use crate::{
    Error, Result,
    cpu::attention::sparse_indexer::SparseIndexConfig,
    format::{gguf::Gguf, limits::MAX_CONTEXT_TOKENS},
    ops::Heads,
};

/// Per-Layer Embedding (PLE) hashed n-gram table configuration.
#[derive(Clone, Debug)]
pub(crate) struct PleConfig {
    pub(crate) layers: Vec<usize>,
    pub(crate) ngram_size: usize,
    pub(crate) heads_per_ngram: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) conv_dilation: usize,
    pub(crate) eos_token_id: u32,
    pub(crate) head_dim: usize,
    pub(crate) multipliers: Vec<u64>,
    pub(crate) head_offsets: Vec<u64>,
    pub(crate) head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    pub(crate) fn total_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub(crate) fn embed_width(&self) -> usize {
        self.total_heads() * self.head_dim
    }

    pub(crate) fn total_rows(&self) -> usize {
        self.head_offsets
            .last()
            .zip(self.head_vocab_sizes.last())
            .map(|(&off, &sz)| (off + sz) as usize)
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LayerKind {
    DeltaNet,
    FullSparseGqa { compress_ratio: usize },
}

/// Validated `qwen4exp` model hyperparameters.
#[derive(Clone, Debug)]
pub(crate) struct Config {
    pub(crate) main_layers: usize,
    pub(crate) nextn_layers: usize,
    pub(crate) vocab: usize,
    pub(crate) width: usize,
    pub(crate) context_limit: usize,
    pub(crate) epsilon: f32,
    pub(crate) heads: Heads,
    pub(crate) rotary_dim: usize,
    pub(crate) rotary_freqs: Vec<f32>,
    pub(crate) hc_count: usize,
    pub(crate) hc_low_rank: usize,
    pub(crate) expert_count: usize,
    pub(crate) expert_used_count: usize,
    pub(crate) expert_ffn: usize,
    pub(crate) shared_ffn: usize,
    pub(crate) ssm_conv_kernel: usize,
    pub(crate) ssm_key_head_dim: usize,
    pub(crate) ssm_value_head_dim: usize,
    pub(crate) ssm_num_k_heads: usize,
    pub(crate) ssm_num_v_heads: usize,
    pub(crate) indexer: SparseIndexConfig,
    pub(crate) layers: Vec<LayerKind>,
    pub(crate) ple: Option<PleConfig>,
}

impl Config {
    pub(crate) fn read(gguf: &Gguf, vocab: usize) -> Result<Self> {
        let total_blocks = gguf.dimension("qwen4exp.block_count", 256)?;
        let nextn_layers = if gguf.contains_key("qwen4exp.nextn_predict_layers") {
            gguf.u32("qwen4exp.nextn_predict_layers")? as usize
        } else {
            0
        };
        if nextn_layers >= total_blocks {
            return Err(Error::invalid(
                "qwen4exp nextn_predict_layers >= block_count",
            ));
        }
        let main_layers = total_blocks - nextn_layers;
        let width = gguf.dimension("qwen4exp.embedding_length", 16_384)?;
        let raw_ctx = gguf.dimension("qwen4exp.context_length", 2_097_152)?;
        let context_limit = raw_ctx.min(MAX_CONTEXT_TOKENS);
        let epsilon = gguf.f32("qwen4exp.attention.layer_norm_rms_epsilon")?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(Error::invalid("qwen4exp rms epsilon must be positive"));
        }

        let query_heads = gguf.dimension("qwen4exp.attention.head_count", 256)?;
        let kv_heads = gguf.dimension("qwen4exp.attention.head_count_kv", 64)?;
        let head_dim = gguf.dimension("qwen4exp.attention.key_length", 512)?;
        let value_dim = gguf.dimension("qwen4exp.attention.value_length", 512)?;
        if head_dim != value_dim || !query_heads.is_multiple_of(kv_heads) {
            return Err(Error::unsupported("qwen4exp head geometry mismatch"));
        }
        let heads = Heads {
            query: query_heads,
            kv: kv_heads,
            width: head_dim,
        };

        let rotary_dim = gguf.dimension("qwen4exp.rope.dimension_count", head_dim)?;
        if !rotary_dim.is_multiple_of(2) {
            return Err(Error::invalid("qwen4exp rotary_dim must be even"));
        }
        let freq_base = gguf.f32("qwen4exp.rope.freq_base")?;
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return Err(Error::invalid("qwen4exp rope.freq_base must be positive"));
        }
        let pairs = rotary_dim / 2;
        let rotary_freqs = (0..pairs)
            .map(|i| (freq_base as f64).powf(-(2.0 * i as f64) / rotary_dim as f64) as f32)
            .collect();

        let hc_count = gguf.dimension("qwen4exp.hyper_connection.count", 16)?;
        let hc_low_rank = gguf.dimension("qwen4exp.hyper_connection.low_rank", 4096)?;

        let expert_count = gguf.dimension("qwen4exp.expert_count", 512)?;
        let expert_used_count = gguf.dimension("qwen4exp.expert_used_count", 32)?;
        let expert_ffn = gguf.dimension("qwen4exp.expert_feed_forward_length", 16_384)?;
        let shared_ffn = gguf.dimension("qwen4exp.expert_shared_feed_forward_length", 16_384)?;
        if expert_used_count > expert_count {
            return Err(Error::invalid("qwen4exp expert_used_count > expert_count"));
        }

        let ssm_conv_kernel = gguf.dimension("qwen4exp.ssm.conv_kernel", 16)?;
        let ssm_state_size = gguf.dimension("qwen4exp.ssm.state_size", 512)?;
        let ssm_num_k_heads = gguf.dimension("qwen4exp.ssm.group_count", 256)?;
        let ssm_num_v_heads = gguf.dimension("qwen4exp.ssm.time_step_rank", 256)?;
        let ssm_inner = gguf.dimension("qwen4exp.ssm.inner_size", 32_768)?;
        if !ssm_inner.is_multiple_of(ssm_num_v_heads)
            || !ssm_num_v_heads.is_multiple_of(ssm_num_k_heads)
        {
            return Err(Error::invalid("qwen4exp ssm head geometry mismatch"));
        }
        let ssm_value_head_dim = ssm_inner / ssm_num_v_heads;

        let idx_heads = gguf.dimension("qwen4exp.attention.indexer.head_count", 64)?;
        let idx_dim = gguf.dimension("qwen4exp.attention.indexer.key_length", 256)?;
        let idx_top_k = gguf.dimension("qwen4exp.attention.indexer.top_k", 65_536)?;
        let recurrent_flags = gguf.bool_array("qwen4exp.attention.recurrent_layers")?;
        let compress_ratios = gguf.i32_array("qwen4exp.attention.compress_ratios")?;
        if recurrent_flags.len() < main_layers || compress_ratios.len() < main_layers {
            return Err(Error::invalid(
                "qwen4exp layer arrays shorter than main_layers",
            ));
        }

        let mut layers = Vec::with_capacity(main_layers);
        let mut default_cr = 4_usize;
        for i in 0..main_layers {
            if recurrent_flags[i] {
                layers.push(LayerKind::DeltaNet);
            } else {
                let cr = (compress_ratios[i] as usize).max(1);
                default_cr = cr;
                layers.push(LayerKind::FullSparseGqa { compress_ratio: cr });
            }
        }
        let indexer = SparseIndexConfig {
            num_q_heads: idx_heads,
            head_dim: idx_dim,
            rotary_dim,
            compress_ratio: default_cr,
            top_k_tokens: idx_top_k,
        };
        indexer.validate()?;

        let ple = if gguf.contains_key("qwen4exp.ple.layers") {
            let ple_layers: Vec<usize> = gguf
                .i32_array("qwen4exp.ple.layers")?
                .iter()
                .map(|&v| v as usize)
                .collect();
            let ngram_size = gguf.dimension("qwen4exp.ple.ngram_size", 8)?;
            let heads_per_ngram = gguf.dimension("qwen4exp.ple.heads_per_ngram", 64)?;
            let conv_kernel = gguf.dimension("qwen4exp.ple.conv_kernel", 16)?;
            let eos_token_id = gguf.u32("qwen4exp.ple.eos_token_id")?;
            let ple_dim = gguf.dimension("qwen4exp.embedding_length_per_layer_input", 1024)?;
            let multipliers = gguf.u64_array("qwen4exp.ple.layer_multipliers")?.to_vec();
            let head_offsets = gguf.u64_array("qwen4exp.ple.head_offsets")?.to_vec();
            let head_vocab_sizes = gguf.u64_array("qwen4exp.ple.head_vocab_sizes")?.to_vec();
            let total_heads = (ngram_size - 1) * heads_per_ngram;
            if multipliers.len() < ngram_size
                || head_offsets.len() != total_heads
                || head_vocab_sizes.len() != total_heads
                || total_heads * ple_dim != width
            {
                return Err(Error::invalid("qwen4exp PLE metadata shape mismatch"));
            }
            Some(PleConfig {
                layers: ple_layers,
                ngram_size,
                heads_per_ngram,
                conv_kernel,
                conv_dilation: 3, // Qwen4 PLE dilated conv dilation = 3
                eos_token_id,
                head_dim: ple_dim,
                multipliers,
                head_offsets,
                head_vocab_sizes,
            })
        } else {
            None
        };

        Ok(Self {
            main_layers,
            nextn_layers,
            vocab,
            width,
            context_limit,
            epsilon,
            heads,
            rotary_dim,
            rotary_freqs,
            hc_count,
            hc_low_rank,
            expert_count,
            expert_used_count,
            expert_ffn,
            shared_ffn,
            ssm_conv_kernel,
            ssm_key_head_dim: ssm_state_size,
            ssm_value_head_dim,
            ssm_num_k_heads,
            ssm_num_v_heads,
            indexer,
            layers,
            ple,
        })
    }

    pub(crate) const fn stream_width(&self) -> usize {
        self.hc_count * self.width
    }

    pub(crate) const fn ssm_qkv_dim(&self) -> usize {
        2 * self.ssm_num_k_heads * self.ssm_key_head_dim
            + self.ssm_num_v_heads * self.ssm_value_head_dim
    }

    pub(crate) const fn ssm_value_dim(&self) -> usize {
        self.ssm_num_v_heads * self.ssm_value_head_dim
    }

    pub(crate) const fn ssm_qkv_gate_dim(&self) -> usize {
        self.ssm_qkv_dim() + self.ssm_value_dim()
    }
}
