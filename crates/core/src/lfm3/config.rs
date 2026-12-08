//! Loader-side validation for the tri-hybrid LFM3 profile.

use crate::{Error, Result, gguf::Gguf, limits::MAX_CONTEXT_TOKENS, ops::Heads};

#[derive(Clone, Copy)]
pub(super) enum LayerKind {
    ShortConv,
    GlobalAttention,
    SlidingAttention,
}

pub(super) struct Config {
    pub(super) width: usize,
    pub(super) hidden: usize,
    pub(super) heads: Heads,
    pub(super) kinds: Vec<LayerKind>,
    pub(super) taps: usize,
    pub(super) window: usize,
    pub(super) epsilon: f32,
    pub(super) full_base: f32,
    pub(super) sliding_base: f32,
    pub(super) context_limit: usize,
}

impl Config {
    pub(super) fn read(gguf: &Gguf) -> Result<Self> {
        let supported = [
            "lfm3.block_count",
            "lfm3.context_length",
            "lfm3.embedding_length",
            "lfm3.feed_forward_length",
            "lfm3.attention.head_count",
            "lfm3.attention.head_count_kv",
            "lfm3.attention.key_length",
            "lfm3.attention.value_length",
            "lfm3.attention.layer_norm_rms_epsilon",
            "lfm3.attention.sliding_window_pattern",
            "lfm3.attention.sliding_window",
            "lfm3.rope.dimension_count",
            "lfm3.rope.freq_base",
            "lfm3.rope.freq_base_swa",
            "lfm3.shortconv.l_cache",
        ];
        if let Some(key) = gguf
            .keys()
            .find(|key| key.starts_with("lfm3.") && !supported.contains(key))
        {
            return Err(Error::unsupported(format!("LFM3 metadata {key}")));
        }
        let count = gguf.dimension("lfm3.block_count", 64)?;
        let kv_counts = gguf.i32_array("lfm3.attention.head_count_kv")?;
        let sliding = gguf.bool_array("lfm3.attention.sliding_window_pattern")?;
        if kv_counts.len() != count || sliding.len() != count {
            return Err(Error::invalid(
                "LFM3 layer metadata arrays must match the block count",
            ));
        }
        let query = gguf.dimension("lfm3.attention.head_count", 64)?;
        if kv_counts
            .iter()
            .any(|&count| !(0..=query as i32).contains(&count))
        {
            return Err(Error::invalid(
                "LFM3 KV head counts must be between zero and the query head count",
            ));
        }
        let kv = kv_counts
            .iter()
            .copied()
            .find(|&heads| heads != 0)
            .ok_or_else(|| Error::unsupported("LFM3 profile needs attention layers"))?
            as usize;
        if !query.is_multiple_of(kv)
            || kv_counts
                .iter()
                .any(|&count| count != 0 && count as usize != kv)
        {
            return Err(Error::unsupported(
                "LFM3 requires the same whole query groups in all attention layers",
            ));
        }
        let mut kinds = Vec::with_capacity(count);
        for (&kv, &sliding) in kv_counts.iter().zip(sliding) {
            kinds.push(match (kv, sliding) {
                (0, false) => LayerKind::ShortConv,
                (0, true) => {
                    return Err(Error::invalid(
                        "an LFM3 convolution layer cannot use sliding attention",
                    ));
                }
                (_, true) => LayerKind::SlidingAttention,
                (_, false) => LayerKind::GlobalAttention,
            });
        }
        let head_width = gguf.dimension("lfm3.attention.key_length", 512)?;
        if !head_width.is_multiple_of(2)
            || gguf.dimension("lfm3.attention.value_length", 512)? != head_width
            || gguf.dimension("lfm3.rope.dimension_count", 512)? != head_width
        {
            return Err(Error::unsupported(
                "LFM3 requires equal even head widths and padded full-width RoPE",
            ));
        }
        let heads = Heads {
            query,
            kv,
            width: head_width,
        };
        let epsilon = gguf.f32("lfm3.attention.layer_norm_rms_epsilon")?;
        let full_base = gguf.f32("lfm3.rope.freq_base")?;
        let sliding_base = gguf.f32("lfm3.rope.freq_base_swa")?;
        if !epsilon.is_finite()
            || epsilon <= 0.0
            || [full_base, sliding_base]
                .into_iter()
                .any(|base| !base.is_finite() || base < 1.0)
        {
            return Err(Error::invalid("invalid LFM3 RMSNorm epsilon or RoPE base"));
        }
        let global = kinds
            .iter()
            .filter(|&&kind| matches!(kind, LayerKind::GlobalAttention))
            .count();
        let sliding = kinds
            .iter()
            .filter(|&&kind| matches!(kind, LayerKind::SlidingAttention))
            .count();
        let window = gguf.dimension("lfm3.attention.sliding_window", 1 << 20)?;
        let kv_bytes = 2 * heads.kv_width() * size_of::<f32>();
        let fixed_sliding = sliding * window * kv_bytes;
        let state_budget = 2_usize << 30;
        let budget_limit = if global == 0 {
            MAX_CONTEXT_TOKENS
        } else {
            state_budget.saturating_sub(fixed_sliding) / (global * kv_bytes)
        };
        let context_limit = gguf
            .dimension("lfm3.context_length", 1 << 20)?
            .min(MAX_CONTEXT_TOKENS)
            .min(budget_limit);
        Ok(Self {
            width: gguf.dimension("lfm3.embedding_length", 4096)?,
            hidden: gguf.dimension("lfm3.feed_forward_length", 16_384)?,
            heads,
            kinds,
            taps: gguf.dimension("lfm3.shortconv.l_cache", 32)?,
            window,
            epsilon,
            full_base,
            sliding_base,
            context_limit,
        })
    }
}
