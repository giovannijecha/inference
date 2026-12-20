//! Checkpoint identifiers and verified text dialects.
use crate::{Error, Result, tokenizer::Pretokenizer};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Framing {
    Embedded,
    ChatMl,
    TextThinking,
    Messages,
}

pub(crate) fn framing(id: &str) -> Option<Framing> {
    match id {
        "lfm3" => Some(Framing::Embedded),
        "nanbeige" => Some(Framing::TextThinking),
        "qwen4exp" => Some(Framing::ChatMl),
        "inkling2_loop" => Some(Framing::Messages),
        _ => None,
    }
}

pub(crate) fn bpe(architecture: &str, pre: &str) -> Result<Pretokenizer> {
    match (architecture, pre) {
        ("lfm3", "lfm2") => Ok(Pretokenizer::WholePiece),
        ("qwen2", "qwen2") | ("qwen4exp", "qwen4" | "qwen2") => Ok(Pretokenizer::SingleDigit),
        ("inkling2_loop", "inkling2") => Ok(Pretokenizer::O200k),
        _ => Err(Error::unsupported("unverified GGUF pre-tokenizer")),
    }
}

pub(crate) fn sentence_piece(architecture: &str, pre: &str) -> bool {
    matches!((architecture, pre), ("nanbeige", "default"))
}

pub(crate) fn array_key(kind: u32, key: &str) -> bool {
    matches!(
        (kind, key),
        (
            4,
            "inkling2_loop.attention.head_count" | "inkling2_loop.attention.head_count_kv",
        ) | (
            5,
            "tokenizer.ggml.token_type"
                | "lfm3.attention.head_count_kv"
                | "inkling2_loop.attention.head_count"
                | "inkling2_loop.attention.head_count_kv"
                | "qwen4exp.attention.compress_ratios"
                | "qwen4exp.ple.layers"
                | "qwen4exp.rope.dimension_sections",
        ) | (
            7,
            "lfm3.attention.sliding_window_pattern"
                | "inkling2_loop.attention.sliding_window_pattern"
                | "qwen4exp.attention.recurrent_layers",
        ) | (
            10,
            "qwen4exp.ple.layer_multipliers"
                | "qwen4exp.ple.head_offsets"
                | "qwen4exp.ple.head_vocab_sizes",
        )
    )
}
