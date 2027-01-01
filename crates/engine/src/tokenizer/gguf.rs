//! GGUF tokenizer extraction for supported byte-BPE and SentencePiece models.

use crate::{Error, Result, format::gguf::Gguf};

use super::{
    Pretokenizer, Tokenizer,
    spm::{PrependScheme, SpmConfig},
};

pub(crate) struct RawGgufTokenizer(RawKind);

enum RawKind {
    Bpe {
        tokens: Vec<String>,
        types: Vec<i32>,
        merges: Vec<String>,
        eos: u32,
        pretokenizer: Pretokenizer,
    },
    Spm {
        tokens: Vec<String>,
        types: Vec<i32>,
        scores: Vec<f32>,
        config: SpmConfig,
    },
}

impl RawGgufTokenizer {
    pub(crate) fn vocab_size(&self) -> usize {
        match &self.0 {
            RawKind::Bpe { tokens, .. } | RawKind::Spm { tokens, .. } => tokens.len(),
        }
    }

    pub(crate) fn build(self) -> Result<Tokenizer> {
        match self.0 {
            RawKind::Bpe {
                tokens,
                types,
                merges,
                eos,
                pretokenizer,
            } => Tokenizer::new_with_pretokenizer(tokens, types, merges, eos, pretokenizer),
            RawKind::Spm {
                tokens,
                types,
                scores,
                config,
            } => Tokenizer::new_spm(tokens, types, scores, config),
        }
    }
}

pub(crate) fn extract_gguf_tokenizer(
    gguf: &mut Gguf,
    architecture: &str,
) -> Result<RawGgufTokenizer> {
    match gguf.text("tokenizer.ggml.model")? {
        "gpt2" => extract_gpt2(gguf, architecture),
        "llama" => extract_spm(gguf, architecture),
        other => Err(Error::unsupported(format!(
            "unsupported GGUF tokenizer model {other}"
        ))),
    }
}

fn bpe(architecture: &str, pre: &str) -> Result<Pretokenizer> {
    match (architecture, pre) {
        ("lfm3", "lfm2") => Ok(Pretokenizer::WholePiece),
        ("qwen2", "qwen2") | ("qwen4exp", "qwen4" | "qwen2") => Ok(Pretokenizer::SingleDigit),
        ("inkling2_loop", "inkling2") => Ok(Pretokenizer::O200k),
        _ => Err(Error::unsupported("unverified GGUF pre-tokenizer")),
    }
}

fn sentence_piece(architecture: &str, pre: &str) -> bool {
    matches!((architecture, pre), ("nanbeige", "default"))
}

fn extract_gpt2(gguf: &mut Gguf, architecture: &str) -> Result<RawGgufTokenizer> {
    let pretokenizer = bpe(architecture, gguf.text("tokenizer.ggml.pre")?)?;
    if gguf.flag("tokenizer.ggml.add_bos_token")? || gguf.flag("tokenizer.ggml.add_eos_token")? {
        return Err(Error::unsupported("automatic BOS or EOS insertion"));
    }
    Ok(RawGgufTokenizer(RawKind::Bpe {
        tokens: gguf.take_texts("tokenizer.ggml.tokens")?,
        types: gguf.take_i32s("tokenizer.ggml.token_type")?,
        merges: gguf.take_texts("tokenizer.ggml.merges")?,
        eos: gguf.u32("tokenizer.ggml.eos_token_id")?,
        pretokenizer,
    }))
}

fn extract_spm(gguf: &mut Gguf, architecture: &str) -> Result<RawGgufTokenizer> {
    let pre = if gguf.contains_key("tokenizer.ggml.pre") {
        gguf.text("tokenizer.ggml.pre")?
    } else {
        "default"
    };
    if !sentence_piece(architecture, pre) {
        return Err(Error::unsupported(format!(
            "unverified SentencePiece tokenizer for {architecture} ({pre})"
        )));
    }
    if gguf.flag("tokenizer.ggml.add_eos_token")?
        || gguf.flag("tokenizer.ggml.add_sep_token")?
        || gguf.flag("tokenizer.ggml.remove_extra_whitespaces")?
        || gguf.flag("tokenizer.ggml.treat_whitespace_as_suffix")?
    {
        return Err(Error::unsupported(
            "unsupported SentencePiece tokenizer flags",
        ));
    }
    let add_space_prefix = if gguf.contains_key("tokenizer.ggml.add_space_prefix") {
        gguf.flag("tokenizer.ggml.add_space_prefix")?
    } else {
        true
    };
    let prepend_scheme = if gguf.contains_key("tokenizer.ggml.metaspace.prepend_scheme") {
        match gguf.text("tokenizer.ggml.metaspace.prepend_scheme")? {
            "first" => PrependScheme::First,
            "always" => PrependScheme::Always,
            "never" => PrependScheme::Never,
            other => {
                return Err(Error::unsupported(format!(
                    "unsupported metaspace.prepend_scheme {other}"
                )));
            }
        }
    } else if add_space_prefix {
        PrependScheme::Always
    } else {
        PrependScheme::Never
    };
    let add_bos = gguf.flag("tokenizer.ggml.add_bos_token")?;
    let bos = if gguf.contains_key("tokenizer.ggml.bos_token_id") {
        Some(gguf.u32("tokenizer.ggml.bos_token_id")?)
    } else {
        None
    };
    let config = SpmConfig {
        eos: gguf.u32("tokenizer.ggml.eos_token_id")?,
        bos,
        add_bos,
        add_space_prefix,
        prepend_scheme,
    };
    Ok(RawGgufTokenizer(RawKind::Spm {
        tokens: gguf.take_texts("tokenizer.ggml.tokens")?,
        types: gguf.take_i32s("tokenizer.ggml.token_type")?,
        scores: gguf.take_f32s("tokenizer.ggml.scores")?,
        config,
    }))
}

pub(crate) fn read_tokenizer(gguf: &mut Gguf, architecture: &str) -> Result<Tokenizer> {
    extract_gguf_tokenizer(gguf, architecture)?.build()
}
