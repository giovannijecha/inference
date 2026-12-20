//! Byte-level BPE and SentencePiece tokenizers for verified model checkpoints.

use crate::{Error, Result};

mod bpe;
mod gguf;
mod hf;
mod pretokenizer;
mod spm;
#[cfg(test)]
mod spm_tests;
#[cfg(test)]
mod tests;
mod unicode;

pub(crate) use gguf::{extract_gguf_tokenizer, read_tokenizer};

use bpe::BpeTokenizer;
use spm::{SpmConfig, SpmTokenizer};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Pretokenizer {
    WholePiece,
    SingleDigit,
    O200k,
}

pub(super) const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
pub(super) const CONTROL: i32 = 3;
pub(super) const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;
pub(super) const BYTE: i32 = 6;
const END_OF_TEXT: &str = "<|endoftext|>";

/// Verified tokenizer for raw text encoding and generated token ID decoding.
#[derive(PartialEq, Eq)]
pub struct Tokenizer {
    kind: TokenizerKind,
}

#[derive(PartialEq, Eq)]
enum TokenizerKind {
    Bpe(BpeTokenizer),
    Spm(SpmTokenizer),
}

impl Tokenizer {
    #[cfg(test)]
    pub(crate) fn new(
        tokens: Vec<String>,
        types: Vec<i32>,
        merges: Vec<String>,
        eos: u32,
    ) -> Result<Self> {
        Self::new_with_pretokenizer(tokens, types, merges, eos, Pretokenizer::WholePiece)
    }

    pub(super) fn new_with_pretokenizer(
        tokens: Vec<String>,
        types: Vec<i32>,
        merges: Vec<String>,
        eos: u32,
        pretokenizer: Pretokenizer,
    ) -> Result<Self> {
        Ok(Self {
            kind: TokenizerKind::Bpe(BpeTokenizer::new(tokens, types, merges, eos, pretokenizer)?),
        })
    }

    fn new_spm(
        tokens: Vec<String>,
        types: Vec<i32>,
        scores: Vec<f32>,
        config: SpmConfig,
    ) -> Result<Self> {
        Ok(Self {
            kind: TokenizerKind::Spm(SpmTokenizer::new(tokens, types, scores, config)?),
        })
    }

    /// Encodes raw UTF-8 without a chat template or added BOS/EOS tokens.
    /// Control spellings are not recognized; literal user-defined pieces are.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.encode(text),
            TokenizerKind::Spm(spm) => spm.encode(text, true),
        }
    }

    /// Encodes a text fragment that immediately follows a control token in a
    /// structured prompt (suppressing SentencePiece's leading space prefix).
    #[allow(dead_code)] // Used by SentencePiece structured chat framing in Commit 4b-9.
    pub(crate) fn encode_after_special(&self, text: &str) -> Result<Vec<u32>> {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.encode(text),
            TokenizerKind::Spm(spm) => spm.encode(text, false),
        }
    }

    /// Decodes regular pieces, byte fallbacks, and literal user-defined text.
    /// Non-text tokens are skipped, and invalid UTF-8 is replaced.
    /// An ID outside the vocabulary is an error.
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let pieces = self.pieces();
        let mut bytes = Vec::new();
        for &id in tokens {
            let piece = pieces.get(id as usize).ok_or_else(|| {
                Error::Invalid(format!("tokenizer ID {id} is outside the vocabulary"))
            })?;
            if let Some(piece) = piece {
                bytes.extend_from_slice(piece);
            }
        }
        Ok(String::from_utf8(bytes)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
    }

    /// Returns the number of token IDs, including non-text tokens.
    pub fn vocab_size(&self) -> usize {
        self.pieces().len()
    }

    /// Loads a HuggingFace byte-BPE tokenizer from a checkpoint directory.
    pub fn from_hf_dir(dir: &std::path::Path) -> Result<Self> {
        hf::load_hf_tokenizer(dir)
    }

    pub(crate) fn token_bytes(&self, id: u32) -> Result<Option<&[u8]>> {
        self.pieces()
            .get(id as usize)
            .map(|piece| piece.as_deref())
            .ok_or_else(|| Error::Invalid(format!("tokenizer ID {id} is outside the vocabulary")))
    }

    pub(crate) fn control_id(&self, spelling: &str) -> Option<u32> {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.control_id(spelling),
            TokenizerKind::Spm(spm) => spm.control_id(spelling),
        }
    }

    pub(crate) fn user_defined_id(&self, spelling: &str) -> Option<u32> {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.user_defined_id(spelling),
            TokenizerKind::Spm(spm) => spm.user_defined_id(spelling),
        }
    }

    pub(crate) fn eos_id(&self) -> u32 {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.eos_id(),
            TokenizerKind::Spm(spm) => spm.eos_id(),
        }
    }

    #[allow(dead_code)] // Used by SentencePiece raw prompt framing and chat template.
    pub(crate) fn bos_id(&self) -> Option<u32> {
        match &self.kind {
            TokenizerKind::Bpe(_) => None,
            TokenizerKind::Spm(spm) => spm.bos_id(),
        }
    }

    #[allow(dead_code)] // Used by SentencePiece raw prompt framing.
    pub(crate) fn add_bos(&self) -> bool {
        match &self.kind {
            TokenizerKind::Bpe(_) => false,
            TokenizerKind::Spm(spm) => spm.add_bos(),
        }
    }

    pub(crate) fn end_of_text_id(&self) -> Option<u32> {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.end_of_text_id(),
            TokenizerKind::Spm(spm) => spm.end_of_text_id(),
        }
    }

    pub(crate) fn is_stop(&self, token: u32) -> bool {
        token == self.eos_id() || self.end_of_text_id() == Some(token)
    }

    fn pieces(&self) -> &[Option<Box<[u8]>>] {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.pieces(),
            TokenizerKind::Spm(spm) => spm.pieces(),
        }
    }
}

pub(super) fn control_decode_bytes(piece: &str) -> Option<Box<[u8]>> {
    // Chat/reasoning/tool delimiters are emitted in model output and parsed by
    // downstream chat/tool adapters (e.g. the sparse profile GGUF marks them CONTROL rather
    // than USER_DEFINED). Keep their UTF-8 bytes for decoding while keeping
    // them out of raw `user_pieces` encoding.
    if matches!(
        piece,
        "<think>"
            | "</think>"
            | "<tool_call>"
            | "</tool_call>"
            | "<tool_response>"
            | "</tool_response>"
            | "<|message_model|>"
            | "<|content_text|>"
            | "<|content_thinking|>"
            | "<|content_invoke_tool_json|>"
            | "<|content_invoke_tool_text|>"
            | "<|end_message|>"
    ) {
        Some(Box::from(piece.as_bytes()))
    } else {
        None
    }
}
