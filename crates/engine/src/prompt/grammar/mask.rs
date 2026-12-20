//! Vocabulary token bitmask engine over `GrammarState` with first-byte
//! indexing and O(1) plain-string fast path.

use super::{schema::CompiledSchema, state::GrammarState};
use crate::{Error, Result, Tokenizer};

/// Stateful per-request constrained decoding engine that masks disallowed
/// vocabulary tokens before sampling.
pub struct JsonConstraint {
    schema: CompiledSchema,
    state: GrammarState,
    by_first_byte: Vec<Vec<u32>>,
    plain_string_safe: Vec<bool>,
    vocab_size: usize,
    eos_id: u32,
    end_of_text: Option<u32>,
}

impl JsonConstraint {
    /// Builds a token-masking constraint from a compiled schema and tokenizer.
    pub fn new(schema: CompiledSchema, tokenizer: &Tokenizer) -> Result<Self> {
        let vocab_size = tokenizer.vocab_size();
        let mut by_first_byte = vec![Vec::new(); 256];
        let mut plain_string_safe = vec![false; vocab_size];

        for (id, safe) in plain_string_safe.iter_mut().enumerate() {
            let token_id = id as u32;
            if let Ok(Some(bytes)) = tokenizer.token_bytes(token_id)
                && let Some(&first) = bytes.first()
            {
                by_first_byte[usize::from(first)].push(token_id);
                *safe = bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\');
            }
        }
        let state = GrammarState::new(&schema);
        Ok(Self {
            schema,
            state,
            by_first_byte,
            plain_string_safe,
            vocab_size,
            eos_id: tokenizer.eos_id(),
            end_of_text: tokenizer.end_of_text_id(),
        })
    }

    /// True if the prefix emitted so far is a complete JSON document satisfying
    /// the schema.
    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    /// Sets disallowed token logits to `-inf` in-place. Returns an error if
    /// zero tokens are permitted (unsatisfiable grammar state).
    pub fn apply_mask(&self, logits: &mut [f32], tokenizer: &Tokenizer) -> Result<()> {
        if logits.len() != self.vocab_size {
            return Err(Error::invalid(
                "logit length does not match constraint vocab",
            ));
        }
        let mut allowed = vec![false; self.vocab_size];
        let mut any_allowed = false;

        if self.state.is_complete() {
            allowed[self.eos_id as usize] = true;
            any_allowed = true;
            if let Some(eot) = self.end_of_text {
                allowed[eot as usize] = true;
            }
        }

        let fast_string = self.state.is_unconstrained_string();
        if fast_string {
            for (id, &safe) in self.plain_string_safe.iter().enumerate() {
                if safe {
                    allowed[id] = true;
                    any_allowed = true;
                }
            }
        }

        for b in 0u16..256 {
            let byte = b as u8;
            let mut next_state = self.state.clone();
            if !next_state.advance_byte(&self.schema, byte) {
                continue;
            }
            for &token_id in &self.by_first_byte[b as usize] {
                if fast_string && self.plain_string_safe[token_id as usize] {
                    continue;
                }
                let Ok(Some(bytes)) = tokenizer.token_bytes(token_id) else {
                    continue;
                };
                if bytes.len() == 1 {
                    allowed[token_id as usize] = true;
                    any_allowed = true;
                    continue;
                }
                let mut probe = next_state.clone();
                if probe.advance_bytes(&self.schema, &bytes[1..]) {
                    allowed[token_id as usize] = true;
                    any_allowed = true;
                }
            }
        }

        if !any_allowed {
            return Err(Error::invalid(
                "constrained decoding reached a state with zero allowed tokens",
            ));
        }

        for (score, &ok) in logits.iter_mut().zip(&allowed) {
            if !ok {
                *score = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    /// Advances the constraint state by one emitted token. Stop tokens leave
    /// the state unchanged (valid only when `is_complete()`).
    pub fn advance_token(&mut self, token: u32, tokenizer: &Tokenizer) -> Result<()> {
        if tokenizer.is_stop(token) {
            if !self.state.is_complete() {
                return Err(Error::invalid(
                    "stop token emitted before JSON schema was complete",
                ));
            }
            return Ok(());
        }
        let Some(bytes) = tokenizer.token_bytes(token)? else {
            return Err(Error::invalid(
                "non-text token emitted under JSON constraint",
            ));
        };
        if !self.state.advance_bytes(&self.schema, bytes) {
            return Err(Error::invalid(format!(
                "token {token} violated JSON schema constraint"
            )));
        }
        Ok(())
    }
}
