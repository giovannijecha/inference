//! Incremental, text-only framing for the pinned LFM3 chat template.
//!
//! The embedded Jinja rewrites earlier assistant messages by default. This
//! adapter implements its plain non-thinking generation prefix and monotonic
//! turn framing so completed token IDs stay unchanged for KV reuse. Thinking,
//! tools, multimodal content, and Jinja replay of historical messages are
//! outside this supported subset.

use crate::{Result, Tokenizer};

// The embedded template in the pinned LFM3-1.7B Q8_0 GGUF is 12,129 UTF-8
// bytes. Exact recognition deliberately avoids executing arbitrary Jinja.
const TEMPLATE_BYTES: usize = 12_129;
const TEMPLATE_FNV64: u64 = 0x5745_6102_e323_105e;
const BOS: &str = "<|startoftext|>";
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

pub(crate) struct ChatTemplate {
    bos: u32,
    im_start: u32,
    im_end: u32,
    think_start: u32,
    think_end: u32,
}

impl ChatTemplate {
    /// Recognizes one verified embedded template and its LFM3 token inventory.
    /// Missing or different templates leave raw tokenization available.
    pub(crate) fn recognize(tokenizer: &Tokenizer, embedded: Option<&str>) -> Option<Self> {
        let template = embedded?;
        if template.len() != TEMPLATE_BYTES || fnv64(template.as_bytes()) != TEMPLATE_FNV64 {
            return None;
        }
        let adapter = Self::from_tokenizer(tokenizer)?;
        // These IDs identify the pinned vocabulary, not merely the spellings.
        if (
            adapter.bos,
            adapter.im_start,
            adapter.im_end,
            adapter.think_start,
            adapter.think_end,
        ) != (124_894, 124_899, 124_900, 124_901, 124_902)
        {
            return None;
        }
        Some(adapter)
    }

    pub(crate) fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        let adapter = Self {
            bos: tokenizer.control_id(BOS)?,
            im_start: tokenizer.control_id(IM_START)?,
            im_end: tokenizer.control_id(IM_END)?,
            think_start: tokenizer.user_defined_id(THINK_START)?,
            think_end: tokenizer.user_defined_id(THINK_END)?,
        };
        (tokenizer.eos_id() == adapter.im_end).then_some(adapter)
    }

    /// Starts the transcript with BOS and an optional nonempty system frame.
    /// Whitespace-only system text remains literal, as in the pinned template.
    pub(crate) fn initial(&self, tokenizer: &Tokenizer, system: Option<&str>) -> Result<Vec<u32>> {
        let mut ids = vec![self.bos];
        if let Some(text) = system.filter(|text| !text.is_empty()) {
            ids.push(self.im_start);
            ids.extend(tokenizer.encode(&format!("system\n{text}"))?);
            ids.push(self.im_end);
            ids.extend(tokenizer.encode("\n")?);
        }
        Ok(ids)
    }

    /// Appends a user frame and the assistant prefix in plain non-thinking mode.
    /// Raw content is encoded separately from role controls; control spellings
    /// inside it cannot become role delimiters.
    pub(crate) fn turn(&self, tokenizer: &Tokenizer, user: &str) -> Result<Vec<u32>> {
        let mut ids = vec![self.im_start];
        ids.extend(tokenizer.encode(&format!("user\n{user}"))?);
        ids.push(self.im_end);
        ids.extend(tokenizer.encode("\n")?);
        ids.push(self.im_start);
        ids.extend(tokenizer.encode("assistant\n")?);
        ids.extend([self.think_start, self.think_end]);
        Ok(ids)
    }

    /// Closes an assistant response after its exact generated content IDs.
    /// The caller excludes the generated stop ID and retains all content IDs.
    pub(crate) fn finish(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
        let mut ids = vec![self.im_end];
        ids.extend(tokenizer.encode("\n")?);
        Ok(ids)
    }
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests;
