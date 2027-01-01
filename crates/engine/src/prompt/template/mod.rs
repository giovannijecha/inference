//! Verified text-only framing for supported chat templates (embedded, ChatML, Messages).
//!
//! Each adapter implements plain non-thinking generation framing and monotonic
//! turn framing so completed token IDs stay unchanged for KV reuse.

use crate::{Result, Tokenizer};

// The embedded template in the pinned embedded-1.7B Q8_0 GGUF is 12,129 UTF-8
// bytes. Exact recognition deliberately avoids executing arbitrary Jinja.
const TEMPLATE_BYTES: usize = 12_129;
const TEMPLATE_FNV64: u64 = 0x5745_6102_e323_105e;
const BOS: &str = "<|startoftext|>";
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Framing {
    Embedded,
    ChatMl,
    TextThinking,
    Messages,
}

pub(crate) enum ChatTemplate {
    Embedded(EmbeddedChat),
    ChatMl(ChatMlChat),
    Messages(MessagesChat),
}

pub(crate) struct MessagesChat {
    msg_system: u32,
    msg_user: u32,
    msg_model: u32,
    content_text: u32,
    end_message: u32,
    end_sampling: u32,
}

pub(crate) struct EmbeddedChat {
    bos: u32,
    im_start: u32,
    im_end: u32,
    think_start: u32,
    think_end: u32,
}

pub(crate) struct ChatMlChat {
    im_start: u32,
    im_end: u32,
    replay_strip_thinking: bool,
    literal_thinking: bool,
}

impl ChatTemplate {
    pub(crate) fn recognize_for(
        style: Framing,
        tokenizer: &Tokenizer,
        embedded: Option<&str>,
    ) -> Option<Self> {
        match style {
            Framing::Embedded => Self::recognize(tokenizer, embedded),
            Framing::ChatMl | Framing::TextThinking => {
                let chat = ChatMlChat {
                    im_start: tokenizer.control_id(IM_START)?,
                    im_end: tokenizer.control_id(IM_END)?,
                    replay_strip_thinking: false,
                    literal_thinking: style == Framing::TextThinking,
                };
                Some(Self::ChatMl(chat))
            }
            Framing::Messages => {
                let chat = MessagesChat {
                    msg_system: tokenizer.control_id("<|message_system|>")?,
                    msg_user: tokenizer.control_id("<|message_user|>")?,
                    msg_model: tokenizer.control_id("<|message_model|>")?,
                    content_text: tokenizer.control_id("<|content_text|>")?,
                    end_message: tokenizer.control_id("<|end_message|>")?,
                    end_sampling: tokenizer.control_id("<|content_model_end_sampling|>")?,
                };
                (tokenizer.eos_id() == chat.end_sampling).then_some(Self::Messages(chat))
            }
        }
    }

    pub(crate) fn literal_thinking(&self) -> bool {
        matches!(self, Self::ChatMl(chat) if chat.literal_thinking)
    }

    /// Recognizes one verified embedded template and its embedded token inventory.
    /// Missing or different templates leave raw tokenization available.
    pub(crate) fn recognize(tokenizer: &Tokenizer, embedded: Option<&str>) -> Option<Self> {
        let template = embedded?;
        if template.len() != TEMPLATE_BYTES || fnv64(template.as_bytes()) != TEMPLATE_FNV64 {
            return None;
        }
        let Self::Embedded(adapter) = Self::from_tokenizer(tokenizer)? else {
            unreachable!()
        };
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
        Some(Self::Embedded(adapter))
    }

    pub(crate) fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        let adapter = EmbeddedChat {
            bos: tokenizer.control_id(BOS)?,
            im_start: tokenizer.control_id(IM_START)?,
            im_end: tokenizer.control_id(IM_END)?,
            think_start: tokenizer.user_defined_id(THINK_START)?,
            think_end: tokenizer.user_defined_id(THINK_END)?,
        };
        (tokenizer.eos_id() == adapter.im_end).then_some(Self::Embedded(adapter))
    }

    /// Starts the transcript with BOS and an optional nonempty system frame.
    /// Whitespace-only system text remains literal, as in the pinned template.
    pub(crate) fn initial(&self, tokenizer: &Tokenizer, system: Option<&str>) -> Result<Vec<u32>> {
        match self {
            Self::Embedded(chat) => chat.initial(tokenizer, system),
            Self::ChatMl(chat) => chat.initial(tokenizer, system),
            Self::Messages(chat) => chat.initial(tokenizer, system),
        }
    }

    pub(crate) fn turn(&self, tokenizer: &Tokenizer, user: &str) -> Result<Vec<u32>> {
        match self {
            Self::Embedded(chat) => chat.turn(tokenizer, user),
            Self::ChatMl(chat) => chat.turn(tokenizer, user),
            Self::Messages(chat) => chat.turn(tokenizer, user),
        }
    }

    pub(crate) fn finish(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
        match self {
            Self::Embedded(chat) => chat.finish(tokenizer),
            Self::ChatMl(chat) => chat.finish(tokenizer),
            Self::Messages(chat) => chat.finish(),
        }
    }

    pub(crate) fn requires_replay(&self) -> bool {
        matches!(
            self,
            Self::ChatMl(ChatMlChat {
                replay_strip_thinking: true,
                ..
            })
        )
    }

    pub(crate) fn historical_assistant<'a>(&self, content: &'a str) -> &'a str {
        match self {
            Self::Embedded(_) => content,
            Self::ChatMl(_) => content
                .rsplit_once(THINK_END)
                .map_or(content, |(_, answer)| answer.trim_start_matches('\n')),
            Self::Messages(_) => content
                .rsplit_once("<|content_text|>")
                .map_or(content, |(_, answer)| answer)
                .trim_end_matches("<|end_message|>"),
        }
    }

    #[cfg(test)]
    pub(crate) fn synthetic_chatml_replay(tokenizer: &Tokenizer) -> Self {
        Self::ChatMl(ChatMlChat {
            im_start: tokenizer.control_id(IM_START).expect("test control"),
            im_end: tokenizer.control_id(IM_END).expect("test control"),
            replay_strip_thinking: true,
            literal_thinking: false,
        })
    }
}

impl EmbeddedChat {
    fn initial(&self, tokenizer: &Tokenizer, system: Option<&str>) -> Result<Vec<u32>> {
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
    fn turn(&self, tokenizer: &Tokenizer, user: &str) -> Result<Vec<u32>> {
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
    fn finish(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
        let mut ids = vec![self.im_end];
        ids.extend(tokenizer.encode("\n")?);
        Ok(ids)
    }
}

impl ChatMlChat {
    fn initial(&self, tokenizer: &Tokenizer, system: Option<&str>) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if let Some(text) = system {
            ids.push(self.im_start);
            ids.extend(tokenizer.encode_after_special(&format!("system\n{text}"))?);
            ids.push(self.im_end);
            ids.extend(tokenizer.encode_after_special("\n")?);
        }
        Ok(ids)
    }

    fn turn(&self, tokenizer: &Tokenizer, user: &str) -> Result<Vec<u32>> {
        let mut ids = vec![self.im_start];
        ids.extend(tokenizer.encode_after_special(&format!("user\n{user}"))?);
        ids.push(self.im_end);
        ids.extend(tokenizer.encode_after_special("\n")?);
        ids.push(self.im_start);
        ids.extend(tokenizer.encode_after_special("assistant\n")?);
        Ok(ids)
    }

    fn finish(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
        let mut ids = vec![self.im_end];
        ids.extend(tokenizer.encode_after_special("\n")?);
        Ok(ids)
    }
}

impl MessagesChat {
    fn initial(&self, tokenizer: &Tokenizer, system: Option<&str>) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if let Some(text) = system.filter(|s| !s.is_empty()) {
            ids.push(self.msg_system);
            ids.push(self.content_text);
            ids.extend(tokenizer.encode(text)?);
            ids.push(self.end_message);
        }
        ids.push(self.msg_system);
        ids.push(self.content_text);
        ids.extend(tokenizer.encode("Thinking effort level: 0")?);
        ids.push(self.end_message);
        Ok(ids)
    }

    fn turn(&self, tokenizer: &Tokenizer, user: &str) -> Result<Vec<u32>> {
        let mut ids = vec![self.msg_user, self.content_text];
        ids.extend(tokenizer.encode(user)?);
        ids.extend([self.end_message, self.msg_model, self.content_text]);
        Ok(ids)
    }

    fn finish(&self) -> Result<Vec<u32>> {
        Ok(vec![self.end_message, self.end_sampling])
    }
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests;
