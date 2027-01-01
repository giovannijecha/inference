//! Verified chat framing by checkpoint architecture.
use crate::prompt::template::Framing;

pub(crate) fn framing(id: &str) -> Option<Framing> {
    match id {
        "lfm3" => Some(Framing::Embedded),
        "nanbeige" => Some(Framing::TextThinking),
        "qwen4exp" => Some(Framing::ChatMl),
        "inkling2_loop" => Some(Framing::Messages),
        _ => None,
    }
}
