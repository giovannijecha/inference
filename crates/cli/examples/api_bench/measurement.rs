use std::{
    error::Error,
    time::{Duration, Instant},
};

use inference_core::{
    Conversation, GenerationEvent, GenerationOptions, Model, StopReason, StreamEvent,
};

use super::{args::Mode, client::ApiResult};

pub struct Sample {
    pub text: String,
    pub ids: Option<Vec<u32>>,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub cached_tokens: usize,
    pub terminal: String,
    pub ttft: Duration,
    pub elapsed: Duration,
    pub first_visible: Option<Duration>,
    pub last_visible: Option<Duration>,
    pub visible_chunks: usize,
}

impl Sample {
    pub fn decode_interval(&self) -> Option<Duration> {
        if self.output_tokens < 2 || self.visible_chunks < 2 {
            return None;
        }
        self.last_visible?.checked_sub(self.first_visible?)
    }

    pub fn decode_rate(&self) -> Option<f64> {
        let seconds = self.decode_interval()?.as_secs_f64();
        if seconds > 0.0 {
            Some((self.output_tokens - 1) as f64 / seconds)
        } else {
            None
        }
    }
}

pub fn direct<'a>(
    model: &'a Model,
    existing: Option<&mut Conversation<'a>>,
    user: &str,
    options: GenerationOptions,
    context: usize,
) -> Result<Sample, Box<dyn Error>> {
    let start = Instant::now();
    let mut created = None;
    let conversation = match existing {
        Some(conversation) => conversation,
        None => created.insert(model.conversation(context, None)?),
    };
    let cached = conversation.position();
    let mut first = None;
    let mut last = None;
    let mut visible_chunks = 0;
    let mut text = String::new();
    let generation = conversation.reply(user, options, |event| {
        match event {
            StreamEvent::Text(chunk) if !chunk.is_empty() => {
                let at = start.elapsed();
                first.get_or_insert(at);
                last = Some(at);
                visible_chunks += 1;
                text.push_str(chunk);
            }
            StreamEvent::Generation(GenerationEvent::Token(_)) => (),
            _ => (),
        }
        Ok(())
    })?;
    let elapsed = start.elapsed();
    if text != generation.text {
        return Err("direct text chunks differ from final generation".into());
    }
    let ttft = first.ok_or("direct generation produced no visible UTF-8 chunk")?;
    Ok(Sample {
        text,
        output_tokens: generation.tokens.len(),
        ids: Some(generation.tokens),
        input_tokens: generation.input_tokens,
        cached_tokens: cached,
        terminal: match generation.stop_reason {
            StopReason::EndOfSequence => "end_of_sequence",
            StopReason::TokenLimit => "token_limit",
        }
        .into(),
        ttft,
        elapsed,
        first_visible: first,
        last_visible: last,
        visible_chunks,
    })
}

pub fn compare(mode: Mode, direct: &Sample, api: &ApiResult) -> Result<(), Box<dyn Error>> {
    let remote = &api.sample;
    if remote.text != direct.text
        || remote.input_tokens != direct.input_tokens
        || remote.output_tokens != direct.output_tokens
        || remote.cached_tokens != direct.cached_tokens
        || remote.terminal != direct.terminal
    {
        return Err(format!(
            "direct/API mismatch: text={} input={}/{} output={}/{} cached={}/{} terminal={}/{}",
            remote.text == direct.text,
            direct.input_tokens,
            remote.input_tokens,
            direct.output_tokens,
            remote.output_tokens,
            direct.cached_tokens,
            remote.cached_tokens,
            direct.terminal,
            remote.terminal
        )
        .into());
    }
    if mode != Mode::Responses && direct.ids != remote.ids {
        return Err("native session token IDs differ from direct generation".into());
    }
    Ok(())
}

/// Stable FNV-1a, for result labels rather than identity or security.
pub fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}
