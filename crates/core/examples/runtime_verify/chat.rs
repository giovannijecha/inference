use std::{path::Path, time::Instant};

use inference_core::{
    Error, Generation, GenerationEvent, GenerationOptions, Model, SamplingOptions, StopReason,
    StreamEvent, Tokenizer,
};

use super::{Profile, VerifyResult, milliseconds, require};

const BOS: u32 = 124_894;
const START: u32 = 124_899;
const END: u32 = 124_900;
const THINK: u32 = 124_901;
const END_THINK: u32 = 124_902;
const END_OF_TEXT: u32 = 124_895;

fn initial(tokenizer: &Tokenizer, system: &str) -> VerifyResult<Vec<u32>> {
    let mut ids = vec![BOS];
    if !system.is_empty() {
        ids.push(START);
        ids.extend(tokenizer.encode(&format!("system\n{system}"))?);
        ids.push(END);
        ids.extend(tokenizer.encode("\n")?);
    }
    Ok(ids)
}

pub(super) fn turn(tokenizer: &Tokenizer, user: &str) -> VerifyResult<Vec<u32>> {
    let mut ids = vec![START];
    ids.extend(tokenizer.encode(&format!("user\n{user}"))?);
    ids.push(END);
    ids.extend(tokenizer.encode("\n")?);
    ids.push(START);
    ids.extend(tokenizer.encode("assistant\n")?);
    ids.extend([THINK, END_THINK]);
    Ok(ids)
}

pub(super) fn closing(tokenizer: &Tokenizer) -> VerifyResult<Vec<u32>> {
    let mut ids = vec![END];
    ids.extend(tokenizer.encode("\n")?);
    Ok(ids)
}

#[derive(Default)]
pub(super) struct Events {
    prefill_start: Option<Instant>,
    prefill_end: Option<Instant>,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    ids: Vec<u32>,
    text: String,
}

impl Events {
    pub(super) fn observe(&mut self, event: StreamEvent<'_>) -> inference_core::Result<()> {
        match event {
            StreamEvent::Generation(GenerationEvent::PrefillStarted) => {
                self.prefill_start = Some(Instant::now());
            }
            StreamEvent::Generation(GenerationEvent::PrefillFinished) => {
                self.prefill_end = Some(Instant::now());
            }
            StreamEvent::Generation(GenerationEvent::Token(id)) => {
                let now = Instant::now();
                self.first_token.get_or_insert(now);
                self.last_token = Some(now);
                self.ids.push(id);
            }
            StreamEvent::Text(chunk) => self.text.push_str(chunk),
        }
        Ok(())
    }

    pub(super) fn report(&self, end: Instant) -> VerifyResult<()> {
        let start = self.prefill_start.ok_or("missing prefill start")?;
        let prefill = self.prefill_end.ok_or("missing prefill end")?;
        let ttft = self
            .first_token
            .map(|time| format!("{:.1}", milliseconds(time - start)))
            .unwrap_or_else(|| "EOS-before-token".into());
        let decode_ms = self
            .first_token
            .zip(self.last_token)
            .map(|(first, last)| milliseconds(last - first))
            .unwrap_or(0.0);
        let decode_tps = self
            .first_token
            .zip(self.last_token)
            .and_then(|(first, last)| {
                let seconds = (last - first).as_secs_f64();
                (self.ids.len() > 1 && seconds > 0.0)
                    .then(|| format!("{:.1}", (self.ids.len() - 1) as f64 / seconds))
            })
            .unwrap_or_else(|| "n/a".into());
        let post_last_ms = milliseconds(end - self.last_token.unwrap_or(prefill));
        println!(
            "  prefill_ms={:.1} ttft_ms={} decode_ms={decode_ms:.1} decode_tps={decode_tps} post_last_ms={post_last_ms:.1} observed_ms={:.1}",
            milliseconds(prefill - start),
            ttft,
            milliseconds(end - start),
        );
        Ok(())
    }
}

pub(super) fn options(max_new_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        max_new_tokens,
        ..Default::default()
    }
}

pub(super) fn run(path: &Path, profile: Profile) -> VerifyResult<()> {
    let load_start = Instant::now();
    let model = Model::load_on(path, profile.device)?;
    println!(
        "profile={} load_ms={:.1}",
        profile.name,
        milliseconds(load_start.elapsed())
    );
    require(
        model.supports_chat(),
        "checkpoint has no recognized text chat template",
    )?;
    require(
        model.tokenizer().vocab_size() == 128_000,
        "expected pinned 128000-token LFM3 vocabulary",
    )?;
    require(
        model.context_limit() >= 512,
        "checkpoint cannot run 512-token chat verification",
    )?;
    let tokenizer = model.tokenizer();
    let context = 512;
    let system = "Answer briefly in the requested language.";
    let mut conversation = model.conversation(context, Some(system))?;
    let prefix = initial(tokenizer, system)?;
    let close = closing(tokenizer)?;
    let mut observed_unicode = false;

    for (number, (user, policy)) in [
        (
            "Repeat exactly, with no explanation: città 東京 🌍",
            options(24),
        ),
        (
            "日本語で短く挨拶してください。",
            GenerationOptions {
                max_new_tokens: 12,
                sampling: SamplingOptions {
                    temperature: 0.7,
                    top_k: 32,
                    top_p: 0.9,
                    seed: 41,
                },
            },
        ),
        ("Write a long numbered list from one to ten.", options(1)),
    ]
    .into_iter()
    .enumerate()
    {
        let before = conversation.history().to_vec();
        let suffix = turn(tokenizer, user)?;
        let expected_input = suffix.len() + if before.is_empty() { prefix.len() } else { 0 };
        let mut events = Events::default();
        let cached_start = Instant::now();
        let result = conversation.reply(user, policy, |event| events.observe(event))?;
        let end = Instant::now();
        require(
            result.input_tokens == expected_input,
            format!("turn {} did not prefill only the suffix", number + 1),
        )?;
        require(
            result.tokens == events.ids,
            "stream token IDs differ from result",
        )?;
        require(
            result.text == events.text,
            "stream text differs from result",
        )?;
        require(
            result.text == tokenizer.decode(&result.tokens)?,
            "stream text differs from raw decode",
        )?;
        require(
            result
                .tokens
                .iter()
                .all(|&id| id != END && id != END_OF_TEXT),
            "stop ID escaped into response",
        )?;
        observed_unicode |= !result.text.is_ascii();

        let mut expected = before.clone();
        if before.is_empty() {
            expected.extend_from_slice(&prefix);
        }
        expected.extend_from_slice(&suffix);
        expected.extend_from_slice(&result.tokens);
        expected.extend_from_slice(&close);
        require(
            conversation.history() == expected,
            "committed token history differs from pinned framing",
        )?;
        require(
            conversation.position() == expected.len(),
            "conversation position differs from committed history",
        )?;
        require(
            conversation.remaining() + conversation.position() == conversation.capacity(),
            "conversation accounting differs",
        )?;
        if number == 2 {
            require(
                result.stop_reason == StopReason::TokenLimit,
                "one-token turn did not exercise token-limit closing",
            )?;
        }

        if number < 2 {
            let mut replay_prompt = before;
            if replay_prompt.is_empty() {
                replay_prompt.extend_from_slice(&prefix);
            }
            replay_prompt.extend_from_slice(&suffix);
            let mut fresh_events = Events::default();
            let fresh_start = Instant::now();
            let fresh = model.generate_ids_with(&replay_prompt, policy, context, |event| {
                fresh_events
                    .observe(StreamEvent::Generation(event))
                    .expect("timing observer cannot fail");
            })?;
            let fresh_end = Instant::now();
            equal_generation(&result, &fresh)?;
            require(
                fresh.input_tokens == replay_prompt.len(),
                "fresh replay input count differs",
            )?;
            require(
                fresh_events.ids == fresh.tokens,
                "fresh replay notifications differ",
            )?;
            println!(
                "  cached_input={} cached_request_ms={:.1} fresh_input={} fresh_request_ms={:.1}",
                result.input_tokens,
                milliseconds(end - cached_start),
                fresh.input_tokens,
                milliseconds(fresh_end - fresh_start),
            );
            println!("  fresh phases:");
            fresh_events.report(fresh_end)?;
            if number == 1 {
                let repeat = model.generate_ids_with(&replay_prompt, policy, context, |_| {})?;
                equal_generation(&fresh, &repeat)?;
            }
        }
        println!(
            "turn={} input={} output={} stop={:?} text={:?}",
            number + 1,
            result.input_tokens,
            result.tokens.len(),
            result.stop_reason,
            result.text,
        );
        println!("  cached phases:");
        events.report(end)?;
    }
    println!("unicode_output_observed={observed_unicode}");
    verify_rejections(&model, &mut conversation)?;
    require(
        observed_unicode,
        "no non-ASCII output was generated; Unicode streaming was not exercised",
    )?;
    if let Some(memory) = model.device_memory()? {
        println!(
            "device_memory allocated={} peak={} free={} total={}",
            memory.allocated, memory.peak_allocated, memory.free, memory.total
        );
    }
    Ok(())
}

pub(super) fn equal_generation(left: &Generation, right: &Generation) -> VerifyResult<()> {
    require(
        left.tokens == right.tokens
            && left.text == right.text
            && left.stop_reason == right.stop_reason,
        "cached and fresh continuation differ",
    )
}

fn verify_rejections(
    model: &Model,
    conversation: &mut inference_core::Conversation<'_>,
) -> VerifyResult<()> {
    let history = conversation.history().to_vec();
    let position = conversation.position();
    let mut budget_callbacks = 0;
    let capacity = conversation.capacity();
    require(
        conversation
            .reply("over budget", options(capacity), |_| {
                budget_callbacks += 1;
                Ok(())
            })
            .is_err(),
        "over-budget reply was accepted",
    )?;
    require(
        budget_callbacks == 0,
        "over-budget reply called the observer",
    )?;
    require(
        conversation.history() == history && conversation.position() == position,
        "over-budget reply changed state",
    )?;
    let invalid = GenerationOptions {
        max_new_tokens: 1,
        sampling: SamplingOptions {
            top_p: 0.0,
            ..Default::default()
        },
    };
    let mut invalid_callbacks = 0;
    require(
        conversation
            .reply("invalid options", invalid, |_| {
                invalid_callbacks += 1;
                Ok(())
            })
            .is_err(),
        "invalid sampling was accepted",
    )?;
    require(
        invalid_callbacks == 0,
        "invalid sampling called the observer",
    )?;
    require(
        conversation.history() == history && conversation.position() == position,
        "invalid sampling changed state",
    )?;
    let mut prefill_finished = false;
    let mut failed_on_token = false;
    let failed = conversation.reply(
        "Count from one to ten, starting with 1.",
        options(8),
        |event| {
            match event {
                StreamEvent::Generation(GenerationEvent::PrefillFinished) => {
                    prefill_finished = true
                }
                StreamEvent::Generation(GenerationEvent::Token(_)) => {
                    failed_on_token = true;
                    return Err(Error::Invalid(
                        "injected observer failure after prefill".into(),
                    ));
                }
                _ => {}
            }
            Ok(())
        },
    );
    require(failed.is_err(), "observer failure was ignored")?;
    require(
        prefill_finished && failed_on_token,
        "observer failure did not occur on a generated token after prefill",
    )?;
    require(
        conversation.history() == history,
        "observer failure committed history",
    )?;
    require(
        conversation
            .reply("should fail", options(1), |_| Ok(()))
            .is_err(),
        "poisoned conversation remained usable",
    )?;
    conversation.reset()?;
    require(
        conversation.history().is_empty() && conversation.position() == 0,
        "reset did not clear history",
    )?;
    let reset_prompt = "Reply with one word.";
    let reset_options = options(1);
    let after_reset = conversation.reply(reset_prompt, reset_options, |_| Ok(()))?;
    require(
        after_reset.input_tokens > 0 && !conversation.history().is_empty(),
        "reset did not restore a live conversation",
    )?;
    let mut fresh_prompt = initial(
        model.tokenizer(),
        "Answer briefly in the requested language.",
    )?;
    fresh_prompt.extend(turn(model.tokenizer(), reset_prompt)?);
    let fresh = model.generate_ids_with(
        &fresh_prompt,
        reset_options,
        conversation.capacity(),
        |_| {},
    )?;
    equal_generation(&after_reset, &fresh)?;
    // Verify that a separate raw request still works after a chat observer error.
    let raw = model.generate_ids_with(&[BOS], options(1), 16, |_| {})?;
    require(
        raw.input_tokens == 1,
        "raw generation was affected by chat failure",
    )?;
    println!("rejections=passed observer_reset=passed raw_after_failure=passed");
    Ok(())
}
