//! Populated conversation, cached-vs-fresh replay and the closing-frame limit.

use std::{path::Path, time::Instant};

use inference_core::{Model, StreamEvent, Tokenizer};

use super::{
    Profile, VerifyResult,
    chat::{Events, closing, equal_generation, options, turn},
    milliseconds, require,
};

const CONTEXT: usize = 4096;

fn filling_message(tokenizer: &Tokenizer, target: usize) -> VerifyResult<String> {
    let message =
        |count: usize| format!("Additional notes:{}\nReply only OK.", " note".repeat(count));
    let base = turn(tokenizer, &message(0))?.len();
    let estimate = target
        .checked_sub(base)
        .ok_or("insufficient space for the final user frame")?;
    for count in estimate.saturating_sub(16)..=estimate + 16 {
        let text = message(count);
        if turn(tokenizer, &text)?.len() == target {
            return Ok(text);
        }
    }
    Err("could not construct an exact final-turn input budget".into())
}

pub(super) fn run(path: &Path, profile: Profile) -> VerifyResult<()> {
    let model = Model::load_on(path, profile.device)?;
    require(
        model.context_limit() == CONTEXT,
        "expected verified 4096-token model",
    )?;
    let tokenizer = model.tokenizer();
    let mut conversation = model.conversation(CONTEXT, Some("Answer briefly."))?;
    let mut first =
        String::from("The project codeword is plum. The following notes are unrelated.\n");
    for index in 0..100 {
        first.push_str(&format!(
            "Note {index}: an archive contains maps, letters and records.\n"
        ));
    }
    first.push_str("Remember the codeword. Reply only OK.");
    let result = conversation.reply(&first, options(12), |_| Ok(()))?;
    require(
        conversation.position() > 1024 && conversation.position() < 3072,
        "first turn did not populate a long prefix",
    )?;
    println!(
        "profile={} first_turn_position={} reply={:?}",
        profile.name,
        conversation.position(),
        result.text
    );

    let user = "What is the project codeword? Reply with one word.";
    let suffix = turn(tokenizer, user)?;
    let mut replay = conversation.history().to_vec();
    replay.extend_from_slice(&suffix);
    let mut cached_events = Events::default();
    let start = Instant::now();
    let cached = conversation.reply(user, options(12), |event| cached_events.observe(event))?;
    let cached_end = Instant::now();
    let mut fresh_events = Events::default();
    let fresh_start = Instant::now();
    let fresh = model.generate_ids_with(&replay, options(12), CONTEXT, |event| {
        fresh_events
            .observe(StreamEvent::Generation(event))
            .expect("infallible observer");
    })?;
    let fresh_end = Instant::now();
    equal_generation(&cached, &fresh)?;
    require(
        cached.input_tokens == suffix.len() && fresh.input_tokens == replay.len(),
        "cached input accounting differs",
    )?;
    println!(
        "cached_input={} fresh_input={} cached_request_ms={:.1} fresh_request_ms={:.1} reply={:?}",
        cached.input_tokens,
        fresh.input_tokens,
        milliseconds(cached_end - start),
        milliseconds(fresh_end - fresh_start),
        cached.text
    );
    println!("  cached phases:");
    cached_events.report(cached_end)?;
    println!("  fresh phases:");
    fresh_events.report(fresh_end)?;

    // Reserve the exact closing frame and one output ID. The turn reaches
    // capacity if one ID is emitted, or one slot short if EOS is immediate.
    let close = closing(tokenizer)?;
    let input_budget = conversation
        .remaining()
        .checked_sub(close.len() + 1)
        .ok_or("no final-turn capacity")?;
    let user = filling_message(tokenizer, input_budget)?;
    let result = conversation.reply(&user, options(1), |_| Ok(()))?;
    require(
        result.input_tokens == input_budget && conversation.remaining() <= 1,
        "final turn did not fill the reserved context",
    )?;
    let history = conversation.history().to_vec();
    let mut events = 0;
    require(
        conversation
            .reply("Next", options(1), |_| {
                events += 1;
                Ok(())
            })
            .is_err()
            && events == 0
            && conversation.history() == history,
        "full context rejection changed the conversation",
    )?;
    println!(
        "final_position={} remaining={} output={} full_context_rejection=passed",
        conversation.position(),
        conversation.remaining(),
        result.tokens.len()
    );
    if let Some(memory) = model.device_memory()? {
        println!(
            "device_memory allocated={} peak={} free={} total={}",
            memory.allocated, memory.peak_allocated, memory.free, memory.total
        );
    }
    conversation.reset()?;
    require(
        conversation.position() == 0 && conversation.remaining() == CONTEXT,
        "reset failed after full context",
    )?;
    Ok(())
}
