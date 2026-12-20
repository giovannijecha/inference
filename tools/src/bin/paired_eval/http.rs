#[path = "http/wire.rs"]
mod wire;
use wire::post;

use std::{
    fs,
    path::Path,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use inference_engine::json::{self, Value};
use inference_tools::bench::{BenchError, Result};

use super::{
    Lane,
    manifest::{Cache, Wire, Work, prefix_len},
};

pub fn prime(work: &Work) -> Result<()> {
    if work.cache != Cache::Restored {
        return Err(invalid("prime requires restored mode"));
    }
    for (index, prompt) in work.prompts.iter().enumerate() {
        let prefix = &prompt[..prefix_len(prompt)];
        let body = completion_body(prefix, 0, index, false, false);
        let response = post(work.endpoint, "/completion", &body, false)?;
        let value = parse(&response.body)?;
        if value.get("truncated").and_then(Value::as_bool) != Some(false) {
            return Err(invalid(format!(
                "reference prefix truncated in slot {index}"
            )));
        }
        let path = format!("/slots/{index}?action=save");
        let name = slot_name(work, index);
        let response = post(
            work.endpoint,
            &path,
            &format!("{{\"filename\":{}}}", json::quote(&name)),
            false,
        )?;
        let value = parse(&response.body)?;
        let saved = value
            .get("n_saved")
            .and_then(Value::as_usize)
            .ok_or_else(|| invalid("slot save omitted n_saved"))?;
        if saved < prefix.len() {
            return Err(invalid(format!("slot {index} saved only {saved} tokens")));
        }
    }
    Ok(())
}

pub fn arm(work: &Work, output: &Path) -> Result<(Vec<Lane>, Duration, u128, u128)> {
    let started = Instant::now();
    let mut count = 0;
    while count < work.warmups || started.elapsed().as_millis() < work.warmup_ms as u128 {
        count += 1;
        if work.cache == Cache::Restored {
            restore_slots(work)?;
        }
        burst(work, None)?;
    }
    println!(
        "reference warmups={count} elapsed_ms={}",
        started.elapsed().as_millis()
    );
    if work.cache == Cache::Restored {
        restore_slots(work)?;
    }
    let start_epoch = epoch_ms()?;
    let started = Instant::now();
    let lanes = burst(work, Some(output))?;
    let elapsed = started.elapsed();
    let end_epoch = epoch_ms()?;
    if elapsed < Duration::from_millis(work.min_burst_ms as u64) {
        return Err(invalid(format!(
            "measured burst {:.3}s is below sealed {} ms minimum",
            elapsed.as_secs_f64(),
            work.min_burst_ms
        )));
    }
    Ok((lanes, elapsed, start_epoch, end_epoch))
}

fn restore_slots(work: &Work) -> Result<()> {
    for (index, prompt) in work.prompts.iter().enumerate() {
        let path = format!("/slots/{index}?action=restore");
        let body = format!("{{\"filename\":{}}}", json::quote(&slot_name(work, index)));
        let response = post(work.endpoint, &path, &body, false)?;
        let value = parse(&response.body)?;
        let restored = value
            .get("n_restored")
            .and_then(Value::as_usize)
            .ok_or_else(|| invalid("slot restore omitted n_restored"))?;
        if restored < prefix_len(prompt) {
            return Err(invalid(format!(
                "slot {index} restored only {restored} tokens"
            )));
        }
    }
    Ok(())
}

fn burst(work: &Work, output: Option<&Path>) -> Result<Vec<Lane>> {
    let lanes = std::thread::scope(|scope| {
        let handles: Vec<_> = work
            .prompts
            .iter()
            .enumerate()
            .map(|(index, prompt)| scope.spawn(move || one(work, output, index, prompt)))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().map_err(|_| invalid("HTTP lane panicked"))?)
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(lanes)
}

fn one(work: &Work, output: Option<&Path>, index: usize, prompt: &[u32]) -> Result<Lane> {
    let streaming = work.wire == Wire::Stream;
    let body = completion_body(
        prompt,
        work.output_tokens,
        index,
        work.cache == Cache::Restored,
        streaming,
    );
    let response = post(work.endpoint, "/completion", &body, streaming)?;
    if let Some(output) = output {
        fs::write(output.join(format!("lane-{index}.http")), &response.body)?;
    }
    let value = parse(if streaming {
        &response.final_json
    } else {
        &response.body
    })?;
    let ids = if streaming {
        response.ids
    } else {
        value
            .get("tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("aggregate response omitted token IDs"))?
            .iter()
            .map(|token| {
                token
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| invalid("invalid aggregate token ID"))
            })
            .collect::<Result<Vec<_>>>()?
    };
    let stop = value
        .get("stop_type")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("reference omitted stop_type"))?;
    let truncated = value
        .get("truncated")
        .and_then(Value::as_bool)
        .ok_or_else(|| invalid("reference omitted truncated"))?;
    // tokens_cached measures final slot occupancy, including generated IDs.
    let timing = value
        .get("timings")
        .ok_or_else(|| invalid("reference omitted timings"))?;
    let cached = timing
        .get("cache_n")
        .and_then(Value::as_usize)
        .ok_or_else(|| invalid("reference omitted timings.cache_n"))?;
    let computed = timing
        .get("prompt_n")
        .and_then(Value::as_usize)
        .ok_or_else(|| invalid("reference omitted timings.prompt_n"))?;
    if cached.checked_add(computed) != Some(prompt.len())
        || (work.cache == Cache::Cold && cached != 0)
    {
        return Err(invalid(format!(
            "reference lane {index}: {cached} cached + {computed} evaluated, expected {}",
            prompt.len()
        )));
    }
    let evaluated = value
        .get("tokens_evaluated")
        .and_then(Value::as_usize)
        .ok_or_else(|| invalid("reference omitted tokens_evaluated"))?;
    if stop != "limit"
        || truncated
        || ids.len() != work.output_tokens
        || (evaluated != prompt.len() && evaluated.checked_add(cached) != Some(prompt.len()))
    {
        return Err(invalid(format!(
            "reference lane {index} stopped early, truncated, or reported invalid usage"
        )));
    }
    if work.cache == Cache::Restored && cached < prefix_len(prompt) {
        return Err(invalid(format!(
            "reference lane {index} did not reuse restored slot"
        )));
    }

    if let Some(output) = output {
        fs::write(
            output.join(format!("lane-{index}.ids")),
            ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
        )?;
    }
    let first = if streaming {
        response
            .first
            .ok_or_else(|| invalid("reference omitted first token event"))?
    } else {
        Duration::ZERO
    };
    let last = if streaming {
        response
            .last
            .ok_or_else(|| invalid("reference omitted last token event"))?
    } else {
        Duration::ZERO
    };
    let prefill = value
        .get("timings")
        .and_then(|v| v.get("prompt_ms"))
        .and_then(Value::as_f64)
        .map(|ms| Duration::from_secs_f64(ms / 1000.0))
        .unwrap_or(first);
    Ok(Lane {
        ids,
        token_times: response.token_times,
        prompt_tokens: prompt.len(),
        cached_tokens: cached,
        prefill,
        first,
        decode: last.saturating_sub(first),
        elapsed: response.elapsed,
        stop: stop.to_owned(),
    })
}

fn slot_name(work: &Work, index: usize) -> String {
    format!("{}-lane-{index}.bin", work.slot_prefix)
}

fn completion_body(
    prompt: &[u32],
    output: usize,
    slot: usize,
    cached: bool,
    stream: bool,
) -> String {
    let ids = prompt
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"prompt\":[{ids}],\"n_predict\":{output},\"temperature\":0,\"top_k\":0,\"top_p\":1,\"repeat_penalty\":1,\"repeat_last_n\":0,\"frequency_penalty\":0,\"presence_penalty\":0,\"seed\":0,\"id_slot\":{slot},\"cache_prompt\":{cached},\"return_tokens\":true,\"stream\":{stream},\"timings_per_token\":true}}"
    )
}

fn parse(text: &str) -> Result<Value<'_>> {
    json::parse_with_limits(text, 16, 200_000).map_err(|e| invalid(e.to_string()))
}
fn invalid(message: impl Into<String>) -> BenchError {
    BenchError::invalid(message)
}

fn epoch_ms() -> Result<u128> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| invalid("invalid host clock"))?
        .as_millis())
}
