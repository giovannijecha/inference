use std::io::{self, BufRead, BufReader, Read};
use std::time::Instant;

use super::{MAX_JSON, Measurement, invalid, json, millis};

pub(super) fn measure(body: impl Read, start: Instant) -> io::Result<Measurement> {
    let mut reader = BufReader::new(body);
    let mut line = String::new();
    let mut data = String::new();
    let mut ids = Vec::new();
    let mut first = None;
    let mut last = None;
    let mut timings = None;
    let mut done = false;
    while next_event(&mut reader, &mut line, &mut data)? {
        // Observe the event before JSON parsing; footer-only events carry no ID time.
        let now = Instant::now();
        if done {
            return Err(invalid("unexpected SSE data after [DONE]"));
        }
        if data == "[DONE]" && timings.is_some() {
            done = true;
            continue;
        }
        if timings.is_some() {
            return Err(invalid("unexpected SSE data after the completion footer"));
        }
        let event = json::parse(&data)?;
        if event.get("error").is_some() {
            return Err(io::Error::other(
                "llama-server reported an error in the completion stream",
            ));
        }
        let stop = event.field("stop")?.boolean()?;
        if let Some(tokens) = event.get("tokens") {
            let event_ids = tokens.ids()?;
            if !event_ids.is_empty() {
                first.get_or_insert(now);
                last = Some(now);
                ids.extend(event_ids);
            }
        } else if !stop {
            return Err(invalid("llama-server SSE event missing tokens"));
        }
        if stop {
            timings = Some(prompt_timings(&event)?);
        }
    }
    let (prompt_tokens, prompt_ms) =
        timings.ok_or_else(|| invalid("missing llama-server SSE completion footer"))?;
    let first = first.ok_or_else(|| invalid("llama-server completion returned no token IDs"))?;
    Ok(Measurement {
        ids,
        prompt_tokens,
        prompt_ms,
        ttft_ms: millis(first.duration_since(start)),
        decode_ms: millis(last.unwrap_or(first).duration_since(first)),
    })
}

fn prompt_timings(event: &json::Value<'_>) -> io::Result<(usize, f64)> {
    if event
        .get("truncated")
        .map(json::Value::boolean)
        .transpose()?
        == Some(true)
    {
        return Err(invalid("llama-server truncated the completion context"));
    }
    let timings = event.field("timings")?;
    if let Some(cache) = timings.get("cache_n")
        && cache.number()?.parse::<usize>().ok() != Some(0)
    {
        return Err(invalid(
            "llama-server reused prompt cache or reported invalid cache_n",
        ));
    }
    let prompt_tokens = timings
        .field("prompt_n")?
        .number()?
        .parse()
        .map_err(|_| invalid("invalid llama-server prompt_n"))?;
    let prompt_ms = timings
        .field("prompt_ms")?
        .number()?
        .parse::<f64>()
        .ok()
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .ok_or_else(|| invalid("invalid llama-server prompt_ms"))?;
    Ok((prompt_tokens, prompt_ms))
}

fn next_event(input: &mut impl BufRead, line: &mut String, data: &mut String) -> io::Result<bool> {
    data.clear();
    let mut has_data = false;
    loop {
        line.clear();
        if input.take((MAX_JSON + 1) as u64).read_line(line)? == 0 {
            return if has_data {
                Err(invalid("truncated llama-server SSE event"))
            } else {
                Ok(false)
            };
        }
        let line = line
            .strip_suffix('\n')
            .ok_or_else(|| invalid("invalid or oversized llama-server SSE line"))?;
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            if has_data {
                return Ok(true);
            }
            continue;
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        if field == "data" {
            let value = value.strip_prefix(' ').unwrap_or(value);
            if data.len() + value.len() + usize::from(has_data) > MAX_JSON {
                return Err(invalid("llama-server SSE event is too large"));
            }
            if has_data {
                data.push('\n');
            }
            data.push_str(value);
            has_data = true;
        }
    }
}
