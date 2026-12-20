//! Timed native generation with a separate full-logit numerical pass.

use super::{
    BenchError, Result,
    manifest::{Cache, Manifest},
    os,
};
use inference_engine::{GenerationEvent, GenerationOptions, Model, StopReason, StreamEvent};
use std::time::{Duration, Instant};

pub struct Sample {
    pub placement: String,
    pub start_us: u128,
    pub ids: Vec<u32>,
    pub logits: Vec<u8>,
    pub prefill: Duration,
    pub first_id: Duration,
    pub decode: Duration,
    pub elapsed: Duration,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub cuda_allocated_bytes: Option<usize>,
    pub cuda_peak_bytes: Option<usize>,
    pub cuda_free_bytes: Option<usize>,
    pub cuda_total_bytes: Option<usize>,
    pub disk_hits: u64,
    pub disk_misses: u64,
    pub prefix_cached_tokens: u64,
}

pub fn run(model: &Model, work: &Manifest) -> Result<Sample> {
    let before_disk = model.disk_cache_stats();
    let start_us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| BenchError::invalid("invalid host clock"))?
        .as_micros();
    let start = Instant::now();
    let mut prefill = None;
    let mut first = None;
    let mut last = Duration::ZERO;
    let mut streamed = Vec::new();
    let mut observe = |event| match event {
        GenerationEvent::PrefillStarted => {}
        GenerationEvent::PrefillFinished => prefill = Some(start.elapsed()),
        GenerationEvent::Token(id) => {
            last = start.elapsed();
            first.get_or_insert(last);
            streamed.push(id);
        }
    };
    let generated = if work.cache == Cache::Cold {
        model.generate_ids(&work.prompt, work.output_tokens, work.context, &mut observe)?
    } else {
        let options = GenerationOptions {
            max_new_tokens: work.output_tokens,
            ..Default::default()
        };
        let mut turn = model.start_constrained_turn(
            work.prompt.clone(),
            options,
            work.context,
            None,
            Vec::new(),
        )?;
        let quantum = turn.prefill_quantum().max(1);
        loop {
            let result = turn.advance(quantum, |event| {
                if let StreamEvent::Generation(event) = event {
                    observe(event);
                }
                Ok(())
            })?;
            if let Some(generation) = result {
                break generation;
            }
        }
    };
    let elapsed = start.elapsed();
    if generated.stop_reason != StopReason::TokenLimit
        || generated.tokens.len() != work.output_tokens
        || generated.tokens != streamed
    {
        return Err(BenchError::invalid(
            "native completion stopped early or streamed different IDs",
        ));
    }
    let prefill = prefill.ok_or_else(|| BenchError::invalid("missing prefill event"))?;
    let first_id = first.ok_or_else(|| BenchError::invalid("missing first ID event"))?;
    let decode = last.saturating_sub(first_id);
    let memory = os::memory(std::process::id())?;
    let device = model.device_memory()?;
    let after_disk = model.disk_cache_stats();

    // Full logits are captured after timing so row serialization does not
    // contaminate throughput or latency. This also cross-checks the native
    // optimized generation path against the incremental numerical oracle.
    let mut session = model.session(work.context)?;
    if work.prompt.len() > 1 {
        session.prefill(&work.prompt[..work.prompt.len() - 1])?;
    }
    let mut logits = session.step(
        *work
            .prompt
            .last()
            .ok_or_else(|| BenchError::invalid("empty prompt"))?,
    )?;
    let mut rows = Vec::new();
    for (index, &id) in generated.tokens.iter().enumerate() {
        if logits.iter().any(|score| !score.is_finite()) {
            return Err(BenchError::invalid(format!(
                "nonfinite logits in row {index}"
            )));
        }
        if winner(logits)? != id {
            return Err(BenchError::invalid(format!(
                "native and full-logit winner differ in row {index}"
            )));
        }
        rows.extend(logits.iter().flat_map(|score| score.to_le_bytes()));
        if index + 1 < work.output_tokens {
            logits = session.step(id)?;
        }
    }
    Ok(Sample {
        placement: model.placement().to_owned(),
        start_us,
        ids: generated.tokens,
        logits: rows,
        prefill,
        first_id,
        decode,
        elapsed,
        resident_bytes: memory.resident,
        peak_resident_bytes: memory.peak_resident,
        cuda_allocated_bytes: device.map(|m| m.allocated),
        cuda_peak_bytes: device.map(|m| m.peak_allocated),
        cuda_free_bytes: device.map(|m| m.free),
        cuda_total_bytes: device.map(|m| m.total),
        disk_hits: after_disk.hits.saturating_sub(before_disk.hits),
        disk_misses: after_disk.misses.saturating_sub(before_disk.misses),
        prefix_cached_tokens: generated.cached_tokens as u64,
    })
}

fn winner(scores: &[f32]) -> Result<u32> {
    if scores.is_empty() {
        return Err(BenchError::invalid("empty logit row"));
    }
    let mut index = 0;
    for next in 1..scores.len() {
        if scores[next] > scores[index] {
            index = next;
        }
    }
    u32::try_from(index).map_err(|_| BenchError::invalid("vocabulary ID overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn winner_requires_a_row_and_preserves_first_tie() {
        assert!(winner(&[]).is_err());
        assert_eq!(winner(&[1.0, 3.0, 3.0]).unwrap(), 1);
    }
}
