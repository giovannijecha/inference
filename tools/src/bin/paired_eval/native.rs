use std::{
    path::Path,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use inference_engine::{
    BatchLane, ConstrainedTurn, Generation, GenerationEvent, GenerationOptions, Model, StopReason,
    StreamEvent, TurnPhase,
};
use inference_tools::bench::{BenchError, Result};

use super::{
    Lane,
    manifest::{Cache, Work, prefix_len},
};

pub fn prime(work: &Work) -> Result<()> {
    if work.cache != Cache::Restored {
        return Err(invalid("prime requires restored mode"));
    }
    let model = Model::load_on_configured(&work.model, work.device, work.load.clone())?;
    check_reservation(&model, &work.model, work.context, work.parallel)?;
    for (index, prompt) in work.prompts.iter().enumerate() {
        let prefix = &prompt[..prefix_len(prompt)];
        let before = model.disk_cache_stats();
        let mut session = model.session(work.context)?;
        let hit = session.prefill_cached(prompt)?;
        if hit > prefix.len() {
            return Err(invalid("unexpected restored prefix length"));
        }
        if hit < prefix.len() {
            let started = Instant::now();
            session.prefill(&prefix[hit..])?;
            println!(
                "prime lane={index} evaluated={} restored={hit} prefill_us={}",
                prefix.len() - hit,
                started.elapsed().as_micros()
            );
            session.save_prefix(prefix)?;
        }
        let started = Instant::now();
        while model.disk_cache_stats().pending_saves != 0
            && started.elapsed() < Duration::from_secs(600)
        {
            std::thread::sleep(Duration::from_millis(20));
        }
        let after = model.disk_cache_stats();
        if after.pending_saves != 0 || after.save_errors != before.save_errors {
            return Err(invalid(format!(
                "native SSD prefix save for lane {index} did not complete"
            )));
        }
    }
    drop(model);
    let restored = Model::load_on_configured(&work.model, work.device, work.load.clone())?;
    for (index, prompt) in work.prompts.iter().enumerate() {
        let prefix = &prompt[..prefix_len(prompt)];
        let before = restored.disk_cache_stats();
        let mut session = restored.session(work.context)?;
        let hit = session.prefill_cached(prompt)?;
        let hits = restored.disk_cache_stats().hits.saturating_sub(before.hits);
        if hit < prefix.len() || hits == 0 {
            return Err(invalid(format!(
                "native lane {index} failed fresh-model SSD restore"
            )));
        }
    }
    Ok(())
}

pub fn arm(work: &Work, output: &Path) -> Result<(Vec<Lane>, u64, Duration, Duration, u128, u128)> {
    let load_start = Instant::now();
    let model = Model::load_on_configured(&work.model, work.device, work.load.clone())?;
    check_reservation(&model, &work.model, work.context, work.parallel)?;
    let load = load_start.elapsed();
    let warmup = warmup_prompts(&model, work)?;
    let started = Instant::now();
    let mut count = 0;
    while count < work.warmups || started.elapsed().as_millis() < work.warmup_ms as u128 {
        count += 1;
        // Keep weights warm, but never populate the measured prefix in RAM.
        burst(&model, work, &warmup, work.output_tokens, None)?;
    }
    println!(
        "native warmups={count} elapsed_ms={}",
        started.elapsed().as_millis()
    );
    let before = model.disk_cache_stats();
    let start_epoch = epoch_ms()?;
    let started = Instant::now();
    let lanes = burst(
        &model,
        work,
        &work.prompts,
        work.output_tokens,
        Some(work.cache),
    )?;
    let elapsed = started.elapsed();
    let end_epoch = epoch_ms()?;
    let hits = model.disk_cache_stats().hits.saturating_sub(before.hits);
    if work.cache == Cache::Restored && hits < work.parallel as u64 {
        return Err(invalid(format!(
            "native SSD restore hits {hits}, expected at least {}",
            work.parallel
        )));
    }
    if elapsed < Duration::from_millis(work.min_burst_ms as u64) {
        return Err(invalid(format!(
            "measured burst {:.3}s is below sealed {} ms minimum",
            elapsed.as_secs_f64(),
            work.min_burst_ms
        )));
    }
    for (index, lane) in lanes.iter().enumerate() {
        work.verify_output('A', index, &lane.ids)?;
        std::fs::write(
            output.join(format!("lane-{index}.ids")),
            lane.ids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" "),
        )?;
    }
    Ok((lanes, hits, load, elapsed, start_epoch, end_epoch))
}

/// Check one fully occupied cohort. This does not claim that queued
/// traffic or a different KV tier has the same resident capacity.
pub fn capacity(path: &Path, context: usize) -> Result<()> {
    for lanes in [1, 4, 16] {
        let options = inference_engine::LoadOptions {
            context: Some(context),
            max_batch: Some(lanes),
            disk_cache_mib: Some(0),
            ..Default::default()
        };
        let result = Model::load_on_configured(path, inference_engine::Device::cuda(0), options);
        let model = match result {
            Ok(model) => model,
            Err(e) => {
                println!("context={context} lanes={lanes} load failed: {e}");
                continue;
            }
        };
        println!(
            "context={context} lanes={lanes} max_batch={} placement={}",
            model.max_decode_batch(),
            model.placement()
        );
        match check_reservation(&model, path, context, lanes) {
            Ok(()) => println!("admitted"),
            Err(e) => println!("not admitted: {e}"),
        }
    }
    Ok(())
}

fn check_reservation(model: &Model, path: &Path, context: usize, parallel: usize) -> Result<()> {
    if model.max_decode_batch() < parallel {
        return Err(invalid("model placement cannot reserve requested cohort"));
    }
    let shared = model.shared_memory(context, parallel)?;
    let session = model.session_memory(context)?;
    let host = shared
        .host
        .saturating_add(session.host.saturating_mul(parallel));
    let device = shared
        .device
        .saturating_add(session.device.saturating_mul(parallel));
    let dir = path.parent().unwrap_or(path);
    let available = inference_server::machine_limits(inference_engine::Device::default(), dir)?;
    if host > available.host_mib.saturating_mul(1 << 20) {
        return Err(invalid(
            "cohort host reservation exceeds available RAM headroom",
        ));
    }
    if let Some(memory) = model.device_memory()? {
        let free = memory.free.saturating_sub(512 << 20);
        println!(
            "workspace_host_mib={} workspace_device_mib={} usable_mib={}",
            host.div_ceil(1 << 20),
            device.div_ceil(1 << 20),
            free >> 20
        );
        if device > free {
            return Err(invalid(
                "cohort device reservation exceeds available VRAM headroom",
            ));
        }
    }
    Ok(())
}

fn warmup_prompts(model: &Model, work: &Work) -> Result<Vec<Vec<u32>>> {
    let measured: std::collections::BTreeSet<_> = work.prompts.iter().map(|ids| ids[0]).collect();
    let ordinary = model
        .tokenizer()
        .encode("calibration of model weights across independent requests with varied inputs")?;
    let mut candidates = ordinary
        .into_iter()
        .chain((256..model.tokenizer().vocab_size()).filter_map(|id| u32::try_from(id).ok()))
        .filter(|id| !measured.contains(id));
    let mut used = std::collections::BTreeSet::new();
    work.prompts
        .iter()
        .map(|prompt| {
            let mut warm = prompt[..if work.cache == Cache::Restored {
                prompt.len().min(256)
            } else {
                prompt.len()
            }]
                .to_vec();
            warm[0] = candidates
                .by_ref()
                .find(|id| used.insert(*id))
                .ok_or_else(|| invalid("not enough disjoint warmup token IDs"))?;
            Ok(warm)
        })
        .collect()
}

#[derive(Default)]
struct Seen {
    prefill: Option<Duration>,
    first: Option<Duration>,
    last: Duration,
    ids: Vec<u32>,
    token_times: Vec<Duration>,
    done: Option<Duration>,
}

impl Seen {
    fn event(&mut self, event: StreamEvent<'_>, started: Instant) {
        match event {
            StreamEvent::Generation(GenerationEvent::PrefillFinished) => {
                self.prefill = Some(started.elapsed())
            }
            StreamEvent::Generation(GenerationEvent::Token(id)) => {
                self.last = started.elapsed();
                self.first.get_or_insert(self.last);
                self.ids.push(id);
                self.token_times.push(self.last);
            }
            _ => {}
        }
    }
}

fn burst(
    model: &Model,
    work: &Work,
    prompts: &[Vec<u32>],
    output_tokens: usize,
    cache_check: Option<Cache>,
) -> Result<Vec<Lane>> {
    let options = GenerationOptions {
        max_new_tokens: output_tokens,
        ..Default::default()
    };
    let started = Instant::now();
    let mut turns: Vec<ConstrainedTurn<'_>> = prompts
        .iter()
        .map(|prompt| {
            model.start_constrained_turn(prompt.clone(), options, work.context, None, Vec::new())
        })
        .collect::<inference_engine::Result<Vec<_>>>()?;
    let mut observed: Vec<Seen> = (0..work.parallel).map(|_| Seen::default()).collect();
    let mut completed: Vec<Option<Generation>> = (0..work.parallel).map(|_| None).collect();
    let mut round_robin = 0;
    while completed.iter().any(Option::is_none) {
        let commits: Vec<_> = turns
            .iter()
            .enumerate()
            .filter(|(i, turn)| completed[*i].is_none() && turn.turn_phase() == TurnPhase::Commit)
            .map(|(i, _)| i)
            .collect();
        if let Some(&index) = commits.first() {
            let result = turns[index].advance(1, |event| {
                observed[index].event(event, started);
                Ok(())
            })?;
            completed[index] = result;
            observed[index].done = Some(started.elapsed());
            continue;
        }
        let prefills: Vec<_> = turns
            .iter()
            .enumerate()
            .filter(|(i, turn)| completed[*i].is_none() && turn.turn_phase() == TurnPhase::Prefill)
            .map(|(i, _)| i)
            .collect();
        let decodes: Vec<_> = turns
            .iter()
            .enumerate()
            .filter(|(i, turn)| completed[*i].is_none() && turn.turn_phase() == TurnPhase::Decode)
            .map(|(i, _)| i)
            .collect();
        if !prefills.is_empty() && (decodes.is_empty() || round_robin % 2 == 0) {
            if prefills.len() >= 2 && model.supports_batched_prefill() {
                let mut selected: Vec<_> = turns
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| prefills.contains(i))
                    .map(|(_, turn)| turn)
                    .collect();
                let results =
                    model.prefill_constrained_batch(&mut selected, 1024, |lane, event| {
                        observed[prefills[lane]].event(event, started);
                        Ok(())
                    })?;
                for result in results {
                    result?;
                }
            } else {
                let index = prefills[0];
                let quantum = turns[index].prefill_quantum().max(1);
                let result = turns[index].advance(quantum, |event| {
                    observed[index].event(event, started);
                    Ok(())
                })?;
                if result.is_some() {
                    completed[index] = result;
                }
            }
        } else if decodes.len() >= 2 {
            let mut selected: Vec<_> = turns
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| decodes.contains(i))
                .map(|(_, turn)| BatchLane::Constrained(turn))
                .collect();
            let results = model.decode_mixed_batch(&mut selected, |lane, event| {
                observed[decodes[lane]].event(event, started);
                Ok(())
            })?;
            for result in results {
                result?;
            }
        } else if let Some(&index) = decodes.first() {
            let result = turns[index].advance(1, |event| {
                observed[index].event(event, started);
                Ok(())
            })?;
            if result.is_some() {
                completed[index] = result;
            }
        } else {
            return Err(invalid("cohort made no progress"));
        }
        round_robin += 1;
    }
    let mut lanes = Vec::with_capacity(work.parallel);
    for (index, (result, seen)) in completed.into_iter().zip(observed).enumerate() {
        let result = result.ok_or_else(|| invalid("missing native completion"))?;
        let prompt = &prompts[index];
        if result.stop_reason != StopReason::TokenLimit
            || result.tokens != seen.ids
            || result.tokens.len() != output_tokens
            || result.input_tokens != prompt.len()
            || result.cached_tokens > result.input_tokens
        {
            return Err(invalid(format!(
                "native lane {index} stopped early or reported inconsistent IDs/usage"
            )));
        }
        if cache_check == Some(Cache::Restored) && result.cached_tokens < prefix_len(prompt) {
            return Err(invalid(format!(
                "native lane {index} did not restore its prefix"
            )));
        }
        if cache_check == Some(Cache::Cold) && result.cached_tokens != 0 {
            return Err(invalid(format!(
                "native lane {index} unexpectedly reused a prefix"
            )));
        }
        let first = seen
            .first
            .ok_or_else(|| invalid("missing native first token"))?;
        lanes.push(Lane {
            ids: seen.ids,
            token_times: seen.token_times,
            prompt_tokens: prompt.len(),
            cached_tokens: result.cached_tokens,
            prefill: seen
                .prefill
                .ok_or_else(|| invalid("missing native prefill event"))?,
            first,
            decode: seen.last.saturating_sub(first),
            elapsed: seen
                .done
                .ok_or_else(|| invalid("missing native completion time"))?,
            stop: "limit".into(),
        });
    }
    Ok(lanes)
}

fn epoch_ms() -> Result<u128> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| invalid("invalid host clock"))?
        .as_millis())
}
fn invalid(message: impl Into<String>) -> BenchError {
    BenchError::invalid(message)
}
