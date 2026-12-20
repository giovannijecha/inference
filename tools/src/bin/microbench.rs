//! Versioned local microbenchmark with exact ID and full-logit replay.

use inference_engine::Model;
use inference_tools::bench::{
    BenchError, Result, hash,
    manifest::{Cache, Manifest},
    measure,
    receipt::{Mode, Receipt},
};
use std::{env, path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, path] if command == "hash" => {
            println!("{}", hash::artifact(Path::new(path))?);
            Ok(())
        }
        [command, path] if command == "prime" => prime(Path::new(path)),
        [command, path] if command == "validate" => {
            let work = Manifest::read(Path::new(path))?;
            work.verify_hashes()?;
            println!(
                "valid: {} artifacts, {} prompt IDs, {} repetitions",
                work.artifacts.len(),
                work.prompt.len(),
                work.repetitions
            );
            Ok(())
        }
        [command, manifest, output] if command == "capture" => {
            run(Mode::Capture, Path::new(manifest), None, Path::new(output))
        }
        [command, manifest, reference, output] if command == "replay" => run(
            Mode::Replay,
            Path::new(manifest),
            Some(Path::new(reference)),
            Path::new(output),
        ),
        _ => Err(BenchError::invalid(
            "Usage: microbench hash FILE | validate MANIFEST | prime MANIFEST | capture MANIFEST NEW_OUTPUT_DIR | replay MANIFEST REFERENCE_DIR NEW_OUTPUT_DIR",
        )),
    }
}

/// Prepare the longest complete prefix with at least one suffix token left.
fn prime(manifest: &Path) -> Result<()> {
    let work = Manifest::read(manifest)?;
    work.verify_hashes()?;
    if work.cache != Cache::Restored {
        return Err(BenchError::invalid("prime requires a restored workload"));
    }
    let count = (work.prompt.len() - 1) / 16 * 16;
    if count < 1024 {
        return Err(BenchError::invalid("need a 1024-token prefix and a suffix"));
    }
    let model = Model::load_on_configured(&work.model, work.device, work.load.clone())?;
    let mut session = model.session(work.context)?;
    let prefix = &work.prompt[..count];
    session.prefill(prefix)?;
    session.save_prefix(prefix)?;
    let start = Instant::now();
    while model.disk_cache_stats().pending_saves != 0 && start.elapsed().as_secs() < 120 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let stats = model.disk_cache_stats();
    if stats.pending_saves != 0 || stats.save_errors != 0 || stats.saves == 0 {
        return Err(BenchError::invalid(
            "prefix save did not complete successfully",
        ));
    }
    println!("saved_tokens={count} placement={}", model.placement());
    Ok(())
}

fn run(mode: Mode, manifest: &Path, reference: Option<&Path>, output: &Path) -> Result<()> {
    let work = Manifest::read(manifest)?;
    work.verify_hashes()?;
    let mut receipt = Receipt::new(mode, manifest, &work, output, reference)?;
    let mut persistent = None;
    let mut failures = 0;
    for index in 0..work.warmups + work.repetitions {
        let phase = if index < work.warmups {
            "warmup"
        } else {
            "measure"
        };
        let number = if phase == "warmup" {
            index + 1
        } else {
            index + 1 - work.warmups
        };
        let load_start = Instant::now();
        let mut fresh = None;
        if work.cache != Cache::Primed || persistent.is_none() {
            match Model::load_on_configured(&work.model, work.device, work.load.clone()) {
                Ok(model) if work.cache != Cache::Primed => fresh = Some(model),
                Ok(model) => persistent = Some(model),
                Err(error) => {
                    let load_us = load_start.elapsed().as_micros();
                    receipt.record(&work, phase, number, load_us, Err(error.into()))?;
                    failures += 1;
                    continue;
                }
            }
        }
        let load_us = load_start.elapsed().as_micros();
        let model = fresh
            .as_ref()
            .or(persistent.as_ref())
            .ok_or_else(|| BenchError::invalid("model load missing"))?;
        if work.cache == Cache::Primed && index == 0 && work.warmups == 0 {
            measure::run(model, &work)?;
        }
        let measured = measure::run(model, &work).and_then(|sample| {
            if phase == "measure" && work.cache == Cache::Primed && sample.prefix_cached_tokens == 0
            {
                return Err(BenchError::invalid("primed sample had no prefix hit"));
            }
            if work.cache == Cache::Restored && sample.disk_hits == 0 {
                return Err(BenchError::invalid("restored sample had no SSD prefix hit"));
            }
            Ok(sample)
        });
        let exact = receipt.record(&work, phase, number, load_us, measured)?;
        if !exact {
            failures += 1;
        }
    }
    if failures > 0 {
        return Err(BenchError::invalid(format!(
            "{failures} failed or nonexact samples; see RESULTS.tsv"
        )));
    }
    println!("exact replay: {} measured repetitions", work.repetitions);
    Ok(())
}
