//! Fixed mixed bursts against an independently running loopback CLI server.
//! The serial oracle uses the same loaded server and exact request fixture.

#[path = "concurrent/health.rs"]
mod health;
#[path = "concurrent/oracle.rs"]
mod oracle;
#[path = "concurrent/process.rs"]
mod process;

use std::{
    error::Error,
    sync::{Arc, Barrier},
    time::{Duration, Instant},
};

use inference_core::Tokenizer;
use inference_wire::json;

use super::{
    args::{Args, Arrival, Mode, OracleMode, Profile},
    client::{self, ApiResult},
    measurement::{Sample, fingerprint},
};

const FOLLOWUP: &str = "Continue the numbered list from the next number. Write one number and a short word per line. Keep going until 200.";

#[derive(Clone)]
struct Work {
    slot: usize,
    kind: &'static str,
    user: String,
    seed: String,
    seed_tokens: usize,
    user_tokens: usize,
    budget: usize,
    delay: Duration,
}

struct Outcome {
    sample: Option<Sample>,
    queue_wait: Option<Duration>,
    arrival: Duration,
    finish: Duration,
    error: Option<String>,
}

impl Outcome {
    fn failed(message: String, arrival: Duration, finish: Duration) -> Self {
        Self {
            sample: None,
            queue_wait: None,
            arrival,
            finish,
            error: Some(message),
        }
    }
}

pub fn run(args: &Args) -> Result<(), Box<dyn Error>> {
    let (long_target, short_target, budget, stagger) = match args.profile {
        Profile::Avx2Packed if args.context == 512 => (384, 64, 8, 50),
        Profile::CudaF32 | Profile::CudaQ16 if args.context == 4096 => (3072, 64, 64, 10),
        _ => return Err("concurrent mix requires CPU context 512 or CUDA context 4096".into()),
    };
    eprintln!(
        "preparing fixed prompts from {}",
        std::fs::canonicalize(&args.model)?.display()
    );
    let tokenizer = Tokenizer::from_gguf(&args.model)?;
    let long = args.prompt_for(&tokenizer, long_target, budget)?;
    let short = args.prompt_for(&tokenizer, short_target, budget)?;
    let mut works = Vec::new();
    for slot in 0..args.parallel {
        let is_short = slot >= args.parallel / 2;
        let seed = if is_short { &short } else { &long };
        let seed = format!("{seed}\nRequest {}.", slot + 1);
        let user = if args.mode == Mode::Cached {
            FOLLOWUP.to_owned()
        } else {
            seed.clone()
        };
        let user_tokens = tokenizer.encode(&user)?.len();
        let seed_tokens = tokenizer.encode(&seed)?.len();
        works.push(Work {
            slot,
            kind: if is_short { "short" } else { "long" },
            user,
            seed,
            seed_tokens,
            user_tokens,
            budget,
            delay: Duration::from_millis(if is_short && args.arrival == Arrival::Staggered {
                stagger
            } else {
                0
            }),
        });
    }
    let server = process::ServerProcess::start(args)?;
    eprintln!(
        "profile={} mode={} arrival={} oracle={} parallel={} measured_bursts={} warmup_bursts={} server_pid={} server_port={} binary={}",
        args.profile.name(),
        args.mode.name(),
        args.arrival.name(),
        args.oracle.name(),
        args.parallel,
        args.bursts,
        args.warmup_bursts,
        server.id(),
        server.port,
        args.binary.as_ref().unwrap().display()
    );
    println!(
        "stage,burst,phase,arrival_pattern,parallel,slot,kind,profile,mode,target_seed_tokens,actual_seed_tokens,turn_user_tokens,output_budget,arrival_ms,ttft_id_ms,ttft_visible_ms,visible_interval_ms,elapsed_ms,completion_ms,queue_wait_ms,queue_wait_source,input_tokens,output_tokens,cached_tokens,visible_chunks,stop_reason,ids_fingerprint,text_fingerprint,oracle_match,status,error"
    );
    let mut serial_duration = Duration::ZERO;
    let mut concurrent_duration = Duration::ZERO;
    let mut serial_ids = 0;
    let mut concurrent_ids = 0;
    let mut serial_requests = 0;
    let mut concurrent_requests = 0;
    let mut serial_short_ttft = Vec::new();
    let mut concurrent_short_ttft = Vec::new();
    let mut failures = 0;
    let fixed_oracle = if args.oracle == OracleMode::Once {
        let results = oracle::collect(server.port, args, &works, "oracle", 0);
        if results.iter().any(|result| result.error.is_some()) {
            return Err("isolated oracle failed; raw CSV above includes errors".into());
        }
        Some(results)
    } else {
        None
    };
    for burst in 0..args.warmup_bursts + args.bursts {
        let stage = if burst < args.warmup_bursts {
            "warmup"
        } else {
            "measure"
        };
        let number = if stage == "warmup" {
            burst + 1
        } else {
            burst + 1 - args.warmup_bursts
        };
        let serial_start = Instant::now();
        let paired_oracle = if args.oracle == OracleMode::Paired {
            oracle::collect(server.port, args, &works, stage, number)
        } else {
            Vec::new()
        };
        if stage == "measure" && args.oracle == OracleMode::Paired {
            serial_duration += serial_start.elapsed();
            for (work, result) in works.iter().zip(&paired_oracle) {
                record(
                    result,
                    work,
                    &mut serial_ids,
                    &mut serial_requests,
                    &mut serial_short_ttft,
                );
            }
        }
        failures += paired_oracle
            .iter()
            .filter(|result| result.error.is_some())
            .count();
        let oracle = fixed_oracle.as_ref().unwrap_or(&paired_oracle);
        let concurrent_start = Instant::now();
        let port = server.port;
        let barrier = Arc::new(Barrier::new(works.len() + 1));
        let outcomes = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for work in &works {
                let ready = Arc::clone(&barrier);
                handles.push(scope.spawn(move || {
                    ready.wait();
                    if !work.delay.is_zero() {
                        std::thread::sleep(work.delay);
                    }
                    run_one(port, args.mode, work, concurrent_start)
                }));
            }
            barrier.wait();
            handles
                .into_iter()
                .map(|handle| handle.join())
                .collect::<Vec<_>>()
        });
        for (index, joined) in outcomes.into_iter().enumerate() {
            let result = joined.unwrap_or_else(|_| {
                Outcome::failed(
                    "client worker panicked".into(),
                    concurrent_start.elapsed(),
                    concurrent_start.elapsed(),
                )
            });
            let work = &works[index];
            let oracle_match = match (&oracle[index].sample, &result.sample) {
                (Some(expected), Some(actual)) => same(expected, actual, args.mode),
                _ => false,
            };
            if !oracle_match {
                if oracle[index].sample.is_some() && result.sample.is_some() {
                    eprintln!("oracle mismatch at burst={number} slot={index}");
                }
                failures += 1;
            }
            emit(
                stage,
                number,
                "concurrent",
                args,
                work,
                &result,
                Some(oracle_match),
            );
            if stage == "measure" {
                record(
                    &result,
                    work,
                    &mut concurrent_ids,
                    &mut concurrent_requests,
                    &mut concurrent_short_ttft,
                );
            }
            if result.error.is_some() {
                failures += 1;
            }
        }
        if stage == "measure" {
            concurrent_duration += concurrent_start.elapsed();
        }
        if failures > 0 {
            return Err(format!(
                "{failures} request or oracle failures; raw CSV above includes completed rows"
            )
            .into());
        }
    }
    eprintln!(
        "serial_verified_ids_per_s={} concurrent_verified_ids_per_s={:.3} serial_completed_requests_per_s={} concurrent_completed_requests_per_s={:.3} serial_short_p95_ttft_ms={} concurrent_short_p95_ttft_ms={} short_samples={} queue_wait=header_or_unknown",
        if args.oracle == OracleMode::Paired {
            format!("{:.3}", rate(serial_ids, serial_duration))
        } else {
            "NA".into()
        },
        rate(concurrent_ids, concurrent_duration),
        if args.oracle == OracleMode::Paired {
            format!("{:.3}", rate(serial_requests, serial_duration))
        } else {
            "NA".into()
        },
        rate(concurrent_requests, concurrent_duration),
        if args.oracle == OracleMode::Paired {
            p95(&mut serial_short_ttft)
        } else {
            "NA".into()
        },
        p95(&mut concurrent_short_ttft),
        concurrent_short_ttft.len()
    );
    health::snapshot(server.port)?;
    Ok(())
}

fn run_one(port: u16, mode: Mode, work: &Work, epoch: Instant) -> Outcome {
    let result = (|| -> Result<(Sample, Option<Duration>, Duration, Duration), String> {
        let session = if mode == Mode::Responses {
            None
        } else {
            let created = client::connect(
                port,
                "POST",
                "/v1/sessions",
                Some("{\"model\":\"api-bench\"}"),
                false,
            )
            .map_err(|error| error.to_string())?;
            if created.status != 201 {
                return Err(format!(
                    "session creation HTTP {}: {}",
                    created.status, created.body
                ));
            }
            let value = json::parse(&created.body).map_err(|error| error.to_string())?;
            Some(
                client::field_text(&value, "id")
                    .map_err(|error| error.to_string())?
                    .to_owned(),
            )
        };
        let run = (|| {
            if mode == Mode::Cached {
                let path = format!("/v1/sessions/{}/turns", session.as_deref().unwrap());
                let body = client::turn_body(&work.seed, work.budget);
                let first = client::connect(port, "POST", &path, Some(&body), true)
                    .map_err(|error| error.to_string())?;
                ApiResult::from_response(first, Mode::Session)
                    .map_err(|error| error.to_string())?;
            }
            let (path, body) = if let Some(id) = &session {
                (
                    format!("/v1/sessions/{id}/turns"),
                    client::turn_body(&work.user, work.budget),
                )
            } else {
                (
                    "/v1/responses".to_owned(),
                    format!(
                        "{{\"model\":\"api-bench\",\"input\":{},\"stream\":true,\"max_output_tokens\":{},\"temperature\":0,\"top_p\":1}}",
                        json::quote(&work.user),
                        work.budget
                    ),
                )
            };
            let arrival = epoch.elapsed();
            let response = client::connect(port, "POST", &path, Some(&body), true)
                .map_err(|error| error.to_string())?;
            let queue_wait = response.queue_wait;
            let parsed =
                ApiResult::from_response(response, mode).map_err(|error| error.to_string())?;
            Ok((parsed.sample, queue_wait, arrival, epoch.elapsed()))
        })();
        if let Some(id) = session {
            let path = format!("/v1/sessions/{id}");
            let released = client::connect(port, "DELETE", &path, None, false)
                .map_err(|error| error.to_string())?;
            if released.status != 200 {
                return Err(format!(
                    "session release HTTP {}: {}",
                    released.status, released.body
                ));
            }
        }
        run
    })();
    match result {
        Ok((sample, queue_wait, arrival, finish)) => Outcome {
            sample: Some(sample),
            queue_wait,
            arrival,
            finish,
            error: None,
        },
        Err(error) => Outcome::failed(error, epoch.elapsed(), epoch.elapsed()),
    }
}

fn same(a: &Sample, b: &Sample, mode: Mode) -> bool {
    a.text == b.text
        && a.input_tokens == b.input_tokens
        && a.output_tokens == b.output_tokens
        && a.cached_tokens == b.cached_tokens
        && a.terminal == b.terminal
        && (mode == Mode::Responses || a.ids == b.ids)
}

fn record(
    result: &Outcome,
    work: &Work,
    ids: &mut usize,
    requests: &mut usize,
    short_ttft: &mut Vec<f64>,
) {
    if let Some(sample) = &result.sample {
        *ids += sample.output_tokens;
        *requests += 1;
        if work.kind == "short" && sample.first_visible.is_some() {
            short_ttft.push(sample.ttft.as_secs_f64() * 1000.0);
        }
    }
}

fn rate(count: usize, duration: Duration) -> f64 {
    if duration.is_zero() {
        0.0
    } else {
        count as f64 / duration.as_secs_f64()
    }
}

fn p95(values: &mut [f64]) -> String {
    if values.len() < 100 {
        return "insufficient_samples".into();
    }
    values.sort_by(f64::total_cmp);
    format!("{:.3}", values[(95 * values.len()).div_ceil(100) - 1])
}

fn emit(
    stage: &str,
    burst: usize,
    phase: &str,
    args: &Args,
    work: &Work,
    result: &Outcome,
    oracle_match: Option<bool>,
) {
    let target = if work.kind == "long" {
        if matches!(args.profile, Profile::Avx2Packed) {
            384
        } else {
            3072
        }
    } else {
        64
    };
    let sample = result.sample.as_ref();
    let ids = sample.and_then(|sample| sample.ids.as_ref()).map(|ids| {
        fingerprint(
            &ids.iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    });
    let queue = result
        .queue_wait
        .map(|wait| format!("{:.3}", wait.as_secs_f64() * 1000.0));
    let error = result.error.as_deref().unwrap_or("");
    println!(
        "{stage},{burst},{phase},{},{},{},{},{},{},{target},{},{},{},{:.3},,{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{},{},{}",
        args.arrival.name(),
        args.parallel,
        work.slot,
        work.kind,
        args.profile.name(),
        args.mode.name(),
        work.seed_tokens,
        work.user_tokens,
        work.budget,
        result.arrival.as_secs_f64() * 1000.0,
        sample
            .and_then(|s| s
                .first_visible
                .map(|_| format!("{:.3}", s.ttft.as_secs_f64() * 1000.0)))
            .unwrap_or_default(),
        sample
            .and_then(|s| s.decode_interval())
            .map(|d| format!("{:.3}", d.as_secs_f64() * 1000.0))
            .unwrap_or_default(),
        sample
            .map(|s| format!("{:.3}", s.elapsed.as_secs_f64() * 1000.0))
            .unwrap_or_default(),
        result.finish.as_secs_f64() * 1000.0,
        queue.unwrap_or_default(),
        if result.queue_wait.is_some() {
            "header"
        } else {
            "unknown"
        },
        sample
            .map(|s| s.input_tokens.to_string())
            .unwrap_or_default(),
        sample
            .map(|s| s.output_tokens.to_string())
            .unwrap_or_default(),
        sample
            .map(|s| s.cached_tokens.to_string())
            .unwrap_or_default(),
        sample
            .map(|s| s.visible_chunks.to_string())
            .unwrap_or_default(),
        sample.map(|s| s.terminal.as_str()).unwrap_or(""),
        ids.map(|id| format!("{id:016x}")).unwrap_or_default(),
        sample
            .map(|s| format!("{:016x}", fingerprint(s.text.as_bytes())))
            .unwrap_or_default(),
        oracle_match
            .map(|matched| matched.to_string())
            .unwrap_or_default(),
        if error.is_empty() { "ok" } else { "error" },
        csv(error)
    );
}

fn csv(value: &str) -> String {
    format!(
        "\"{}\"",
        value.replace('"', "\"\"").replace(['\r', '\n'], " ")
    )
}

#[cfg(test)]
mod tests {
    use super::p95;

    #[test]
    fn p95_requires_a_real_tail_sample() {
        assert_eq!(p95(&mut [0.0; 99]), "insufficient_samples");
        let mut values: Vec<f64> = (1..=100).rev().map(f64::from).collect();
        assert_eq!(p95(&mut values), "95.000");
    }
}
