//! Reproducible, sequential direct-vs-loopback API measurement of one loaded model.
//!
//! Example: cargo run --release --locked --offline -p inference-cli --example api_bench
//!   --features cuda -- MODEL.gguf --profile cuda-q16 --mode responses
//!   --context 4096 --prompt-tokens 64 --output-tokens 64 --warmups 3 --pairs 9
//!
//! CSV rows include warmups and alternating direct/API order. API time includes
//! TCP connect and request framing; model load is outside all timed intervals.
//! Responses direct time includes fresh conversation setup. Native session
//! creation (and cached mode's first turn) is outside the timed interval on
//! both paths. TTFT is the first nonempty UTF-8 text chunk, not the first ID.
//! Decode interval is first-to-last visible chunk and is only reported when
//! there are at least two output IDs and two visible chunks. The derived rate
//! uses (output IDs - 1) / visible interval; chunk/ID boundaries can differ.
//! `input_tokens` counts newly evaluated input; `cached_tokens` is committed
//! native history. Responses does not expose output IDs, so its API fingerprint
//! is blank while the matched direct path records the ID fingerprint.

#[path = "api_bench/args.rs"]
mod args;
#[path = "api_bench/client.rs"]
mod client;
#[path = "api_bench/concurrent.rs"]
mod concurrent;
#[path = "api_bench/measurement.rs"]
mod measurement;

use std::{error::Error, net::TcpListener};

use inference_cli::server::{self, Server, ServerConfig};
use inference_core::{GenerationOptions, Model};

use args::{Args, Mode};
use client::ApiResult;
use measurement::{Sample, compare, direct, fingerprint};

struct Round<'a> {
    stage: &'a str,
    pair: usize,
    order: &'a str,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse(std::env::args().skip(1))?;
    if args.concurrent {
        return concurrent::run(&args);
    }
    eprintln!(
        "model_path={} model_size_bytes={}",
        std::fs::canonicalize(&args.model)?.display(),
        std::fs::metadata(&args.model)?.len()
    );
    let model = Model::load_on(&args.model, args.profile.device())?;
    if !model.supports_chat() {
        return Err("checkpoint lacks the verified text chat profile".into());
    }
    if args.context > model.context_limit() {
        return Err(format!("context exceeds verified limit {}", model.context_limit()).into());
    }
    let prompt = args.prompt(&model)?;
    let followup = "Continue the numbered list from the next number. Write one number and a short word per line. Keep going until 200.";
    let options = GenerationOptions {
        max_new_tokens: args.output_tokens,
        ..Default::default()
    };
    let listener = server::bind(0)?;
    let port = listener.local_addr()?.port();
    let mut server = Server::new(
        &model,
        ServerConfig {
            model_id: "api-bench".into(),
            context: args.context,
            generation: options,
        },
    )?;
    eprintln!(
        "profile={} mode={} context={} target_prompt_tokens={} actual_prompt_tokens={} output_budget={} warmup_pairs={} measured_pairs={} port={port}",
        args.profile.name(),
        args.mode.name(),
        args.context,
        args.prompt_tokens,
        model.tokenizer().encode(&prompt)?.len(),
        args.output_tokens,
        args.warmups,
        args.pairs
    );
    println!(
        "stage,pair,order,path,profile,mode,user_text_tokens,input_tokens,output_tokens,cached_tokens,visible_chunks,ttft_ms,elapsed_ms,visible_interval_ms,output_ids_minus_one_per_visible_interval_s,ids_fingerprint,text_fingerprint,cuda_peak_bytes"
    );
    let mut measured_ttft_deltas = Vec::new();
    let mut measured_elapsed_deltas = Vec::new();
    for pair in 0..args.warmups + args.pairs {
        let stage = if pair < args.warmups {
            "warmup"
        } else {
            "measure"
        };
        let pair_index = if stage == "warmup" {
            pair + 1
        } else {
            pair + 1 - args.warmups
        };
        let direct_first = pair % 2 == 0;
        let order = if direct_first { "AB" } else { "BA" };
        let (mut conversation, session_id) =
            prepare(&model, &mut server, &listener, &args, &prompt, options)?;
        let user = if args.mode == Mode::Cached {
            followup
        } else {
            &prompt
        };
        let (native, api) = if direct_first {
            let native = direct(&model, conversation.as_mut(), user, options, args.context)?;
            let api = api_sample(&mut server, &listener, &args, session_id.as_deref(), user)?;
            (native, api)
        } else {
            let api = api_sample(&mut server, &listener, &args, session_id.as_deref(), user)?;
            let native = direct(&model, conversation.as_mut(), user, options, args.context)?;
            (native, api)
        };
        compare(args.mode, &native, &api)?;
        if stage == "measure" {
            measured_ttft_deltas
                .push((api.sample.ttft.as_secs_f64() - native.ttft.as_secs_f64()) * 1000.0);
            measured_elapsed_deltas
                .push((api.sample.elapsed.as_secs_f64() - native.elapsed.as_secs_f64()) * 1000.0);
        }
        if let Some(id) = session_id {
            let path = format!("/v1/sessions/{id}");
            let deleted = client::request(&mut server, &listener, "DELETE", &path, None, false)?;
            if deleted.status != 200 {
                return Err(format!("session release failed: {}", deleted.status).into());
            }
        }
        let peak = model.device_memory()?.map(|memory| memory.peak_allocated);
        let user_tokens = model.tokenizer().encode(user)?.len();
        let round = Round {
            stage,
            pair: pair_index,
            order,
        };
        emit(&round, "direct", &args, user_tokens, &native, peak);
        emit(&round, "api", &args, user_tokens, &api.sample, peak);
    }
    eprintln!(
        "median_paired_api_minus_direct_ttft_ms={:.3} median_paired_api_minus_direct_elapsed_ms={:.3}",
        median(&mut measured_ttft_deltas),
        median(&mut measured_elapsed_deltas)
    );
    Ok(())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn prepare<'a>(
    model: &'a Model,
    server: &mut Server<'a>,
    listener: &TcpListener,
    args: &Args,
    prompt: &str,
    options: GenerationOptions,
) -> Result<(Option<inference_core::Conversation<'a>>, Option<String>), Box<dyn Error>> {
    if args.mode == Mode::Responses {
        return Ok((None, None));
    }
    let mut conversation = model.conversation(args.context, None)?;
    let body = format!("{{\"model\":\"api-bench\",\"context\":{}}}", args.context);
    let created = client::request(server, listener, "POST", "/v1/sessions", Some(&body), false)?;
    if created.status != 201 {
        return Err(format!("session creation failed: {}", created.body).into());
    }
    let id = client::field_text(&inference_wire::json::parse(&created.body)?, "id")?.to_owned();
    if args.mode == Mode::Cached {
        let first = direct(
            model,
            Some(&mut conversation),
            prompt,
            options,
            args.context,
        )?;
        let path = format!("/v1/sessions/{id}/turns");
        let body = client::turn_body(prompt, args.output_tokens);
        let api = client::request(server, listener, "POST", &path, Some(&body), true)?;
        let api = ApiResult::from_response(api, Mode::Session)?;
        compare(Mode::Session, &first, &api)?;
    }
    Ok((Some(conversation), Some(id)))
}

fn api_sample(
    server: &mut Server<'_>,
    listener: &TcpListener,
    args: &Args,
    id: Option<&str>,
    user: &str,
) -> Result<ApiResult, Box<dyn Error>> {
    let (path, body) = if let Some(id) = id {
        (
            format!("/v1/sessions/{id}/turns"),
            client::turn_body(user, args.output_tokens),
        )
    } else {
        (
            "/v1/responses".to_owned(),
            format!(
                "{{\"model\":\"api-bench\",\"input\":{},\"stream\":true,\"max_output_tokens\":{},\"temperature\":0,\"top_p\":1}}",
                inference_wire::json::quote(user),
                args.output_tokens
            ),
        )
    };
    let response = client::request(server, listener, "POST", &path, Some(&body), true)?;
    ApiResult::from_response(response, args.mode)
}

fn emit(
    round: &Round<'_>,
    path: &str,
    args: &Args,
    prompt_tokens: usize,
    sample: &Sample,
    peak: Option<usize>,
) {
    let Round { stage, pair, order } = round;
    let interval = sample.decode_interval().map(|d| d.as_secs_f64() * 1000.0);
    let rate = sample.decode_rate();
    let ids = sample.ids.as_ref().map(|ids| {
        fingerprint(
            &ids.iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    });
    println!(
        "{stage},{pair},{order},{path},{},{},{prompt_tokens},{},{},{},{},{:.3},{:.3},{},{},{},{:016x},{}",
        args.profile.name(),
        args.mode.name(),
        sample.input_tokens,
        sample.output_tokens,
        sample.cached_tokens,
        sample.visible_chunks,
        sample.ttft.as_secs_f64() * 1000.0,
        sample.elapsed.as_secs_f64() * 1000.0,
        interval.map(|n| format!("{n:.3}")).unwrap_or_default(),
        rate.map(|n| format!("{n:.3}")).unwrap_or_default(),
        ids.map(|n| format!("{n:016x}")).unwrap_or_default(),
        fingerprint(sample.text.as_bytes()),
        peak.map(|n| n.to_string()).unwrap_or_default()
    );
}
