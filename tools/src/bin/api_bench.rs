//! Paired direct and loopback Responses measurements with explicit history.

#[path = "api_bench/args.rs"]
mod args;
#[path = "api_bench/client.rs"]
mod client;
#[path = "api_bench/concurrent.rs"]
mod concurrent;
#[path = "api_bench/measurement.rs"]
mod measurement;

use args::{Args, Mode};
use client::ApiResult;
use inference_engine::{GenerationOptions, Model};
use inference_server::{self as server, Server, ServerConfig};
use measurement::{Sample, compare, direct, fingerprint};
use std::{error::Error, net::TcpListener};

const HISTORY: [(&str, &str); 1] = [("Write the first numbered item.", "1. one")];

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse(std::env::args().skip(1))?;
    if args.concurrent {
        return concurrent::run(&args);
    }
    let model = std::sync::Arc::new(Model::load_on(&args.model, args.profile.device())?);
    if !model.supports_chat() || args.context > model.context_limit() {
        return Err("checkpoint lacks the requested verified chat context".into());
    }
    let prompt = args.prompt(&model)?;
    let history: &[(&str, &str)] = if args.mode == Mode::History {
        &HISTORY
    } else {
        &[]
    };
    let options = GenerationOptions {
        max_new_tokens: args.output_tokens,
        ..Default::default()
    };
    let listener = server::bind(0)?;
    let mut server = Server::new(
        model.clone(),
        ServerConfig {
            model_id: "api-bench".into(),
            context: args.context,
            generation: options,
        },
    )?;
    println!(
        "stage,pair,order,path,profile,mode,user_text_tokens,input_tokens,output_tokens,cached_tokens,visible_chunks,ttft_ms,elapsed_ms,visible_interval_ms,output_ids_minus_one_per_visible_interval_s,ids_fingerprint,text_fingerprint,cuda_peak_bytes"
    );
    let mut ttft_deltas = Vec::new();
    let mut elapsed_deltas = Vec::new();
    for pair in 0..args.warmups + args.pairs {
        let stage = if pair < args.warmups {
            "warmup"
        } else {
            "measure"
        };
        let number = if stage == "warmup" {
            pair + 1
        } else {
            pair + 1 - args.warmups
        };
        let direct_first = pair % 2 == 0;
        let order = if direct_first { "AB" } else { "BA" };
        let (native, api) = if direct_first {
            let native = direct(&model, history, &prompt, options, args.context)?;
            let api = api_sample(&mut server, &listener, &args, history, &prompt)?;
            (native, api)
        } else {
            let api = api_sample(&mut server, &listener, &args, history, &prompt)?;
            let native = direct(&model, history, &prompt, options, args.context)?;
            (native, api)
        };
        compare(args.mode, &native, &api)?;
        if stage == "measure" {
            ttft_deltas.push((api.sample.ttft.as_secs_f64() - native.ttft.as_secs_f64()) * 1_000.0);
            elapsed_deltas
                .push((api.sample.elapsed.as_secs_f64() - native.elapsed.as_secs_f64()) * 1_000.0);
        }
        let peak = model.device_memory()?.map(|memory| memory.peak_allocated);
        let user_tokens = model.tokenizer().encode(&prompt)?.len();
        for (path, sample) in [("direct", &native), ("api", &api.sample)] {
            emit(stage, number, order, path, &args, user_tokens, sample, peak);
        }
    }
    eprintln!(
        "median_paired_api_minus_direct_ttft_ms={:.3} median_paired_api_minus_direct_elapsed_ms={:.3}",
        median(&mut ttft_deltas),
        median(&mut elapsed_deltas)
    );
    Ok(())
}

fn api_sample(
    server: &mut Server,
    listener: &TcpListener,
    args: &Args,
    history: &[(&str, &str)],
    user: &str,
) -> Result<ApiResult, Box<dyn Error>> {
    let body = client::responses_body(history, user, args.output_tokens);
    let response = client::request(server, listener, "POST", "/v1/responses", Some(&body), true)?;
    ApiResult::from_response(response, args.mode)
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

#[allow(clippy::too_many_arguments)]
fn emit(
    stage: &str,
    pair: usize,
    order: &str,
    path: &str,
    args: &Args,
    prompt_tokens: usize,
    sample: &Sample,
    peak: Option<usize>,
) {
    let interval = sample.decode_interval().map(|d| d.as_secs_f64() * 1_000.0);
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
        sample.ttft.as_secs_f64() * 1_000.0,
        sample.elapsed.as_secs_f64() * 1_000.0,
        interval.map(|n| format!("{n:.3}")).unwrap_or_default(),
        rate.map(|n| format!("{n:.3}")).unwrap_or_default(),
        ids.map(|n| format!("{n:016x}")).unwrap_or_default(),
        fingerprint(sample.text.as_bytes()),
        peak.map(|n| n.to_string()).unwrap_or_default()
    );
}
