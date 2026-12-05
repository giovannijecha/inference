//! Reproducible, single-thread CPU workloads for the same path as `inference run`.
#![deny(unsafe_op_in_unsafe_fn)]

#[path = "cpu_bench/args.rs"]
mod args;
#[path = "cpu_bench/os.rs"]
mod os;
#[path = "cpu_bench/reference.rs"]
mod reference;

use inference_core::{CpuKernel, GenerationEvent, Model};
use std::{env, io, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const HEADER: &str = "engine,repeat,cpu,context,prompt_tokens,new_tokens,load_ms,tokenize_ms,prefill_ms,ttft_ms,decode_ms,decode_tok_s,resident_bytes,peak_resident_bytes,input_id_fingerprint,output_ids";
const WARMUP: &str = "The capital of Italy is";

struct Workload {
    text: String,
    ids: Vec<u32>,
}

fn workload(model: &Model, length: usize) -> Result<Workload> {
    let corpus: String = (0..96).map(|i| format!(
        "Entry {i}: In the archive, numbered drawers hold letters, maps, and notes for the next traveler.\n"
    )).collect();
    let tokenizer = model.tokenizer();
    let corpus = tokenizer.encode(&corpus)?;
    // All source text is ASCII. The complete visible text must re-encode to
    // the requested length; the reference independently tokenizes it too.
    for used in length.saturating_sub(12)..=length.min(corpus.len()) {
        let mut text = tokenizer.decode(&corpus[..used])?;
        text.push_str("\n\n");
        text.push_str(WARMUP);
        let ids = tokenizer.encode(&text)?;
        if ids.len() == length {
            return Ok(Workload { text, ids });
        }
    }
    Err(io::Error::other(format!(
        "cannot construct an exact {length}-token prompt from the fixed corpus"
    ))
    .into())
}

struct Sample<'a> {
    engine: &'a str,
    repeat: usize,
    cpu: usize,
    context: usize,
    prompt: &'a [u32],
    ids: Vec<u32>,
    load_ms: f64,
    tokenize_ms: f64,
    prefill_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    memory: os::Memory,
}

impl Sample<'_> {
    fn print(&self) {
        let ids = self
            .ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        let tok_s = self.ids.len().saturating_sub(1) as f64 * 1000.0 / self.decode_ms;
        println!(
            "{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{:016x},{}",
            self.engine,
            self.repeat,
            self.cpu,
            self.context,
            self.prompt.len(),
            self.ids.len(),
            self.load_ms,
            self.tokenize_ms,
            self.prefill_ms,
            self.ttft_ms,
            self.decode_ms,
            tok_s,
            self.memory.resident,
            self.memory.peak_resident,
            fingerprint(self.prompt),
            ids
        );
    }
}

fn fingerprint(tokens: &[u32]) -> u64 {
    tokens
        .iter()
        .copied()
        .flat_map(u32::to_le_bytes)
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        })
}

fn ms(start: Instant, end: Instant) -> f64 {
    (end - start).as_secs_f64() * 1000.0
}

fn native_sample<'a>(
    args: &args::Args,
    model: &Model,
    work: &'a Workload,
    repeat: usize,
    load_ms: f64,
) -> Result<Sample<'a>> {
    let start = Instant::now();
    let prompt = model.tokenizer().encode(&work.text)?;
    let tokenize_ms = ms(start, Instant::now());
    if prompt != work.ids {
        return Err(io::Error::other("native tokenization changed").into());
    }
    #[cfg(feature = "cpu-timing")]
    inference_core::cpu_timing::take_projections();
    let start = Instant::now();
    let mut prefill_start = start;
    let mut prefill_end = start;
    let mut first = None;
    let mut last = start;
    #[cfg(feature = "cpu-timing")]
    let mut prefill_stats = inference_core::cpu_timing::Projections::default();
    let result = model.generate_ids(&prompt, args.new_tokens, args.context, |event| {
        let now = Instant::now();
        match event {
            GenerationEvent::PrefillStarted => prefill_start = now,
            GenerationEvent::PrefillFinished => {
                prefill_end = now;
                #[cfg(feature = "cpu-timing")]
                {
                    prefill_stats = inference_core::cpu_timing::take_projections();
                }
            }
            GenerationEvent::Token(_) => {
                first.get_or_insert(now);
                last = now;
            }
        }
    })?;
    if result.tokens.len() != args.new_tokens {
        return Err(io::Error::other(format!(
            "native engine emitted {} of {} requested tokens",
            result.tokens.len(),
            args.new_tokens
        ))
        .into());
    }
    let first = first.ok_or_else(|| io::Error::other("native first token was not observed"))?;
    #[cfg(feature = "cpu-timing")]
    {
        let decode_stats = inference_core::cpu_timing::take_projections();
        for (phase, elapsed, stats) in [
            ("prefill", ms(prefill_start, prefill_end), prefill_stats),
            ("decode", ms(first, last), decode_stats),
        ] {
            eprintln!(
                "projection_profile prefix={} repeat={} phase={phase} loop_ms={elapsed:.6} calls={} q8_ms={:.6} f32_ms={:.6} activation_prep_ms={:.6}",
                prompt.len(),
                repeat,
                stats.calls,
                stats.q8.as_secs_f64() * 1000.0,
                stats.f32.as_secs_f64() * 1000.0,
                stats.activation_preparation.as_secs_f64() * 1000.0
            );
        }
    }
    Ok(Sample {
        engine: match args.kernel {
            CpuKernel::Scalar => "native-scalar",
            CpuKernel::Avx2 => "native-avx2",
            CpuKernel::Avx2Batch => "native-avx2-batch",
            CpuKernel::Avx2Wide => "native-avx2-wide",
            CpuKernel::VnniPrecise => "native-vnni-precise",
            CpuKernel::Avx2Packed => "native-avx2-packed",
        },
        repeat,
        cpu: args.cpu,
        context: args.context,
        prompt: &work.ids,
        ids: result.tokens,
        load_ms,
        tokenize_ms,
        prefill_ms: ms(prefill_start, prefill_end),
        ttft_ms: ms(start, first),
        decode_ms: ms(first, last),
        memory: os::memory(std::process::id())?,
    })
}

fn main() -> Result<()> {
    let Some(args) = args::Args::parse(env::args_os().skip(1))? else {
        println!("{}", args::USAGE);
        return Ok(());
    };
    if cfg!(feature = "cpu-timing") && args.reference.is_some() {
        return Err(io::Error::other(
            "use a non-instrumented build for reference performance comparisons",
        )
        .into());
    }
    os::pin(args.cpu)?;
    if let Some(executable) = &args.reference {
        reference::require_build(executable)?;
    }
    let started = Instant::now();
    let model = Model::load_with_kernel(&args.model, args.kernel)?;
    let load_ms = ms(started, Instant::now());
    if args.context > model.context_limit() {
        return Err(
            io::Error::other(format!("model context limit: {}", model.context_limit())).into(),
        );
    }
    let workloads = args
        .prompts
        .iter()
        .map(|&len| workload(&model, len))
        .collect::<Result<Vec<_>>>()?;
    model.generate(WARMUP, 2, args.context)?;
    let warmup = model.tokenizer().encode(WARMUP)?;
    println!("{HEADER}");
    let mut expected = Vec::with_capacity(workloads.len());
    for work in &workloads {
        let mut ids = None;
        for repeat in 1..=args.repeat {
            let sample = native_sample(&args, &model, work, repeat, load_ms)?;
            if let Some(first) = &ids {
                if first != &sample.ids {
                    return Err(io::Error::other("non-deterministic native generation").into());
                }
            } else {
                ids = Some(sample.ids.clone());
            }
            sample.print();
        }
        expected.push(ids.expect("at least one repetition"));
    }
    drop(model);
    if let Some(executable) = &args.reference {
        let external = reference::Reference::start(executable, &args.model, args.context)?;
        os::verify(external.pid(), args.cpu)?;
        if warmup != external.tokenize(WARMUP)? {
            return Err(io::Error::other("reference warmup tokenization mismatch").into());
        }
        external.run(&warmup, 2)?;
        for (work, ids) in workloads.iter().zip(expected) {
            for repeat in 1..=args.repeat {
                let tokenize = Instant::now();
                let token_ids = external.tokenize(&work.text)?;
                let tokenize_ms = ms(tokenize, Instant::now());
                if token_ids != work.ids {
                    return Err(io::Error::other(format!(
                        "reference tokenization mismatch at {} input tokens",
                        work.ids.len()
                    ))
                    .into());
                }
                let sample = external.run(&token_ids, args.new_tokens)?;
                if !sample.decode_ms.is_finite() || sample.decode_ms <= 0.0 {
                    return Err(io::Error::other(
                        "reference did not time distinct generated events",
                    )
                    .into());
                }
                if sample.prompt_tokens != work.ids.len() || sample.ids != ids {
                    return Err(io::Error::other(format!("reference mismatch: actual prompt {}, expected {}; output {:?}, expected {:?}", sample.prompt_tokens, work.ids.len(), sample.ids, ids)).into());
                }
                Sample {
                    engine: "llama.cpp-b12973",
                    repeat,
                    cpu: args.cpu,
                    context: args.context,
                    prompt: &work.ids,
                    ids: sample.ids,
                    load_ms: external.startup_ms(),
                    tokenize_ms,
                    prefill_ms: sample.prompt_ms,
                    ttft_ms: sample.ttft_ms,
                    decode_ms: sample.decode_ms,
                    memory: os::memory(external.pid())?,
                }
                .print();
            }
        }
    }
    Ok(())
}
