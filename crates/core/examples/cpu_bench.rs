//! Reproducible, single-thread CPU workloads for the same path as `inference run`.
#![deny(unsafe_op_in_unsafe_fn)]

#[path = "cpu_bench/args.rs"]
mod args;
#[path = "cpu_bench/os.rs"]
mod os;
#[path = "cpu_bench/reference.rs"]
mod reference;

use inference_core::{CpuKernel, CudaCompute, Device, DeviceMemory, GenerationEvent, Model};
use std::{
    env, io,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// CUDA allocated/peak are owned by this model; free/total sample the entire device
// after the request. Empty fields mean no native CUDA accounting is available.
const HEADER: &str = "engine,repeat,cpu,context,prompt_tokens,new_tokens,load_ms,tokenize_ms,prefill_ms,ttft_ms,decode_ms,decode_tok_s,resident_bytes,peak_resident_bytes,input_id_fingerprint,output_ids,cuda_allocated_bytes,cuda_peak_allocated_bytes,cuda_free_bytes,cuda_total_bytes,threads,affinity";
const WARMUP: &str = "The capital of Italy is";

fn phase_utc(name: &str) {
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time predates the Unix epoch");
    eprintln!(
        "bench_phase_utc,{name},{}.{:09}",
        time.as_secs(),
        time.subsec_nanos()
    );
}

fn sample_utc(engine: &str, prompt: usize, repeat: usize, edge: &str) {
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time predates the Unix epoch");
    eprintln!(
        "bench_sample_utc,{engine},{prompt},{repeat},{edge},{}.{:09}",
        time.as_secs(),
        time.subsec_nanos()
    );
}

fn cuda_idle(milliseconds: usize, stage: &str) {
    if milliseconds != 0 {
        eprintln!("bench_idle_ms,{stage},{milliseconds}");
        std::thread::sleep(std::time::Duration::from_millis(milliseconds as u64));
    }
}

struct Workload {
    text: String,
    ids: Vec<u32>,
}

fn workload(model: &Model, length: usize) -> Result<Workload> {
    let corpus: String = (0..96.max(length.div_ceil(12))).map(|i| format!(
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
    engine: String,
    repeat: usize,
    cpu: Option<usize>,
    context: usize,
    prompt: &'a [u32],
    ids: Vec<u32>,
    load_ms: f64,
    tokenize_ms: f64,
    prefill_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    memory: os::Memory,
    device_memory: Option<DeviceMemory>,
    threads: Option<usize>,
    affinity: String,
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
        // Owned CUDA buffers and whole-device free/total are separate measures.
        let cuda = self.device_memory.map_or_else(
            || ",,,".to_owned(),
            |memory| {
                format!(
                    "{},{},{},{}",
                    memory.allocated, memory.peak_allocated, memory.free, memory.total
                )
            },
        );
        println!(
            "{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{:016x},{},{},{},{}",
            self.engine,
            self.repeat,
            self.cpu
                .map_or_else(|| "all".to_owned(), |cpu| cpu.to_string()),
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
            ids,
            cuda,
            self.threads
                .map_or_else(String::new, |threads| threads.to_string()),
            self.affinity,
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
    #[cfg(feature = "cuda-timing")]
    {
        inference_core::cuda_timing::take();
        inference_core::cuda_timing::take_transfers();
    }
    let start = Instant::now();
    let mut prefill_start = start;
    let mut prefill_end = start;
    let mut first = None;
    let mut last = start;
    #[cfg(feature = "cpu-timing")]
    let mut prefill_stats = inference_core::cpu_timing::Projections::default();
    #[cfg(feature = "cuda-timing")]
    let mut cuda_prefill = (
        Vec::new(),
        inference_core::cuda_timing::Transfers::default(),
    );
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
                #[cfg(feature = "cuda-timing")]
                {
                    cuda_prefill = (
                        inference_core::cuda_timing::take(),
                        inference_core::cuda_timing::take_transfers(),
                    );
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
                "projection_profile prefix={} repeat={} phase={phase} loop_ms={elapsed:.6} calls={} q8_ms={:.6} f32_ms={:.6} activation_prep_ms={:.6} attention_ms={:.6}",
                prompt.len(),
                repeat,
                stats.calls,
                stats.q8.as_secs_f64() * 1000.0,
                stats.f32.as_secs_f64() * 1000.0,
                stats.activation_preparation.as_secs_f64() * 1000.0,
                stats.attention.as_secs_f64() * 1000.0
            );
        }
    }
    #[cfg(feature = "cuda-timing")]
    {
        let cuda_decode = (
            inference_core::cuda_timing::take(),
            inference_core::cuda_timing::take_transfers(),
        );
        for (phase, elapsed, (stats, transfers)) in [
            ("prefill", ms(prefill_start, prefill_end), cuda_prefill),
            ("decode", ms(first, last), cuda_decode),
        ] {
            eprintln!(
                "cuda_transfers prefix={} repeat={repeat} phase={phase} upload_calls={} upload_bytes={} download_calls={} download_bytes={}",
                prompt.len(),
                transfers.upload_calls,
                transfers.upload_bytes,
                transfers.download_calls,
                transfers.download_bytes
            );
            for kernel in stats {
                eprintln!(
                    "cuda_profile prefix={} repeat={} phase={phase} loop_ms={elapsed:.6} kernel={} calls={} device_ms={:.6} wall_ms={:.6}",
                    prompt.len(),
                    repeat,
                    kernel.name,
                    kernel.calls,
                    kernel.device_ms,
                    kernel.wall_ms
                );
            }
        }
    }
    Ok(Sample {
        engine: match args.device() {
            Device::Cpu(CpuKernel::Scalar) => "native-scalar".to_owned(),
            Device::Cpu(CpuKernel::Avx2) => "native-avx2".to_owned(),
            Device::Cpu(CpuKernel::Avx2Batch) => "native-avx2-batch".to_owned(),
            Device::Cpu(CpuKernel::Avx2Wide) => "native-avx2-wide".to_owned(),
            Device::Cpu(CpuKernel::VnniPrecise) => "native-vnni-precise".to_owned(),
            Device::Cpu(CpuKernel::Avx2Packed) => "native-avx2-packed".to_owned(),
            Device::Cuda {
                ordinal,
                compute: CudaCompute::F32,
            } => format!("native-cuda{ordinal}"),
            Device::Cuda { ordinal, compute } => format!("native-cuda{ordinal}-{}", compute.name()),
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
        device_memory: model.device_memory()?,
        threads: Some(args.threads.unwrap_or(1)),
        affinity: args
            .affinity
            .as_ref()
            .map(|list| {
                list.iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default(),
    })
}

fn main() -> Result<()> {
    let Some(args) = args::Args::parse(env::args_os().skip(1))? else {
        println!("{}", args::USAGE);
        return Ok(());
    };
    if (cfg!(feature = "cpu-timing") || cfg!(feature = "cuda-timing")) && args.reference.is_some() {
        return Err(io::Error::other(
            "use a non-instrumented build for reference performance comparisons",
        )
        .into());
    }
    if let Some(cpu) = args.cpu {
        os::pin(cpu)?;
    }
    if let Some(executable) = &args.reference {
        reference::require_build(executable)?;
    }
    if args.cuda.is_some() {
        cuda_idle(args.cuda_idle_ms, "native_before_load");
    }
    phase_utc("native_start");
    let started = Instant::now();
    let model = match args.cpu_config() {
        Some(config) => Model::load_cpu(&args.model, config)?,
        None => Model::load_on(&args.model, args.device())?,
    };
    let load_ms = ms(started, Instant::now());
    #[cfg(feature = "cuda-timing")]
    {
        let t = inference_core::cuda_timing::take_transfers();
        eprintln!(
            "cuda_transfers phase=load upload_calls={} upload_bytes={} download_calls={} download_bytes={}",
            t.upload_calls, t.upload_bytes, t.download_calls, t.download_bytes
        );
    }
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
    let warmup_ids = model.generate(WARMUP, 2, args.context)?.tokens;
    let warmup = model.tokenizer().encode(WARMUP)?;
    println!("{HEADER}");
    let mut expected = Vec::with_capacity(workloads.len());
    for work in &workloads {
        let mut ids = None;
        if args.cuda.is_some() {
            cuda_idle(args.cuda_idle_ms, "native_before_shape");
            // Warm the fixed shape as well as the initial short sequence.
            // Both engines do this outside all recorded timing intervals.
            for _ in 0..args.cuda_warmups {
                let warm = model.generate_ids(&work.ids, args.new_tokens, args.context, |_| {})?;
                if warm.tokens.len() != args.new_tokens
                    || ids.as_ref().is_some_and(|first| first != &warm.tokens)
                {
                    return Err(io::Error::other(
                        "incomplete or non-deterministic native shape warmup",
                    )
                    .into());
                }
                ids.get_or_insert(warm.tokens);
            }
        }
        for repeat in 1..=args.repeat {
            if args.cuda.is_some() {
                sample_utc("native", work.ids.len(), repeat, "start");
            }
            let sample = native_sample(&args, &model, work, repeat, load_ms)?;
            if args.cuda.is_some() {
                sample_utc("native", work.ids.len(), repeat, "end");
            }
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
    phase_utc("native_end");
    if let Some(executable) = &args.reference {
        if args.cuda.is_some() {
            // Let the whole-device sampler observe an unloaded baseline.
            // This idle gap is outside every request and load measurement.
            cuda_idle(args.cuda_idle_ms.max(750), "reference_before_load");
        }
        phase_utc("reference_start");
        let external =
            reference::Reference::start(executable, &args.model, args.context, args.device())?;
        if let Some(cpu) = args.cpu {
            os::verify(external.pid(), cpu)?;
        }
        if warmup != external.tokenize(WARMUP)? {
            return Err(io::Error::other("reference warmup tokenization mismatch").into());
        }
        if external.run(&warmup, 2)?.ids != warmup_ids {
            return Err(io::Error::other("reference warmup output mismatch").into());
        }
        for (work, ids) in workloads.iter().zip(expected) {
            if args.cuda.is_some() {
                cuda_idle(args.cuda_idle_ms, "reference_before_shape");
                for _ in 0..args.cuda_warmups {
                    let warm = external.run(&work.ids, args.new_tokens)?;
                    if warm.prompt_tokens != work.ids.len() || warm.ids != ids {
                        return Err(io::Error::other("reference shape warmup mismatch").into());
                    }
                }
            }
            for repeat in 1..=args.repeat {
                if args.cuda.is_some() {
                    sample_utc("reference", work.ids.len(), repeat, "start");
                }
                let tokenize = Instant::now();
                let token_ids = external.tokenize(&work.text)?;
                let tokenize_ms = ms(tokenize, Instant::now());
                if token_ids != work.ids {
                    return Err(io::Error::other(format!(
                        "reference tokenization mismatch at {} input tokens: native fingerprint {:016x}, reference fingerprint {:016x}",
                        work.ids.len(), fingerprint(&work.ids), fingerprint(&token_ids)
                    ))
                    .into());
                }
                let sample = external.run(&token_ids, args.new_tokens)?;
                if args.cuda.is_some() {
                    sample_utc("reference", work.ids.len(), repeat, "end");
                }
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
                    engine: match args.device() {
                        Device::Cpu(_) => "llama.cpp-b12973".to_owned(),
                        Device::Cuda { ordinal, .. } => format!("llama.cpp-b12973-cuda{ordinal}"),
                    },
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
                    device_memory: None,
                    threads: None,
                    affinity: String::new(),
                }
                .print();
            }
        }
        drop(external);
        phase_utc("reference_end");
    }
    Ok(())
}
