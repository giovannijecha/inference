use std::time::Instant;

#[cfg(feature = "cuda-timing")]
use inference_engine::cuda_timing::{self, KernelTiming};
use inference_engine::{DecodeMode, DecodeStep, DeviceMemory, Model, Session};

use super::{
    OUTPUT_IDS, SHAPES, SINGLE_SHAPES, Shape, VerifyResult, fingerprint, inputs, milliseconds,
    require, winner,
};

#[derive(Clone, Copy)]
enum Mode {
    Serial,
    Cohort,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Cohort => "cohort",
        }
    }
}

struct Trial {
    ids: Vec<Vec<u32>>,
    id_times_ms: Vec<Vec<f64>>,
    prefill_ms: Vec<f64>,
    decode_ms: f64,
    first_step_ms: f64,
    steady_ms: f64,
    memory: Option<DeviceMemory>,
    #[cfg(feature = "cuda-timing")]
    steady_kernels: Vec<KernelTiming>,
}

fn advance(
    model: &Model,
    sessions: &mut [Session<'_>],
    pending: &mut [u32],
    ids: &mut [Vec<u32>],
    id_times_ms: &mut [Vec<f64>],
    starts: &[Instant],
    mode: Mode,
) -> VerifyResult<()> {
    match mode {
        Mode::Serial => {
            for (lane, session) in sessions.iter_mut().enumerate() {
                let mut step = [DecodeStep::new(session, pending[lane], DecodeMode::Greedy)];
                model.decode_batch(&mut step)?;
                let next = step[0].selected().ok_or("missing serial selected ID")?;
                ids[lane].push(next);
                id_times_ms[lane].push(milliseconds(starts[lane].elapsed()));
                pending[lane] = next;
            }
        }
        Mode::Cohort => {
            let mut steps = sessions
                .iter_mut()
                .zip(pending.iter())
                .map(|(session, &token)| DecodeStep::new(session, token, DecodeMode::Greedy))
                .collect::<Vec<_>>();
            model.decode_batch(&mut steps)?;
            for (lane, step) in steps.iter().enumerate() {
                let next = step.selected().ok_or("missing cohort selected ID")?;
                ids[lane].push(next);
                id_times_ms[lane].push(milliseconds(starts[lane].elapsed()));
                pending[lane] = next;
            }
        }
    }
    Ok(())
}

fn trial(model: &Model, shape: Shape, count: usize, mode: Mode) -> VerifyResult<Trial> {
    let prompts = inputs(model, shape, count)?;
    let mut sessions = (0..count)
        .map(|_| model.session(shape.capacity))
        .collect::<inference_engine::Result<Vec<_>>>()?;
    let mut ids = vec![Vec::with_capacity(OUTPUT_IDS); count];
    let mut id_times_ms = vec![Vec::with_capacity(OUTPUT_IDS); count];
    let mut prefill_ms = Vec::with_capacity(count);
    let mut starts = Vec::with_capacity(count);
    let mut pending = Vec::with_capacity(count);
    for (lane, (session, prompt)) in sessions.iter_mut().zip(&prompts).enumerate() {
        let start = Instant::now();
        let first = winner(session.prefill(prompt)?);
        let elapsed = milliseconds(start.elapsed());
        starts.push(start);
        prefill_ms.push(elapsed);
        ids[lane].push(first);
        id_times_ms[lane].push(elapsed);
        pending.push(first);
    }
    let decode_start = Instant::now();
    // Fresh sessions may receive a recycled workspace or capture a new graph.
    // Charge that first decode of every lane separately from steady work.
    advance(
        model,
        &mut sessions,
        &mut pending,
        &mut ids,
        &mut id_times_ms,
        &starts,
        mode,
    )?;
    let first_step_ms = milliseconds(decode_start.elapsed());
    #[cfg(feature = "cuda-timing")]
    let _ = cuda_timing::take();
    let steady_start = Instant::now();
    for _ in 2..OUTPUT_IDS {
        advance(
            model,
            &mut sessions,
            &mut pending,
            &mut ids,
            &mut id_times_ms,
            &starts,
            mode,
        )?;
    }
    let steady_ms = milliseconds(steady_start.elapsed());
    let decode_ms = milliseconds(decode_start.elapsed());
    #[cfg(feature = "cuda-timing")]
    let steady_kernels = cuda_timing::take();
    require(
        ids.iter().all(|lane| lane.len() == OUTPUT_IDS),
        "incomplete fixed decode",
    )?;
    Ok(Trial {
        ids,
        id_times_ms,
        prefill_ms,
        decode_ms,
        first_step_ms,
        steady_ms,
        memory: model.device_memory()?,
        #[cfg(feature = "cuda-timing")]
        steady_kernels,
    })
}

fn compare(serial: &Trial, cohort: &Trial) -> VerifyResult<()> {
    require(
        serial.ids.len() == cohort.ids.len(),
        "cohort lane count changed",
    )?;
    for (lane, (left, right)) in serial.ids.iter().zip(&cohort.ids).enumerate() {
        if left != right {
            let first = left
                .iter()
                .zip(right)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!(
                "decode ID mismatch lane={lane} output={first} serial={} cohort={}",
                left[first], right[first]
            )
            .into());
        }
    }
    Ok(())
}

fn report(shape: Shape, count: usize, repetition: usize, warmup: bool, mode: Mode, run: &Trial) {
    let output = count * (OUTPUT_IDS - 1);
    let steady_output = count * (OUTPUT_IDS - 2);
    let rate = output as f64 / (run.decode_ms / 1_000.0);
    let steady_rate = steady_output as f64 / (run.steady_ms / 1_000.0);
    println!(
        "batch shape={} capacity={} lanes={} repetition={} warmup={} mode={} decode_63_ms={:.3} first_step_setup_ms={:.3} steady_62_ms={:.3} decode_ids={} decode_ids_s={rate:.3} steady_ids={} steady_ids_s={steady_rate:.3}",
        shape.name,
        shape.capacity,
        count,
        repetition,
        warmup,
        mode.name(),
        run.decode_ms,
        run.first_step_ms,
        run.steady_ms,
        output,
        steady_output,
    );
    if let Some(memory) = run.memory {
        println!(
            "  memory_owned={} memory_peak={} device_free={} device_total={}",
            memory.allocated, memory.peak_allocated, memory.free, memory.total
        );
    }
    #[cfg(feature = "cuda-timing")]
    {
        let total_device_ms: f64 = run
            .steady_kernels
            .iter()
            .map(|timing| timing.device_ms)
            .sum();
        println!("  intrusive_cuda_timing=true steady_kernel_device_ms={total_device_ms:.3}");
        for timing in &run.steady_kernels {
            println!(
                "    kernel={} calls={} device_ms={:.3} wall_ms={:.3}",
                timing.name, timing.calls, timing.device_ms, timing.wall_ms
            );
        }
    }
    for (lane, ids) in run.ids.iter().enumerate() {
        let times = run.id_times_ms[lane]
            .iter()
            .map(|ms| format!("{ms:.3}"))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "  lane={lane} input={} prefill_ms={:.3} ttft_ms={:.3} last_id_ms={:.3} output_ids={} fingerprint={:016x}",
            shape.positions[lane % 2],
            run.prefill_ms[lane],
            run.id_times_ms[lane][0],
            run.id_times_ms[lane][OUTPUT_IDS - 1],
            OUTPUT_IDS,
            fingerprint(ids)
        );
        if !warmup {
            println!("    ids={ids:?}");
            println!("    id_times_ms={times}");
        }
    }
}

fn pair(
    model: &Model,
    shape: Shape,
    count: usize,
    repetition: usize,
    warmup: bool,
    cohort_first: bool,
) -> VerifyResult<()> {
    let order = if cohort_first {
        [Mode::Cohort, Mode::Serial]
    } else {
        [Mode::Serial, Mode::Cohort]
    };
    println!(
        "batch_pair shape={} lanes={} repetition={} warmup={} order={},{}",
        shape.name,
        count,
        repetition,
        warmup,
        order[0].name(),
        order[1].name()
    );
    let first = trial(model, shape, count, order[0])?;
    let second = trial(model, shape, count, order[1])?;
    let (serial, cohort) = if cohort_first {
        (&second, &first)
    } else {
        (&first, &second)
    };
    compare(serial, cohort)?;
    report(shape, count, repetition, warmup, order[0], &first);
    report(shape, count, repetition, warmup, order[1], &second);
    println!(
        "  aggregate_speedup_63={:.4} steady_speedup_62={:.4}",
        serial.decode_ms / cohort.decode_ms,
        serial.steady_ms / cohort.steady_ms,
    );
    Ok(())
}

pub(super) fn run(
    model: &Model,
    repetitions: usize,
    warmups: usize,
    reverse: bool,
) -> VerifyResult<()> {
    for shape in SINGLE_SHAPES {
        run_shape(model, shape, 1, repetitions, warmups, reverse)?;
    }
    for shape in SHAPES {
        for count in [2, 4, 8] {
            run_shape(model, shape, count, repetitions, warmups, reverse)?;
        }
    }
    Ok(())
}

fn run_shape(
    model: &Model,
    shape: Shape,
    count: usize,
    repetitions: usize,
    warmups: usize,
    reverse: bool,
) -> VerifyResult<()> {
    for index in 0..warmups {
        pair(model, shape, count, index, true, reverse ^ (index % 2 == 1))?;
    }
    for index in 0..repetitions {
        pair(
            model,
            shape,
            count,
            index,
            false,
            reverse ^ (index % 2 == 1),
        )?;
    }
    Ok(())
}
