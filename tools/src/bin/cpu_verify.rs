//! Trained-checkpoint numerical checks, separate from the timing workload.

#[path = "../bench/os.rs"]
mod os;

use inference_engine::{CpuConfig, CpuKernel, CudaCompute, Device, Model};
use std::{env, fs, io, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const WINDOW: [(usize, u32); 4] = [(255, 1131), (256, 34), (257, 529), (260, 20)];
// Use the existing equivalent-kernel model tolerance at the sliding-window
// checkpoints. The short-case full-logit ceiling is the measured maximum of
// the verified AVX2 baseline, which previously only checked the short IDs.
const TOLERANCE: f32 = 3e-5;
const SHORT_BASELINE_MAX: f32 = 4.088_878_6e-5;
// Predeclared CUDA full-logit limit with unchanged F32 state/activations.
// Parallel F32 reductions need not preserve scalar addition order.
const CUDA_TOLERANCE: f32 = 1e-4;
// The explicit two-component activation profile is approximate. Full logits
// and tile invariance have independent bounds; the reference-gap checker also
// requires both max and mean error no worse than the pinned external engine.
const BALANCED_LOGIT_TOLERANCE: f32 = 5e-2;
const BALANCED_TILE_TOLERANCE: f32 = 5e-2;

struct Oracle<'a> {
    root: &'a Path,
    kernel: &'a str,
}

impl Oracle<'_> {
    fn cuda(&self) -> bool {
        self.kernel == "cuda" || self.kernel.starts_with("cuda-")
    }

    fn path(&self, kernel: &str, label: &str) -> std::path::PathBuf {
        self.root.join(format!("{kernel}-{label}.f32"))
    }

    fn scores(&self, label: &str, logits: &[f32], expected: Option<u32>) -> Result<u32> {
        let id = winner(logits);
        if expected.is_some_and(|expected| expected != id) {
            return Err(io::Error::other(format!("{label}: unexpected next ID {id}")).into());
        }
        let mut error = 0.0_f32;
        if self.kernel != "scalar" {
            let bytes = fs::read(self.path("scalar", label))?;
            if bytes.len() != logits.len() * 4 {
                return Err(io::Error::other("scalar logit count differs").into());
            }
            let control: Vec<_> = bytes
                .chunks_exact(4)
                .map(|raw| f32::from_le_bytes(raw.try_into().unwrap()))
                .collect();
            error = logits
                .iter()
                .zip(&control)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0, f32::max);
            let packed_bits_differ = self.kernel == "avx2-packed"
                && logits
                    .iter()
                    .zip(&control)
                    .any(|(actual, expected)| actual.to_bits() != expected.to_bits());
            if control.iter().any(|score| !score.is_finite())
                || id != winner(&control)
                || packed_bits_differ
                || if self.cuda() {
                    // The explicit approximate profiles produce full logits
                    // for a separate, independently measured quality gate.
                    // The strict F32 CUDA limit remains unchanged.
                    error
                        > if self.kernel == "cuda" {
                            CUDA_TOLERANCE
                        } else {
                            BALANCED_LOGIT_TOLERANCE
                        }
                } else {
                    (label.starts_with("window-") && error >= TOLERANCE)
                        || (label.starts_with("short-") && error > SHORT_BASELINE_MAX)
                }
            {
                return Err(io::Error::other(format!(
                    "{label}: ID {id} vs {}, max absolute logit error {error:.8e}",
                    winner(&control)
                ))
                .into());
            }
        }
        if logits.iter().any(|score| !score.is_finite()) {
            return Err(io::Error::other("non-finite logits").into());
        }
        let bytes: Vec<_> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(self.path(self.kernel, label), bytes)?;
        let runner_up = logits
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != id as usize)
            .map(|(_, &v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        println!(
            "{label}: next={id}, logits={}, max_abs={error:.8e}, margin={:.8e}",
            logits.len(),
            logits[id as usize] - runner_up
        );
        Ok(id)
    }

    fn check_crossing(&self, label: &str, before: &[u8]) -> Result<()> {
        let after = fs::read(self.path(self.kernel, label))?;
        let same = if self.cuda() {
            let error = before
                .chunks_exact(4)
                .zip(after.chunks_exact(4))
                .map(|(a, b)| {
                    let (a, b) = (
                        f32::from_le_bytes(a.try_into().unwrap()),
                        f32::from_le_bytes(b.try_into().unwrap()),
                    );
                    (a - b).abs()
                })
                .fold(0.0_f32, f32::max);
            println!("{label}: crossing max_abs={error:.8e}");
            before.len() == after.len()
                && error
                    <= if self.kernel == "cuda" {
                        CUDA_TOLERANCE
                    } else {
                        BALANCED_TILE_TOLERANCE
                    }
        } else {
            before == after
        };
        if !same {
            return Err(io::Error::other(format!("crossing tile changed {label}")).into());
        }
        Ok(())
    }
}

fn winner(logits: &[f32]) -> u32 {
    let mut id = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[id] {
            id = i;
        }
    }
    id as u32
}

fn window(model: &Model, oracle: &Oracle<'_>) -> Result<()> {
    let corpus: String = (0..32)
        .map(|i| format!("Entry {i}: In the archive, numbered drawers hold letters, maps, and notes for the next traveler.\n"))
        .collect();
    let ids = model.tokenizer().encode(&corpus)?;
    let ids = ids
        .get(..260)
        .ok_or_else(|| io::Error::other("short corpus"))?;
    let ids_text = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
    let ids_path = oracle.root.join("window-ids.txt");
    if oracle.kernel == "scalar" {
        fs::write(&ids_path, &ids_text)?;
    } else if fs::read_to_string(&ids_path)? != ids_text {
        return Err(io::Error::other("window fixture differs from the scalar fixture").into());
    }
    let mut session = model.session(512)?;
    let mut previous = 0;
    for (length, expected) in WINDOW {
        let scores = session.prefill(&ids[previous..length])?;
        oracle.scores(&format!("window-{length}"), scores, Some(expected))?;
        previous = length;
    }
    oracle.scores("window-261", session.step(20)?, None)?;
    drop(session);

    // Starting a tile at position 1 makes the final four-token tile span
    // positions 253..=256, including the first eviction from window attention.
    // The same split also crosses the window for wider full tiles.
    if oracle.kernel != "scalar" {
        let mut session = model.session(512)?;
        session.prefill(&ids[..1])?;
        for (from, to, expected) in [(1, 257, 529), (257, 260, 20)] {
            let label = format!("window-{to}");
            let before = fs::read(oracle.path(oracle.kernel, &label))?;
            let scores = session.prefill(&ids[from..to])?;
            oracle.scores(&label, scores, Some(expected))?;
            oracle.check_crossing(&label, &before)?;
        }
        let before = fs::read(oracle.path(oracle.kernel, "window-261"))?;
        oracle.scores("window-261", session.step(20)?, None)?;
        oracle.check_crossing("window-261", &before)?;
        println!("crossing append: 1 + 256 + 3 tokens, then one decode");
    }
    Ok(())
}

fn short(model: &Model, oracle: &Oracle<'_>) -> Result<()> {
    let fixtures = [
        (
            "La capitale d'Italia è",
            [2501, 36848, 277, 39211, 3292],
            [15740, 22, 1596, 19247, 3292, 2736],
        ),
        (
            "2 + 2 =",
            [26, 1510, 229, 26, 550],
            [229, 27, 22, 29, 22, 229],
        ),
        (
            "The capital of France is",
            [597, 5205, 302, 3980, 355],
            [4741, 63908, 597, 5205, 302, 3888],
        ),
    ];
    for (case, (text, input, expected)) in fixtures.into_iter().enumerate() {
        if model.tokenizer().encode(text)? != input {
            return Err(io::Error::other(format!("short fixture {case} changed")).into());
        }
        let mut session = model.session(128)?;
        let mut logits = session.prefill(&input)?;
        for (step, id) in expected.into_iter().enumerate() {
            oracle.scores(&format!("short-{case}-{step}"), logits, Some(id))?;
            if step + 1 < expected.len() {
                logits = session.step(id)?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [model, kernel, root, rest @ ..] = args.as_slice() else {
        return Err(io::Error::other(
            "usage: cpu_verify <model.gguf> <cpu-kernel|cuda|cuda-balanced> <oracle-dir> [--threads N] [--affinity A,B,...]",
        )
        .into());
    };
    let kernel = kernel
        .to_str()
        .ok_or_else(|| io::Error::other("kernel must be UTF-8"))?;
    let selection = if kernel == "cuda" {
        Device::Cuda {
            ordinal: 0,
            compute: CudaCompute::F32,
        }
    } else if let Some(name) = kernel.strip_prefix("cuda-") {
        let compute: CudaCompute = name.parse().map_err(io::Error::other)?;
        if compute == CudaCompute::F32 {
            return Err(io::Error::other("use cuda for the strict F32 gate").into());
        }
        Device::Cuda {
            ordinal: 0,
            compute,
        }
    } else {
        Device::Cpu(kernel.parse::<CpuKernel>().map_err(io::Error::other)?)
    };
    let root = Path::new(root);
    fs::create_dir_all(root)?;
    let mut threads = None;
    let mut affinity = None;
    let mut pairs = rest.chunks_exact(2);
    for pair in &mut pairs {
        let value = pair[1]
            .to_str()
            .ok_or_else(|| io::Error::other("CPU option must be UTF-8"))?;
        match pair[0].to_str() {
            Some("--threads") if threads.is_none() => threads = Some(value.parse::<usize>()?),
            Some("--affinity") if affinity.is_none() => {
                affinity = Some(
                    value
                        .split(',')
                        .map(str::parse::<usize>)
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                )
            }
            _ => return Err(io::Error::other("unknown or duplicate CPU option").into()),
        }
    }
    if !pairs.remainder().is_empty()
        || (affinity.is_some() && threads.is_none())
        || (matches!(selection, Device::Cuda { .. }) && !rest.is_empty())
    {
        return Err(io::Error::other("invalid CPU thread or affinity options").into());
    }
    if threads.unwrap_or(1) == 1 {
        os::pin(0)?;
        os::verify(std::process::id(), 0)?;
    }
    let model = match threads {
        Some(threads) => Model::load_cpu(
            model,
            CpuConfig {
                kernel: match selection {
                    Device::Cpu(kernel) => kernel,
                    _ => unreachable!(),
                },
                threads,
                affinity,
            },
        )?,
        None => Model::load_on(model, selection)?,
    };
    let oracle = Oracle { root, kernel };
    window(&model, &oracle)?;
    short(&model, &oracle)?;
    let memory = os::memory(std::process::id())?;
    println!(
        "{kernel}: resident={}, peak={}",
        memory.resident, memory.peak_resident
    );
    Ok(())
}
