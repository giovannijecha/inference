//! Trained-checkpoint numerical checks, separate from the timing workload.

#[path = "cpu_bench/os.rs"]
mod os;

use inference_core::{CpuKernel, Model};
use std::{env, fs, io, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const WINDOW: [(usize, u32); 4] = [(255, 1131), (256, 34), (257, 529), (260, 20)];
// Use the existing equivalent-kernel model tolerance at the sliding-window
// checkpoints. The short-case full-logit ceiling is the measured maximum of
// the verified AVX2 baseline, which previously only checked the short IDs.
const TOLERANCE: f32 = 3e-5;
const SHORT_BASELINE_MAX: f32 = 4.088_878_6e-5;

struct Oracle<'a> {
    root: &'a Path,
    kernel: &'a str,
}

impl Oracle<'_> {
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
            if control.iter().any(|score| !score.is_finite())
                || id != winner(&control)
                || (label.starts_with("window-") && error >= TOLERANCE)
                || (label.starts_with("short-") && error > SHORT_BASELINE_MAX)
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
        println!(
            "{label}: next={id}, logits={}, max_abs={error:.8e}",
            logits.len()
        );
        Ok(id)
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
    if !matches!(oracle.kernel, "scalar" | "avx2") {
        let mut session = model.session(512)?;
        session.prefill(&ids[..1])?;
        for (from, to, expected) in [(1, 257, 529), (257, 260, 20)] {
            let label = format!("window-{to}");
            let before = fs::read(oracle.path(oracle.kernel, &label))?;
            let scores = session.prefill(&ids[from..to])?;
            oracle.scores(&label, scores, Some(expected))?;
            if fs::read(oracle.path(oracle.kernel, &label))? != before {
                return Err(io::Error::other(format!("crossing tile changed {label}")).into());
            }
        }
        let before = fs::read(oracle.path(oracle.kernel, "window-261"))?;
        oracle.scores("window-261", session.step(20)?, None)?;
        if fs::read(oracle.path(oracle.kernel, "window-261"))? != before {
            return Err(io::Error::other("crossing tile changed subsequent decode").into());
        }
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
    let [model, kernel, root] = args.as_slice() else {
        return Err(io::Error::other("usage: cpu_verify <LFM3.gguf> <kernel> <oracle-dir>").into());
    };
    let kernel = kernel
        .to_str()
        .ok_or_else(|| io::Error::other("kernel must be UTF-8"))?;
    let selection: CpuKernel = kernel.parse().map_err(io::Error::other)?;
    let root = Path::new(root);
    fs::create_dir_all(root)?;
    os::pin(0)?;
    os::verify(std::process::id(), 0)?;
    let model = Model::load_with_kernel(model, selection)?;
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
