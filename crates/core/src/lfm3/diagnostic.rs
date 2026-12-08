//! Test-only trained LFM3 final-hidden versus tied-output isolation.

use super::Network;
use crate::{
    CpuConfig, CpuKernel, CudaCompute,
    cpu::{self, Cpu, Matrix as CpuMatrix},
    cuda::Cuda,
    gguf::Gguf,
    ops::Ops,
};
use std::{fs, fs::OpenOptions, io::Write, path::Path};

mod attention;
mod input;
mod long_oracle;
mod pair_prefill;
mod performance;
mod prepare;
mod projection;

use input::{ids, ids_for};

type CapturedRows = Vec<(&'static str, Vec<f32>)>;

thread_local! {
    static ATTENTION_CAPTURE: std::cell::RefCell<Option<CapturedRows>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn capture_active() -> bool {
    ATTENTION_CAPTURE.with(|slot| slot.borrow().is_some())
}

fn begin_capture() {
    ATTENTION_CAPTURE.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
}

fn take_capture() -> Vec<(&'static str, Vec<f32>)> {
    ATTENTION_CAPTURE.with(|slot| slot.borrow_mut().take().expect("active attention capture"))
}

pub(super) fn capture_mixer<D: crate::ops::Ops>(
    device: &D,
    layer: usize,
    work: &super::mixer::Scratch<D>,
    branch: &D::Buffer,
    heads: crate::ops::Heads,
    width: usize,
) -> crate::Result<()> {
    if layer != 2 || !capture_active() {
        return Ok(());
    }
    let rows = [
        ("q", device.probe_row(&work.layers.q, heads.query_width())?),
        ("k", device.probe_row(&work.layers.k, heads.kv_width())?),
        ("v", device.probe_row(&work.layers.v, heads.kv_width())?),
        ("gates", device.probe_row(&work.layers.gates, heads.query)?),
        (
            "attended",
            device.probe_row(&work.layers.attended, heads.query_width())?,
        ),
        ("output_branch", device.probe_row(branch, width)?),
    ];
    ATTENTION_CAPTURE.with(|slot| {
        slot.borrow_mut()
            .as_mut()
            .expect("active capture")
            .extend(rows)
    });
    Ok(())
}

pub(super) fn capture_stage<D: crate::ops::Ops>(
    device: &D,
    layer: usize,
    name: &'static str,
    source: &D::Buffer,
    width: usize,
) -> crate::Result<()> {
    if layer == 2 && capture_active() {
        let row = device.probe_row(source, width)?;
        ATTENTION_CAPTURE.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .expect("active capture")
                .push((name, row))
        });
    }
    Ok(())
}

fn saved_prefix(path: &Path) -> Vec<f32> {
    saved_prefix_for(path, 16_384)
}

fn saved_prefix_for(path: &Path, capacity: usize) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"M04LFM1\0");
    let size = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(size, capacity);
    let count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    assert_eq!(count, 128_000);
    bytes[24..24 + count * 4]
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn saved_last_for(path: &Path, capacity: usize) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"M04LFM1\0");
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
        capacity
    );
    let first = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let offset = 24 + first * 4;
    let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
    assert_eq!(count, 128_000);
    bytes[offset + 4..offset + 4 + count * 4]
        .chunks_exact(4)
        .map(|part| f32::from_le_bytes(part.try_into().unwrap()))
        .collect()
}

fn difference(a: &[f32], b: &[f32]) -> (f32, usize, usize) {
    let (mut worst, mut at, mut above) = (0.0, 0, 0);
    for (index, (&left, &right)) in a.iter().zip(b).enumerate() {
        let delta = (left - right).abs();
        if delta > worst {
            worst = delta;
            at = index;
        }
        above += usize::from(delta > 1e-4);
    }
    (worst, at, above)
}

fn save_row(dir: &Path, depth: usize, profile: &str, values: &[f32]) {
    fs::create_dir_all(dir).unwrap();
    let file = dir.join(format!("depth-{depth:02}-{profile}.bin"));
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(file)
        .unwrap();
    for &value in values {
        output.write_all(&value.to_bits().to_le_bytes()).unwrap();
    }
}

fn saved_hidden(path: &Path, width: usize) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len(), width * 4);
    bytes
        .chunks_exact(4)
        .map(|part| f32::from_le_bytes(part.try_into().unwrap()))
        .collect()
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and 16K trained layer-prefix runs"]
fn layer_prefix_hidden_delta() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let output_path =
        std::env::var("INFERENCE_LFM_DEPTH_DIR").expect("private depth output directory");
    let path = Path::new(&model_path);
    let ids = ids(&crate::Tokenizer::from_gguf(path).unwrap());
    let mut cpu = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        })
        .unwrap(),
    )
    .unwrap();
    let mut gpu = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    assert_eq!(cpu.layers.len(), gpu.layers.len());
    let width = cpu.config.width;
    let depths = std::env::var("INFERENCE_LFM_DEPTHS").map_or_else(
        |_| vec![1, 2, 4, 8, 16, cpu.layers.len()],
        |selected| {
            selected
                .split(',')
                .map(|value| value.parse::<usize>().expect("numeric depth"))
                .collect()
        },
    );
    for depth in depths {
        assert!((1..=cpu.layers.len()).contains(&depth));
        let mut cpu_tail = cpu.layers.split_off(depth);
        let mut gpu_tail = gpu.layers.split_off(depth);
        let mut cpu_work = cpu.workspace(16_384).unwrap();
        let mut gpu_work = gpu.workspace(16_384).unwrap();
        cpu.evaluate(&ids[..16_319], 0, &mut cpu_work, None, false)
            .unwrap();
        gpu.evaluate(&ids[..16_319], 0, &mut gpu_work, None, false)
            .unwrap();
        let mut cpu_logits = vec![0.0; 128_000];
        let mut gpu_logits = vec![0.0; 128_000];
        cpu.evaluate(
            &ids[16_319..],
            16_319,
            &mut cpu_work,
            Some(&mut cpu_logits),
            false,
        )
        .unwrap();
        gpu.evaluate(
            &ids[16_319..],
            16_319,
            &mut gpu_work,
            Some(&mut gpu_logits),
            false,
        )
        .unwrap();
        let mut cpu_hidden = vec![0.0; width];
        let mut gpu_hidden = vec![0.0; width];
        cpu_work.probe_normalized(&mut cpu_hidden);
        gpu_work
            .probe_normalized(&gpu.device, &mut gpu_hidden)
            .unwrap();
        let sum_squared: f64 = cpu_hidden
            .iter()
            .zip(&gpu_hidden)
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum();
        eprintln!(
            "depth={depth} hidden_max={:?} hidden_rms={}",
            difference(&cpu_hidden, &gpu_hidden),
            (sum_squared / width as f64).sqrt()
        );
        save_row(Path::new(&output_path), depth, "cpu", &cpu_hidden);
        save_row(Path::new(&output_path), depth, "cuda", &gpu_hidden);
        drop(cpu_work);
        drop(gpu_work);
        cpu.layers.append(&mut cpu_tail);
        gpu.layers.append(&mut gpu_tail);
    }
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and 16K first-global trained replay"]
fn first_global_attention_components() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let output_path =
        std::env::var("INFERENCE_LFM_COMPONENT_DIR").expect("private component output directory");
    let prior_path = std::env::var("INFERENCE_LFM_DEPTH_ANCHOR_DIR").expect("saved depth3 vectors");
    let path = Path::new(&model_path);
    let ids = ids(&crate::Tokenizer::from_gguf(path).unwrap());
    let mut cpu = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        })
        .unwrap(),
    )
    .unwrap();
    let mut gpu = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    cpu.layers.truncate(3);
    gpu.layers.truncate(3);
    let mut cpu_work = cpu.workspace(16_384).unwrap();
    let mut gpu_work = gpu.workspace(16_384).unwrap();
    cpu.evaluate(&ids[..16_319], 0, &mut cpu_work, None, false)
        .unwrap();
    gpu.evaluate(&ids[..16_319], 0, &mut gpu_work, None, false)
        .unwrap();
    let mut cpu_logits = vec![0.0; 128_000];
    let mut gpu_logits = vec![0.0; 128_000];
    begin_capture();
    cpu.evaluate(
        &ids[16_319..],
        16_319,
        &mut cpu_work,
        Some(&mut cpu_logits),
        false,
    )
    .unwrap();
    let left = take_capture();
    begin_capture();
    gpu.evaluate(
        &ids[16_319..],
        16_319,
        &mut gpu_work,
        Some(&mut gpu_logits),
        false,
    )
    .unwrap();
    let right = take_capture();
    let mut cpu_hidden = vec![0.0; cpu.config.width];
    let mut gpu_hidden = vec![0.0; gpu.config.width];
    cpu_work.probe_normalized(&mut cpu_hidden);
    gpu_work
        .probe_normalized(&gpu.device, &mut gpu_hidden)
        .unwrap();
    let prior = Path::new(&prior_path);
    let cpu_repeat = difference(
        &cpu_hidden,
        &saved_hidden(&prior.join("depth-03-cpu.bin"), cpu_hidden.len()),
    );
    let gpu_repeat = difference(
        &gpu_hidden,
        &saved_hidden(&prior.join("depth-03-cuda.bin"), gpu_hidden.len()),
    );
    eprintln!("final_hidden_replay_cpu={cpu_repeat:?} cuda={gpu_repeat:?}");
    assert!(cpu_repeat.0 <= 1e-6 && gpu_repeat.0 <= 1e-6);
    assert_eq!(left.len(), 11);
    assert_eq!(right.len(), 11);
    for ((name, a), (other, b)) in left.iter().zip(&right) {
        assert_eq!(name, other);
        eprintln!(
            "component={name} length={} max={:?}",
            a.len(),
            difference(a, b)
        );
        save_row(Path::new(&output_path), 3, &format!("{name}-cpu"), a);
        save_row(Path::new(&output_path), 3, &format!("{name}-cuda"), b);
    }
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and saved first-global stage vectors"]
fn first_global_same_input_rms_norm() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let stage_path = std::env::var("INFERENCE_LFM_STAGE_DIR").expect("saved valid stage vectors");
    let stage = Path::new(&stage_path);
    let cpu_input = saved_hidden(&stage.join("depth-03-post_attention_tokens-cpu.bin"), 2048);
    let gpu_input = saved_hidden(&stage.join("depth-03-post_attention_tokens-cuda.bin"), 2048);
    let cpu_saved = saved_hidden(&stage.join("depth-03-pre_ffn_norm-cpu.bin"), 2048);
    let gpu_saved = saved_hidden(&stage.join("depth-03-pre_ffn_norm-cuda.bin"), 2048);
    let mut gguf = Gguf::open(Path::new(&model_path)).unwrap();
    let weights = gguf.floats("blk.2.ffn_norm.weight", &[2048]).unwrap();
    let epsilon = gguf.f32("lfm3.attention.layer_norm_rms_epsilon").unwrap();
    let cpu_norm = |input: &[f32]| {
        let mut output = vec![0.0; 2048];
        cpu::rms_norm(input, &weights, epsilon, &mut output);
        output
    };
    let device = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = device.enter().unwrap();
    let d_weights = device.vector(weights.clone()).unwrap();
    let gpu_norm = |input: &[f32]| {
        let d_input = device.vector(input.to_vec()).unwrap();
        let mut d_output = device.scratch(2048).unwrap();
        device
            .norm(&d_input, 0..1, &d_weights, epsilon, &mut d_output)
            .unwrap();
        let mut output = vec![0.0; 2048];
        device.probe_download(&d_output, &mut output).unwrap();
        output
    };
    let cpu_on_cpu = cpu_norm(&cpu_input);
    let gpu_on_cpu = gpu_norm(&cpu_input);
    let cpu_on_gpu = cpu_norm(&gpu_input);
    let gpu_on_gpu = gpu_norm(&gpu_input);
    eprintln!(
        "same_cpu_input_norm_cpu_vs_gpu={:?}",
        difference(&cpu_on_cpu, &gpu_on_cpu)
    );
    eprintln!(
        "same_gpu_input_norm_cpu_vs_gpu={:?}",
        difference(&cpu_on_gpu, &gpu_on_gpu)
    );
    eprintln!(
        "input_drift_after_cpu_norm={:?}",
        difference(&cpu_on_cpu, &cpu_on_gpu)
    );
    eprintln!(
        "saved_cpu_vs_recomputed={:?}",
        difference(&cpu_saved, &cpu_on_cpu)
    );
    eprintln!(
        "saved_gpu_vs_recomputed={:?}",
        difference(&gpu_saved, &gpu_on_gpu)
    );
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and saved 16K packed CPU anchor"]
fn reproject_cuda_hidden_on_cpu() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let anchor_path = std::env::var("INFERENCE_LFM_CPU_ANCHOR").expect("saved 16K CPU anchor");
    let path = Path::new(&model_path);
    let tokenizer = crate::Tokenizer::from_gguf(path).unwrap();
    let ids = ids(&tokenizer);
    let net = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    let mut work = net.workspace(16_384).unwrap();
    let mut gpu_logits = vec![0.0; 128_000];
    net.evaluate(&ids[..16_319], 0, &mut work, None, false)
        .unwrap();
    net.evaluate(
        &ids[16_319..],
        16_319,
        &mut work,
        Some(&mut gpu_logits),
        false,
    )
    .unwrap();
    let mut hidden = vec![0.0; net.config.width];
    work.probe_normalized(&net.device, &mut hidden).unwrap();
    let mut gguf = Gguf::open(path).unwrap();
    let tensor = gguf
        .take_matrix("token_embd.weight", net.config.width, 128_000)
        .unwrap();
    let matrix = CpuMatrix::new(
        tensor.kind(),
        net.config.width,
        gguf.read_matrix(&tensor).unwrap(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let mut same_hidden_cpu = vec![0.0; 128_000];
    matrix.project(&hidden, &mut same_hidden_cpu);
    let scalar = saved_prefix(Path::new(&anchor_path));
    eprintln!(
        "same_hidden_cpu_vs_gpu_output={:?}",
        difference(&same_hidden_cpu, &gpu_logits)
    );
    eprintln!(
        "packed_cpu_vs_gpu_output={:?}",
        difference(&scalar, &gpu_logits)
    );
    eprintln!(
        "packed_cpu_vs_reprojected_gpu_hidden={:?}",
        difference(&scalar, &same_hidden_cpu)
    );
}
