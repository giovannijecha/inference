//! Full checkpoint diagnostic: isolate final output projection on one hidden row.

use super::{
    Network,
    config::{VOCAB, WIDTH},
};
use crate::{
    CpuKernel, CudaCompute,
    cpu::{Cpu, Matrix as CpuMatrix},
    cuda::Cuda,
    gguf::Gguf,
    ops::Ops,
};
use std::{fs, path::Path, time::Instant};

mod grouped;
mod math_platform;
mod projection_mma;
mod rotations;
mod routed_pipeline;

fn saved_vector(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len(), VOCAB * 4);
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn difference(actual: &[f32], expected: &[f32]) -> (f32, usize, usize) {
    let (mut max, mut at, mut above) = (0.0_f32, 0, 0);
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let error = (a - b).abs();
        if error > max {
            max = error;
            at = i;
        }
        above += usize::from(error > 1e-4);
    }
    (max, at, above)
}

#[test]
#[ignore = "requires verified Q4 GGUF and saved scalar full-logit vector"]
fn q4_reproject_gpu_hidden_with_cpu_output_matrix() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let scalar_path = std::env::var("INFERENCE_SCALAR_VECTOR").expect("saved scalar vector path");
    let path = Path::new(&path);
    let net = Network::load(
        Gguf::open(path).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    let mut work = net.workspace(128).unwrap();
    let mut gpu_logits = vec![0.0; VOCAB];
    let prompt = [
        27, 1397, 233, 2821, 359, 255, 52, 523, 255, 52, 65, 28, 233, 27, 8091, 233,
    ];
    net.evaluate(&prompt, 0, &mut work, Some(&mut gpu_logits), false)
        .unwrap();
    let mut hidden = vec![0.0; WIDTH];
    {
        let _guard = net.device.enter().unwrap();
        net.device
            .probe_download(&work.normalized, &mut hidden)
            .unwrap();
    }
    let mut gguf = Gguf::open(path).unwrap();
    let tensor = gguf.take_matrix("output.weight", WIDTH, VOCAB).unwrap();
    let matrix = CpuMatrix::new(
        tensor.kind(),
        WIDTH,
        gguf.read_matrix(&tensor).unwrap(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let mut same_hidden_cpu_output = vec![0.0; VOCAB];
    matrix.project(&hidden, &mut same_hidden_cpu_output);
    let scalar = saved_vector(Path::new(&scalar_path));
    eprintln!(
        "same_hidden_cpu_vs_gpu_output={:?}",
        difference(&gpu_logits, &same_hidden_cpu_output)
    );
    eprintln!(
        "saved_scalar_vs_gpu_output={:?}",
        difference(&gpu_logits, &scalar)
    );
    eprintln!(
        "saved_scalar_vs_same_hidden_cpu_output={:?}",
        difference(&same_hidden_cpu_output, &scalar)
    );
}

#[test]
#[ignore = "requires verified Q4 GGUF and exclusive CPU/GPU memory"]
fn q4_first_hidden_divergence_by_layer_depth() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let path = Path::new(&path);
    let mut cpu = Network::load(
        Gguf::open(path).unwrap(),
        VOCAB,
        Cpu::serial(CpuKernel::Scalar),
    )
    .unwrap();
    let mut gpu = Network::load(
        Gguf::open(path).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    let prompt = [
        27, 1397, 233, 2821, 359, 255, 52, 523, 255, 52, 65, 28, 233, 27, 8091, 233,
    ];
    println!("layers\tmax_abs_hidden\tmax_index\tabove_1e-6\tabove_1e-5\tabove_1e-4");
    for depth in [0, 1, 2, 4, 8, 16, 28] {
        let mut cpu_tail = cpu.stage.layers.split_off(depth);
        let mut gpu_tail = gpu.stage.layers.split_off(depth);
        let mut cpu_work = cpu.workspace(128).unwrap();
        let mut gpu_work = gpu.workspace(128).unwrap();
        {
            let _guard = cpu.device.enter().unwrap();
            for (position, &id) in prompt.iter().enumerate() {
                cpu.stage
                    .step(
                        &cpu.device,
                        Some(&cpu.embedding),
                        id,
                        position,
                        &mut cpu_work,
                    )
                    .unwrap();
            }
            cpu.device
                .norm(
                    &cpu_work.hidden,
                    0..1,
                    &cpu.output.norm,
                    cpu.stage.epsilon,
                    &mut cpu_work.normalized,
                )
                .unwrap();
        }
        let mut gpu_hidden = vec![0.0; WIDTH];
        {
            let _guard = gpu.device.enter().unwrap();
            for (position, &id) in prompt.iter().enumerate() {
                gpu.stage
                    .step(
                        &gpu.device,
                        Some(&gpu.embedding),
                        id,
                        position,
                        &mut gpu_work,
                    )
                    .unwrap();
            }
            gpu.device
                .norm(
                    &gpu_work.hidden,
                    0..1,
                    &gpu.output.norm,
                    gpu.stage.epsilon,
                    &mut gpu_work.normalized,
                )
                .unwrap();
            gpu.device
                .probe_download(&gpu_work.normalized, &mut gpu_hidden)
                .unwrap();
        }
        let (max, at, above) = difference(&gpu_hidden, &cpu_work.normalized[..WIDTH]);
        let above_1e6 = gpu_hidden
            .iter()
            .zip(&cpu_work.normalized)
            .take(WIDTH)
            .filter(|(a, b)| (*a - *b).abs() > 1e-6)
            .count();
        let above_1e5 = gpu_hidden
            .iter()
            .zip(&cpu_work.normalized)
            .take(WIDTH)
            .filter(|(a, b)| (*a - *b).abs() > 1e-5)
            .count();
        println!("{depth}\t{max}\t{at}\t{above_1e6}\t{above_1e5}\t{above}");
        cpu.stage.layers.append(&mut cpu_tail);
        gpu.stage.layers.append(&mut gpu_tail);
    }
}

#[test]
#[ignore = "requires verified Q4 GGUF and saved release scalar vectors"]
fn q4_full_network_encoded_sum_candidates() {
    full_network_candidates(&[
        (0, 0xff, "current"),
        (1, 0xff, "block_ordered"),
        (2, 0xff, "scalar_ordered"),
    ]);
}

#[test]
#[ignore = "requires verified Q4 GGUF and saved release scalar vectors"]
fn q4_full_network_scalar_role_ablation() {
    full_network_candidates(&[
        (0, 0xff, "current"),
        (2, 1, "head_only"),
        (2, 2, "attention_output_only"),
        (2, 4, "qkv_only"),
        (2, 8, "other_nonexpert_only"),
        (2, 16, "routed_only"),
        (2, 15, "all_nonexpert"),
        (2, 31, "all_encoded"),
        (3, 31, "row_parallel_all"),
    ]);
}

#[test]
#[ignore = "requires verified Q4 GGUF and saved release scalar vectors"]
fn q4_full_network_nonexpert_leave_one_out() {
    full_network_candidates(&[
        (0, 0xff, "current"),
        (2, 7, "all_nonexpert"),
        (2, 6, "without_head"),
        (2, 5, "without_attention_output"),
        (2, 3, "without_qkv"),
    ]);
}

#[test]
#[ignore = "requires verified Q4 GGUF and saved release scalar vectors"]
fn q4_full_network_complete_arithmetic_fixed() {
    full_network_candidates(&[
        (0, 0xff, "current"),
        (2, 7, "nonexpert_encoded"),
        (2, 64, "f32_router_only"),
        (2, 103, "nonexpert_plus_router_and_q8"),
        (2, 127, "all_projection_kinds"),
    ]);
}

#[test]
#[ignore = "requires verified Q4 GGUF"]
fn q4_tensor_kind_inventory() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let gguf = Gguf::open(Path::new(&path)).unwrap();
    let mut kinds: Vec<_> = gguf
        .tensor_kinds()
        .map(|(name, kind)| (name.to_owned(), kind))
        .collect();
    kinds.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, kind) in kinds {
        if name.contains("ffn_gate_inp") || matches!(kind, crate::ops::WeightType::Q8_0) {
            println!("{name}\t{kind:?}");
        }
    }
}

#[test]
#[ignore = "requires verified Q4 GGUF and a CUDA device"]
fn q4_router_and_q8_down_identical_input() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let mut gguf = Gguf::open(Path::new(&path)).unwrap();
    let router = gguf
        .take_matrix("blk.0.ffn_gate_inp.weight", WIDTH, 64)
        .unwrap();
    let router_bytes = gguf.read_matrix(&router).unwrap();
    let down = gguf
        .take_experts("blk.0.ffn_down_exps.weight", 896, WIDTH, 64)
        .unwrap();
    let mut down_bytes = None;
    gguf.for_each_expert_range(&down, 0, 1, |bytes| {
        down_bytes = Some(bytes);
        Ok(())
    })
    .unwrap();
    let down_bytes = down_bytes.unwrap();
    let cpu_router = CpuMatrix::new(
        router.kind(),
        WIDTH,
        router_bytes.clone(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let cpu_down = CpuMatrix::new(down.kind(), 896, down_bytes.clone(), CpuKernel::Scalar).unwrap();
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    d.begin_weights().unwrap();
    let gpu_router = d.matrix(router.kind(), WIDTH, 64, router_bytes).unwrap();
    let gpu_down = d.matrix(down.kind(), 896, WIDTH, down_bytes).unwrap();
    d.finish_weights().unwrap();
    for (name, columns, rows, cpu, gpu, role) in [
        ("router_f32", WIDTH, 64, &cpu_router, &gpu_router, 64),
        ("expert_down_q8", 896, WIDTH, &cpu_down, &gpu_down, 32),
    ] {
        let input: Vec<f32> = (0..columns)
            .map(|i| ((i * 37 % 211) as f32 - 105.0) / 97.0)
            .collect();
        let mut expected = vec![0.0; rows];
        cpu.project(&input, &mut expected);
        let input = d.vector(input).unwrap();
        let mut output = d.scratch(rows).unwrap();
        d.project(gpu, &input, &mut output, 1).unwrap();
        let mut current = vec![0.0; rows];
        d.probe_download(&output, &mut current).unwrap();
        Cuda::set_encoded_diagnostic_sum(2, role);
        d.project(gpu, &input, &mut output, 1).unwrap();
        Cuda::set_encoded_diagnostic_sum(0, 0xff);
        let mut scalar = vec![0.0; rows];
        d.probe_download(&output, &mut scalar).unwrap();
        let (current_max, _, _) = difference(&current, &expected);
        let (scalar_max, _, _) = difference(&scalar, &expected);
        let scalar_bits = scalar
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "{name}\tcurrent_max={current_max}\tscalar_max={scalar_max}\tscalar_bit_differences={scalar_bits}"
        );
        assert_eq!(scalar_bits, 0);
    }
}

fn full_network_candidates(cases: &[(u8, u8, &str)]) {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let scalar_dir = std::env::var("INFERENCE_SCALAR_DIR").expect("release scalar vector folder");
    let references = [
        saved_vector(&Path::new(&scalar_dir).join("STEP-00.f32")),
        saved_vector(&Path::new(&scalar_dir).join("STEP-01.f32")),
    ];
    let dump = std::env::var("INFERENCE_ABLATION_DUMP_DIR").ok();
    if let Some(directory) = &dump {
        fs::create_dir_all(directory).unwrap();
    }
    let net = Network::load(
        Gguf::open(Path::new(&path)).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    let prompt = [
        27, 1397, 233, 2821, 359, 255, 52, 523, 255, 52, 65, 28, 233, 27, 8091, 233,
    ];
    println!("sum_mode\tstep\tid\tmax_abs\tindex\tabove_1e-4\teval_us");
    for &(mode, roles, label) in cases {
        Cuda::set_encoded_diagnostic_sum(mode, roles);
        let mut work = net.workspace(128).unwrap();
        let mut logits = vec![0.0; VOCAB];
        for (step, tokens) in [&prompt[..], &[23_u32][..]].into_iter().enumerate() {
            let start = Instant::now();
            net.evaluate(
                tokens,
                if step == 0 { 0 } else { 16 },
                &mut work,
                Some(&mut logits),
                false,
            )
            .unwrap();
            let elapsed = start.elapsed().as_micros();
            assert!(logits.iter().all(|v| v.is_finite()));
            let mut id = 0;
            for i in 1..VOCAB {
                if logits[i] > logits[id] {
                    id = i;
                }
            }
            let (max, at, above) = difference(&logits, &references[step]);
            println!("{label}\t{step}\t{id}\t{max}\t{at}\t{above}\t{elapsed}");
            if let Some(directory) = &dump {
                let mut bytes = Vec::with_capacity(VOCAB * 4);
                for value in &logits {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                fs::write(
                    Path::new(directory).join(format!("{label}-STEP-{step:02}.f32")),
                    bytes,
                )
                .unwrap();
            }
        }
    }
    Cuda::set_encoded_diagnostic_sum(0, 0xff);
}

#[test]
#[ignore = "requires two distinct prompts and CPU-scalar full-logit references"]
fn q4_complete_arithmetic_additional_prompts() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let root = std::env::var("INFERENCE_NEW_CASES").expect("two frozen prompt folders");
    let dump = std::env::var("INFERENCE_ABLATION_DUMP_DIR").ok();
    if let Some(directory) = &dump {
        fs::create_dir_all(directory).unwrap();
    }
    let net = Network::load(
        Gguf::open(Path::new(&path)).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    println!("case\tmode\texpected_id\tactual_id\tmax_abs\tindex\tabove_1e-4\teval_us");
    for case in ["case-a", "case-b"] {
        let directory = Path::new(&root).join(case);
        let ids = fs::read_to_string(directory.join("scalar/PROMPT.ids")).unwrap();
        let prompt: Vec<u32> = ids.trim().split(',').map(|s| s.parse().unwrap()).collect();
        assert!(!prompt.is_empty() && prompt.len() <= 128);
        let reference = saved_vector(&directory.join("scalar/STEP-00.f32"));
        let expected_id = reference
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        for (mode, roles, label) in [
            (0, 0xff, "current"),
            (2, 103, "nonexpert_router_q8"),
            (2, 127, "all_projection_kinds"),
        ] {
            Cuda::set_encoded_diagnostic_sum(mode, roles);
            let mut work = net.workspace(128).unwrap();
            let mut logits = vec![0.0; VOCAB];
            let start = Instant::now();
            net.evaluate(&prompt, 0, &mut work, Some(&mut logits), false)
                .unwrap();
            let elapsed = start.elapsed().as_micros();
            assert!(logits.iter().all(|v| v.is_finite()));
            let actual_id = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let (max, at, above) = difference(&logits, &reference);
            println!(
                "{case}\t{label}\t{expected_id}\t{actual_id}\t{max}\t{at}\t{above}\t{elapsed}"
            );
            if let Some(directory) = &dump {
                let mut bytes = Vec::with_capacity(VOCAB * 4);
                for value in &logits {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                fs::write(
                    Path::new(directory).join(format!("{case}-{label}.f32")),
                    bytes,
                )
                .unwrap();
            }
        }
    }
    Cuda::set_encoded_diagnostic_sum(0, 0xff);
}
