//! Test-only first-block numerical checkpoints on the same trained artifact.

use super::*;
use crate::{
    CpuKernel, CudaCompute,
    cpu::{Cpu, Matrix as CpuMatrix},
    cuda::Cuda,
    gguf::Gguf,
};
use std::{fs, path::Path};

fn scalar_expert(gguf: &mut Gguf, name: &str, id: usize, columns: usize, rows: usize) -> CpuMatrix {
    let tensor = gguf.take_experts(name, columns, rows, EXPERTS).unwrap();
    let mut selected = None;
    gguf.for_each_expert_range(&tensor, id, 1, |bytes| {
        selected = Some(bytes);
        Ok(())
    })
    .unwrap();
    CpuMatrix::new(tensor.kind(), columns, selected.unwrap(), CpuKernel::Scalar).unwrap()
}

trait Probe: RoutedOps {
    fn read_probe(&self, buffer: &Self::Buffer, len: usize) -> Vec<f32>;
}

impl Probe for Cpu {
    fn read_probe(&self, buffer: &Vec<f32>, len: usize) -> Vec<f32> {
        buffer[..len].to_vec()
    }
}

impl Probe for Cuda {
    fn read_probe(&self, buffer: &Self::Buffer, len: usize) -> Vec<f32> {
        let mut values = vec![0.0; len];
        self.probe_download(buffer, &mut values).unwrap();
        values
    }
}

struct Snapshot {
    embedding: Vec<f32>,
    attention_normalized: Vec<f32>,
    raw_query: Vec<f32>,
    raw_key: Vec<f32>,
    raw_value: Vec<f32>,
    rotated_query: Vec<f32>,
    rotated_key: Vec<f32>,
    attended: Vec<f32>,
    attention_branch: Vec<f32>,
    attention_residual: Vec<f32>,
    ffn_normalized: Vec<f32>,
    router: Vec<f32>,
    routes: [(usize, f32); ACTIVE],
    expert_branch: Vec<f32>,
    final_hidden: Vec<f32>,
}

fn one<D: Probe>(net: &mut Network<D>, prompt: &[u32]) -> Snapshot {
    let mut tail = net.stage.layers.split_off(1);
    let mut w = net.workspace(128).unwrap();
    let d = &net.device;
    let _guard = d.enter().unwrap();
    for (position, &token) in prompt[..prompt.len() - 1].iter().enumerate() {
        net.stage
            .step(d, Some(&net.embedding), token, position, &mut w)
            .unwrap();
    }
    let position = prompt.len() - 1;
    let token = prompt[position];
    let batch = Batch {
        start: position,
        count: 1,
    };
    let tokens = std::slice::from_ref(&token);
    d.prepare_batch(batch, tokens, &mut w.ids).unwrap();
    let sequence = Sequence { batch, ids: &w.ids };
    d.embedding(&net.embedding, WIDTH, tokens, &w.ids, &mut w.hidden)
        .unwrap();
    let embedding = d.read_probe(&w.hidden, WIDTH);
    d.rotations(&net.stage.full_freqs, sequence, &mut w.full)
        .unwrap();
    d.rotations(&net.stage.local_freqs, sequence, &mut w.local)
        .unwrap();
    let layer = &net.stage.layers[0];
    let epsilon = net.stage.epsilon;
    d.norm(
        &w.hidden,
        0..1,
        &layer.attention_norm,
        epsilon,
        &mut w.normalized,
    )
    .unwrap();
    let attention_normalized = d.read_probe(&w.normalized, WIDTH);
    d.project_group(
        [&layer.query, &layer.key, &layer.value],
        &w.normalized,
        [&mut w.query, &mut w.key, &mut w.value],
        1,
    )
    .unwrap();
    let raw_query = d.read_probe(&w.query, HEADS.query_width());
    let raw_key = d.read_probe(&w.key, HEADS.kv_width());
    let raw_value = d.read_probe(&w.value, HEADS.kv_width());
    d.attend_row(
        &mut w.cache[0],
        Attention {
            sequence,
            window: Some(WINDOW),
            epsilon,
            amplitude: 1.0,
            query_norm: &layer.query_norm,
            key_norm: &layer.key_norm,
            rotations: &w.local,
            query: &mut w.query,
            key: &mut w.key,
            value: &w.value,
            scores: &mut w.scores,
            output: &mut w.attended,
        },
    )
    .unwrap();
    let rotated_query = d.read_probe(&w.query, HEADS.query_width());
    let rotated_key = d.read_probe(&w.key, HEADS.kv_width());
    let attended = d.read_probe(&w.attended, HEADS.query_width());
    d.project(&layer.output, &w.attended, &mut w.branch, 1)
        .unwrap();
    let attention_branch = d.read_probe(&w.branch, WIDTH);
    d.accumulate(&mut w.hidden, &w.branch, 1.0, false, WIDTH)
        .unwrap();
    let attention_residual = d.read_probe(&w.hidden, WIDTH);
    d.norm(&w.hidden, 0..1, &layer.ffn_norm, epsilon, &mut w.normalized)
        .unwrap();
    let ffn_normalized = d.read_probe(&w.normalized, WIDTH);
    d.project(&layer.router, &w.normalized, &mut w.experts.router, 1)
        .unwrap();
    let router = d.read_probe(&w.experts.router, EXPERTS);
    let mut route_copy = d.scratch(EXPERTS).unwrap();
    d.project(&layer.router, &w.normalized, &mut route_copy, 1)
        .unwrap();
    let routes = d.routes(&mut route_copy).unwrap();
    d.mix_experts(layer, &w.normalized, &mut w.branch, &mut w.experts, 1)
        .unwrap();
    let expert_branch = d.read_probe(&w.branch, WIDTH);
    d.accumulate(&mut w.hidden, &w.branch, 1.0, false, WIDTH)
        .unwrap();
    let final_hidden = d.read_probe(&w.hidden, WIDTH);
    net.stage.layers.append(&mut tail);
    Snapshot {
        embedding,
        attention_normalized,
        raw_query,
        raw_key,
        raw_value,
        rotated_query,
        rotated_key,
        attended,
        attention_branch,
        attention_residual,
        ffn_normalized,
        router,
        routes,
        expert_branch,
        final_hidden,
    }
}

fn report(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    let (mut max, mut at, mut above) = (0.0_f32, 0, 0);
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let error = (x - y).abs();
        if error > max {
            max = error;
            at = i;
        }
        above += usize::from(error > 1e-6);
    }
    println!("{name}\t{max}\t{at}\t{above}");
}

#[test]
#[ignore = "requires verified Q4 GGUF and exclusive CPU/GPU memory"]
fn q4_first_block_router_and_residual_checkpoints() {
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
    let default_prompt = [
        27, 1397, 233, 2821, 359, 255, 52, 523, 255, 52, 65, 28, 233, 27, 8091, 233,
    ];
    let prompt: Vec<u32> = std::env::var("INFERENCE_DEBUG_PROMPT_IDS").map_or_else(
        |_| default_prompt.to_vec(),
        |path| {
            fs::read_to_string(path)
                .unwrap()
                .trim()
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect()
        },
    );
    assert!(!prompt.is_empty() && prompt.len() <= 128);
    println!("prompt_ids={prompt:?}");
    let a = one(&mut cpu, &prompt);
    let b = one(&mut gpu, &prompt);
    println!("phase\tmax_abs\tindex\tcomponents_above_1e-6");
    report("embedding", &a.embedding, &b.embedding);
    report(
        "attention_normalized",
        &a.attention_normalized,
        &b.attention_normalized,
    );
    report("raw_query", &a.raw_query, &b.raw_query);
    report("raw_key", &a.raw_key, &b.raw_key);
    report("raw_value", &a.raw_value, &b.raw_value);
    report("rotated_query", &a.rotated_query, &b.rotated_query);
    report("rotated_key", &a.rotated_key, &b.rotated_key);
    report("attended", &a.attended, &b.attended);
    report("attention_branch", &a.attention_branch, &b.attention_branch);
    let mut gguf = Gguf::open(path).unwrap();
    let tensor = gguf
        .take_matrix("blk.0.attn_output.weight", HEADS.query_width(), WIDTH)
        .unwrap();
    let output = CpuMatrix::new(
        tensor.kind(),
        HEADS.query_width(),
        gguf.read_matrix(&tensor).unwrap(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let mut same_gpu_input = vec![0.0; WIDTH];
    output.project(&b.attended, &mut same_gpu_input);
    report(
        "attention_output_same_gpu_input",
        &same_gpu_input,
        &b.attention_branch,
    );
    {
        let d = &gpu.device;
        let _guard = d.enter().unwrap();
        let input = d.vector(b.attended.clone()).unwrap();
        let mut alternative = d.scratch(WIDTH).unwrap();
        d.project_encoded_diagnostic(&gpu.stage.layers[0].output, &input, &mut alternative, false)
            .unwrap();
        let block_ordered = d.read_probe(&alternative, WIDTH);
        report(
            "attention_block_ordered_vs_cpu",
            &same_gpu_input,
            &block_ordered,
        );
        d.project_encoded_diagnostic(&gpu.stage.layers[0].output, &input, &mut alternative, true)
            .unwrap();
        let serial = d.read_probe(&alternative, WIDTH);
        report("attention_serial_vs_cpu", &same_gpu_input, &serial);
    }
    report(
        "attention_residual",
        &a.attention_residual,
        &b.attention_residual,
    );
    report("ffn_normalized", &a.ffn_normalized, &b.ffn_normalized);
    report("router_logits", &a.router, &b.router);
    let tensor = gguf
        .take_matrix("blk.0.ffn_gate_inp.weight", WIDTH, EXPERTS)
        .unwrap();
    let router_matrix = CpuMatrix::new(
        tensor.kind(),
        WIDTH,
        gguf.read_matrix(&tensor).unwrap(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let mut same_gpu_input_router = vec![0.0; EXPERTS];
    router_matrix.project(&b.ffn_normalized, &mut same_gpu_input_router);
    report(
        "router_current_same_gpu_input",
        &same_gpu_input_router,
        &b.router,
    );
    {
        let d = &gpu.device;
        let _guard = d.enter().unwrap();
        let input = d.vector(b.ffn_normalized.clone()).unwrap();
        let mut output = d.scratch(EXPERTS).unwrap();
        Cuda::set_encoded_diagnostic_sum(2, 64);
        d.project(&gpu.stage.layers[0].router, &input, &mut output, 1)
            .unwrap();
        Cuda::set_encoded_diagnostic_sum(0, 0xff);
        report(
            "router_scalar_same_gpu_input",
            &same_gpu_input_router,
            &d.read_probe(&output, EXPERTS),
        );
    }
    let expert = b.routes[0].0;
    println!("first_expert={expert}");
    let gate = scalar_expert(
        &mut gguf,
        "blk.0.ffn_gate_exps.weight",
        expert,
        WIDTH,
        INNER,
    );
    let up = scalar_expert(&mut gguf, "blk.0.ffn_up_exps.weight", expert, WIDTH, INNER);
    let mut cpu_gate = vec![0.0; INNER];
    let mut cpu_up = vec![0.0; INNER];
    gate.project(&b.ffn_normalized, &mut cpu_gate);
    up.project(&b.ffn_normalized, &mut cpu_up);
    {
        let d = &gpu.device;
        let _guard = d.enter().unwrap();
        let input = d.vector(b.ffn_normalized.clone()).unwrap();
        for (name, matrix, expected) in [
            ("gate", &gpu.stage.layers[0].gate[expert], &cpu_gate),
            ("up", &gpu.stage.layers[0].up[expert], &cpu_up),
        ] {
            let mut output = d.scratch(INNER).unwrap();
            d.project(matrix, &input, &mut output, 1).unwrap();
            report(
                &format!("{name}_current_same_input"),
                expected,
                &d.read_probe(&output, INNER),
            );
            Cuda::set_encoded_diagnostic_sum(2, 8);
            d.project(matrix, &input, &mut output, 1).unwrap();
            Cuda::set_encoded_diagnostic_sum(0, 0xff);
            report(
                &format!("{name}_scalar_same_input"),
                expected,
                &d.read_probe(&output, INNER),
            );
        }
    }
    let mut down_input = cpu_gate.clone();
    crate::cpu::swiglu(&mut down_input, &cpu_up);
    {
        let d = &gpu.device;
        let _guard = d.enter().unwrap();
        let mut device_gate = d.vector(cpu_gate).unwrap();
        let device_up = d.vector(cpu_up).unwrap();
        d.swiglu(&mut device_gate, &device_up, INNER).unwrap();
        report(
            "swiglu_same_input",
            &down_input,
            &d.read_probe(&device_gate, INNER),
        );
    }
    let down = scalar_expert(
        &mut gguf,
        "blk.0.ffn_down_exps.weight",
        expert,
        INNER,
        WIDTH,
    );
    let mut cpu_down = vec![0.0; WIDTH];
    down.project(&down_input, &mut cpu_down);
    {
        let d = &gpu.device;
        let _guard = d.enter().unwrap();
        let input = d.vector(down_input).unwrap();
        let mut output = d.scratch(WIDTH).unwrap();
        d.project(&gpu.stage.layers[0].down[expert], &input, &mut output, 1)
            .unwrap();
        report(
            "q8_down_current_same_input",
            &cpu_down,
            &d.read_probe(&output, WIDTH),
        );
        Cuda::set_encoded_diagnostic_sum(2, 32);
        d.project(&gpu.stage.layers[0].down[expert], &input, &mut output, 1)
            .unwrap();
        Cuda::set_encoded_diagnostic_sum(0, 0xff);
        let scalar = d.read_probe(&output, WIDTH);
        report("q8_down_scalar_same_input", &cpu_down, &scalar);
        assert!(
            cpu_down
                .iter()
                .zip(&scalar)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    println!("cpu_routes={:?}", a.routes);
    println!("gpu_routes={:?}", b.routes);
    let mut same_gpu_scores = b.router.clone();
    let cpu_routes_from_gpu_scores = super::super::routing::select(&mut same_gpu_scores).unwrap();
    let mut route_delta = 0.0_f32;
    for (cpu, gpu) in cpu_routes_from_gpu_scores.iter().zip(&b.routes) {
        assert_eq!(cpu.0, gpu.0, "route order differs on identical scores");
        route_delta = route_delta.max((cpu.1 - gpu.1).abs());
    }
    println!("same_gpu_router_scores_max_weight_delta={route_delta}");
    report("expert_branch", &a.expert_branch, &b.expert_branch);
    report("final_hidden", &a.final_hidden, &b.final_hidden);
}
