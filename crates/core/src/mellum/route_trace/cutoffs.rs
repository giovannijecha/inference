//! Bracket the causal prefix for route choices without changing model weights.

use super::{
    Record, begin_frozen, finish_frozen,
    tests::{log_difference, run_anchor, write_logits},
};
use crate::{
    CpuConfig, CpuKernel, CudaCompute,
    cpu::Cpu,
    cuda::Cuda,
    gguf::Gguf,
    mellum::{Network, config::VOCAB},
};
use std::{fs, path::Path};

fn replay(model: &Path, ids: &[u32], cutoff: usize, cpu_routes: &[Record]) -> Vec<f32> {
    let network = Network::load(
        Gguf::open(model).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    let mut work = network.workspace(8192).unwrap();
    let mut logits = vec![0.0; VOCAB];
    if cutoff > 0 {
        begin_frozen(cpu_routes);
        if cutoff == ids.len() {
            network
                .evaluate(ids, 0, &mut work, Some(&mut logits), false)
                .unwrap();
        } else {
            network
                .evaluate(&ids[..cutoff], 0, &mut work, None, false)
                .unwrap();
        }
        finish_frozen();
    }
    if cutoff < ids.len() {
        network
            .evaluate(&ids[cutoff..], cutoff, &mut work, Some(&mut logits), false)
            .unwrap();
    }
    logits
}

#[test]
#[ignore = "requires verified Q4 GGUF and exclusive CPU/GPU model slot"]
fn q4_route_freeze_prefix_cutoffs_at_960() {
    let model = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let manifest = std::env::var("INFERENCE_ROUTE_MANIFEST").expect("sealed 1056-token manifest");
    let output = std::env::var("INFERENCE_ROUTE_OUTPUT").expect("fresh output directory");
    let raw = fs::read_to_string(manifest).unwrap();
    let ids: Vec<u32> = raw
        .lines()
        .nth(3)
        .unwrap()
        .split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect();
    assert_eq!(ids.len(), 1057);
    fs::create_dir(&output).unwrap();
    let output = Path::new(&output);
    let model = Path::new(&model);
    let cpu = run_anchor(
        model,
        &ids[..960],
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        })
        .unwrap(),
    );
    write_logits(&output.join("CPU-960.f32"), &cpu.1);
    for cutoff in [0, 416, 928, 960] {
        let logits = replay(model, &ids[..960], cutoff, &cpu.0);
        write_logits(
            &output.join(format!("CUDA-FROZEN-THROUGH-{cutoff}-960.f32")),
            &logits,
        );
        log_difference(&format!("frozen_through_{cutoff}"), &cpu.1, &logits);
    }
}
