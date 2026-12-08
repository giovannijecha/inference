//! Same trained row, scalar CPU and both original CUDA Q8 projection paths.

use super::{difference, saved_hidden};
use crate::{CpuKernel, CudaCompute, cpu::Matrix as CpuMatrix, cuda::Cuda, gguf::Gguf, ops::Ops};
use std::path::Path;

#[test]
#[ignore = "requires pinned LFM3 GGUF and valid first-global pre-mixer rows"]
fn first_global_same_input_q8_projection() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let stage_path = std::env::var("INFERENCE_LFM_PROJECTION_DIR").expect("saved pre-mixer rows");
    let stage = Path::new(&stage_path);
    let inputs = [
        (
            "cpu",
            saved_hidden(&stage.join("depth-03-pre_mixer_norm-cpu.bin"), 2048),
        ),
        (
            "cuda",
            saved_hidden(&stage.join("depth-03-pre_mixer_norm-cuda.bin"), 2048),
        ),
    ];
    let mut gguf = Gguf::open(Path::new(&model_path)).unwrap();
    let device = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = device.enter().unwrap();
    for (role, columns, rows) in [
        ("attn_q", 2048, 2048),
        ("attn_k", 2048, 512),
        ("attn_v", 2048, 512),
        ("attn_gate", 2048, 16),
    ] {
        let tensor = gguf
            .take_matrix(&format!("blk.2.{role}.weight"), columns, rows)
            .unwrap();
        let bytes = gguf.read_matrix(&tensor).unwrap();
        let cpu = CpuMatrix::new(tensor.kind(), columns, bytes.clone(), CpuKernel::Scalar).unwrap();
        let gpu = device.matrix(tensor.kind(), columns, rows, bytes).unwrap();
        for (origin, input) in &inputs {
            let mut reference = vec![0.0; rows];
            cpu.project(input, &mut reference);
            let one = device.vector(input.clone()).unwrap();
            let mut two_rows = input.clone();
            two_rows.extend_from_slice(input);
            let two = device.vector(two_rows).unwrap();
            let mut one_output = device.scratch(rows).unwrap();
            let mut two_output = device.scratch(rows * 2).unwrap();
            let bulk = device.vector(input.repeat(128)).unwrap();
            let mut bulk_output = device.scratch(rows * 128).unwrap();
            device.project(&gpu, &one, &mut one_output, 1).unwrap();
            device.project(&gpu, &two, &mut two_output, 2).unwrap();
            device.project(&gpu, &bulk, &mut bulk_output, 128).unwrap();
            let mut one_host = vec![0.0; rows];
            let mut two_host = vec![0.0; rows * 2];
            let mut bulk_host = vec![0.0; rows * 128];
            device.probe_download(&one_output, &mut one_host).unwrap();
            device.probe_download(&two_output, &mut two_host).unwrap();
            device.probe_download(&bulk_output, &mut bulk_host).unwrap();
            eprintln!(
                "role={role} input={origin} cpu_vs_current={:?} cpu_vs_batch={:?} cpu_vs_bulk={:?} batch_duplicate={:?}",
                difference(&reference, &one_host),
                difference(&reference, &two_host[..rows]),
                difference(&reference, &bulk_host[..rows]),
                difference(&two_host[..rows], &two_host[rows..])
            );
        }
    }
}
