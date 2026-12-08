//! Q/K normalization and rotary on identical trained projection rows.

use super::{difference, save_row, saved_hidden};
use crate::{
    CpuKernel, CudaCompute,
    cpu::{Cpu, Matrix as CpuMatrix},
    cuda::Cuda,
    gguf::Gguf,
    ops::{Attention, Batch, Ops, Sequence},
};
use std::path::Path;

#[test]
#[ignore = "requires pinned LFM3 GGUF and valid first-global pre-mixer rows"]
fn first_global_same_input_prepare() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let stage_path = std::env::var("INFERENCE_LFM_PROJECTION_DIR").expect("saved pre-mixer rows");
    let output_path =
        std::env::var("INFERENCE_LFM_PREPARE_DIR").expect("private Q/K output directory");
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
    let config = super::super::config::Config::read(&gguf).unwrap();
    let h = config.heads;
    let factors = gguf.floats("rope_freqs.weight", &[h.width / 2]).unwrap();
    let frequencies: Vec<f32> = factors
        .into_iter()
        .enumerate()
        .map(|(pair, factor)| config.full_base.powf(-((2 * pair) as f32) / h.width as f32) / factor)
        .collect();
    let q_norm = gguf.floats("blk.2.attn_q_norm.weight", &[h.width]).unwrap();
    let k_norm = gguf.floats("blk.2.attn_k_norm.weight", &[h.width]).unwrap();
    let q_tensor = gguf
        .take_matrix("blk.2.attn_q.weight", 2048, h.query_width())
        .unwrap();
    let k_tensor = gguf
        .take_matrix("blk.2.attn_k.weight", 2048, h.kv_width())
        .unwrap();
    let q_matrix = CpuMatrix::new(
        q_tensor.kind(),
        2048,
        gguf.read_matrix(&q_tensor).unwrap(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let k_matrix = CpuMatrix::new(
        k_tensor.kind(),
        2048,
        gguf.read_matrix(&k_tensor).unwrap(),
        CpuKernel::Scalar,
    )
    .unwrap();
    let cpu = Cpu::serial(CpuKernel::Scalar);
    let gpu = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = gpu.enter().unwrap();
    let d_q_norm = gpu.vector(q_norm.clone()).unwrap();
    let d_k_norm = gpu.vector(k_norm.clone()).unwrap();
    let d_freqs = gpu.vector(frequencies.clone()).unwrap();
    let rotary_batch = Batch {
        start: 16_319,
        count: 1,
    };
    let mut cpu_rotary = cpu.rotation_buffer(h.width / 2).unwrap();
    cpu.rotations(
        &frequencies,
        Sequence {
            batch: rotary_batch,
            ids: &(),
        },
        &mut cpu_rotary,
    )
    .unwrap();
    let mut rotary_ids = gpu.ids(1).unwrap();
    gpu.prepare_batch(rotary_batch, &[0], &mut rotary_ids)
        .unwrap();
    let mut gpu_rotary = gpu.rotation_buffer(h.width / 2).unwrap();
    gpu.rotations(
        &d_freqs,
        Sequence {
            batch: rotary_batch,
            ids: &rotary_ids,
        },
        &mut gpu_rotary,
    )
    .unwrap();
    let mut device_rotary = vec![0.0; h.width];
    gpu.probe_download(&gpu_rotary, &mut device_rotary).unwrap();
    let host_rotary: Vec<f32> = cpu_rotary
        .iter()
        .flat_map(|&(sin, cos)| [sin, cos])
        .collect();
    eprintln!(
        "same_position_rotary={:?}",
        difference(&host_rotary, &device_rotary)
    );
    let pinned_rotary = gpu.vector(host_rotary).unwrap();
    let identity_rotary = gpu
        .vector((0..h.width / 2).flat_map(|_| [0.0, 1.0]).collect())
        .unwrap();
    let batch = Batch { start: 0, count: 1 };
    let mut ids = gpu.ids(1).unwrap();
    gpu.prepare_batch(batch, &[0], &mut ids).unwrap();
    for (origin, input) in &inputs {
        let mut q = vec![0.0; h.query_width()];
        let mut k = vec![0.0; h.kv_width()];
        q_matrix.project(input, &mut q);
        k_matrix.project(input, &mut k);
        let mut cpu_q = q.clone();
        let mut cpu_k = k.clone();
        let mut cpu_cache = cpu.kv_state(1, h).unwrap();
        let v = vec![0.0; h.kv_width()];
        let gates = vec![0.0; h.query];
        let mut cpu_output = vec![0.0; h.query_width()];
        let mut cpu_scores = vec![0.0; 1];
        cpu.attention(
            &mut cpu_cache,
            Attention {
                sequence: Sequence { batch, ids: &() },
                heads: h,
                window: None,
                epsilon: config.epsilon,
                q_norm: &q_norm,
                k_norm: &k_norm,
                rotations: &cpu_rotary,
                q: &mut cpu_q,
                k: &mut cpu_k,
                v: &v,
                gates: &gates,
                output: &mut cpu_output,
                scores: &mut cpu_scores,
            },
        )
        .unwrap();
        let mut cpu_norm_q = q.clone();
        let mut cpu_norm_k = k.clone();
        crate::cpu::rms_norm_heads(&mut cpu_norm_q, &q_norm, config.epsilon);
        crate::cpu::rms_norm_heads(&mut cpu_norm_k, &k_norm, config.epsilon);
        let mut norm_q = gpu.vector(q.clone()).unwrap();
        let mut norm_k = gpu.vector(k.clone()).unwrap();
        let mut norm_cache = gpu.kv_state(1, h).unwrap();
        let norm_v = gpu.vector(vec![0.0; h.kv_width()]).unwrap();
        let norm_gates = gpu.vector(vec![0.0; h.query]).unwrap();
        let mut norm_output = gpu.scratch(h.query_width()).unwrap();
        let mut norm_scores = gpu.attention_scratch(1, h).unwrap();
        gpu.attention(
            &mut norm_cache,
            Attention {
                sequence: Sequence { batch, ids: &ids },
                heads: h,
                window: None,
                epsilon: config.epsilon,
                q_norm: &d_q_norm,
                k_norm: &d_k_norm,
                rotations: &identity_rotary,
                q: &mut norm_q,
                k: &mut norm_k,
                v: &norm_v,
                gates: &norm_gates,
                output: &mut norm_output,
                scores: &mut norm_scores,
            },
        )
        .unwrap();
        let mut actual_norm_q = vec![0.0; h.query_width()];
        let mut actual_norm_k = vec![0.0; h.kv_width()];
        gpu.probe_download(&norm_q, &mut actual_norm_q).unwrap();
        gpu.probe_download(&norm_k, &mut actual_norm_k).unwrap();
        eprintln!(
            "input={origin} same_input_qk_norm_q={:?} k={:?}",
            difference(&cpu_norm_q, &actual_norm_q),
            difference(&cpu_norm_k, &actual_norm_k)
        );
        let mut gpu_q = gpu.vector(q.clone()).unwrap();
        let mut gpu_k = gpu.vector(k.clone()).unwrap();
        let gpu_v = gpu.vector(v).unwrap();
        let gpu_gates = gpu.vector(gates).unwrap();
        let mut gpu_output = gpu.scratch(h.query_width()).unwrap();
        let mut gpu_scores = gpu.attention_scratch(1, h).unwrap();
        let mut gpu_cache = gpu.kv_state(1, h).unwrap();
        gpu.attention(
            &mut gpu_cache,
            Attention {
                sequence: Sequence { batch, ids: &ids },
                heads: h,
                window: None,
                epsilon: config.epsilon,
                q_norm: &d_q_norm,
                k_norm: &d_k_norm,
                rotations: &gpu_rotary,
                q: &mut gpu_q,
                k: &mut gpu_k,
                v: &gpu_v,
                gates: &gpu_gates,
                output: &mut gpu_output,
                scores: &mut gpu_scores,
            },
        )
        .unwrap();
        let mut actual_q = vec![0.0; h.query_width()];
        let mut actual_k = vec![0.0; h.kv_width()];
        gpu.probe_download(&gpu_q, &mut actual_q).unwrap();
        gpu.probe_download(&gpu_k, &mut actual_k).unwrap();
        eprintln!(
            "input={origin} same_input_prepared_q={:?} k={:?}",
            difference(&cpu_q, &actual_q),
            difference(&cpu_k, &actual_k)
        );
        let mut pinned_q = gpu.vector(q).unwrap();
        let mut pinned_k = gpu.vector(k).unwrap();
        let mut pinned_cache = gpu.kv_state(1, h).unwrap();
        let mut pinned_output = gpu.scratch(h.query_width()).unwrap();
        let mut pinned_scores = gpu.attention_scratch(1, h).unwrap();
        gpu.attention(
            &mut pinned_cache,
            Attention {
                sequence: Sequence { batch, ids: &ids },
                heads: h,
                window: None,
                epsilon: config.epsilon,
                q_norm: &d_q_norm,
                k_norm: &d_k_norm,
                rotations: &pinned_rotary,
                q: &mut pinned_q,
                k: &mut pinned_k,
                v: &gpu_v,
                gates: &gpu_gates,
                output: &mut pinned_output,
                scores: &mut pinned_scores,
            },
        )
        .unwrap();
        let mut actual_pinned_q = vec![0.0; h.query_width()];
        let mut actual_pinned_k = vec![0.0; h.kv_width()];
        gpu.probe_download(&pinned_q, &mut actual_pinned_q).unwrap();
        gpu.probe_download(&pinned_k, &mut actual_pinned_k).unwrap();
        eprintln!(
            "input={origin} pinned_rotary_prepared_q={:?} k={:?}",
            difference(&cpu_q, &actual_pinned_q),
            difference(&cpu_k, &actual_pinned_k)
        );
        save_row(
            Path::new(&output_path),
            3,
            &format!("{origin}-q-cpu"),
            &cpu_q,
        );
        save_row(
            Path::new(&output_path),
            3,
            &format!("{origin}-q-cuda"),
            &actual_q,
        );
        save_row(
            Path::new(&output_path),
            3,
            &format!("{origin}-k-cpu"),
            &cpu_k,
        );
        save_row(
            Path::new(&output_path),
            3,
            &format!("{origin}-k-cuda"),
            &actual_k,
        );
    }
}
