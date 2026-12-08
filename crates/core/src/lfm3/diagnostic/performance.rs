//! Mirrored same-process execution probe; numerical anchors remain separate.

use super::{difference, ids_for, save_row, saved_prefix_for};
use crate::{CudaCompute, cuda::Cuda, gguf::Gguf, lfm3::Network};
use std::{path::Path, time::Instant};

struct Restore;
impl Drop for Restore {
    fn drop(&mut self) {
        Cuda::set_gpu_order_long_attention(false);
        Cuda::set_gpu_score_mode(0);
        Cuda::set_gpu_phase_timing(false);
        Cuda::set_gpu_parallel_exp(false);
        Cuda::set_gpu_certified_sum(false);
    }
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and sealed packed CPU prefix anchor"]
fn mirrored_attention_prefix_modes() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let anchor_path = std::env::var("INFERENCE_LFM_CPU_ANCHOR").expect("packed CPU anchor");
    let output_path = std::env::var("INFERENCE_LFM_PAIR_DIR").expect("private pair output");
    let capacity = std::env::var("INFERENCE_LFM_ATTENTION_CAPACITY")
        .expect("8K, 16K or 32K context")
        .parse::<usize>()
        .unwrap();
    assert!(matches!(capacity, 8192 | 16_384 | 32_768));
    let score_mode = std::env::var("INFERENCE_LFM_PAIR_SCORE_MODE")
        .map_or(1, |value| value.parse::<u8>().unwrap());
    assert!(matches!(score_mode, 1 | 2 | 3 | 4));
    let base_mode = std::env::var("INFERENCE_LFM_PAIR_BASE_SCORE_MODE")
        .map_or(0, |value| value.parse::<u8>().unwrap());
    assert!(matches!(base_mode, 0 | 2 | 3 | 4));
    let parallel_exp =
        std::env::var("INFERENCE_LFM_PAIR_PARALLEL_EXP").is_ok_and(|value| value == "1");
    let certified_sum =
        std::env::var("INFERENCE_LFM_PAIR_CERTIFIED_SUM").is_ok_and(|value| value == "1");
    assert!(!certified_sum || parallel_exp);
    let prefix = capacity - 64;
    let path = Path::new(&model_path);
    let ids = ids_for(&crate::Tokenizer::from_gguf(path).unwrap(), capacity);
    let started = Instant::now();
    let net = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    eprintln!(
        "same_process_model_load_ms={:.1}",
        started.elapsed().as_secs_f64() * 1000.0
    );
    let _restore = Restore;
    let cpu = saved_prefix_for(Path::new(&anchor_path), capacity);
    for (index, mode) in [base_mode, score_mode, score_mode, base_mode]
        .into_iter()
        .enumerate()
    {
        let strict = mode != 0;
        Cuda::set_gpu_score_mode(mode);
        Cuda::set_gpu_parallel_exp(strict && parallel_exp);
        Cuda::set_gpu_certified_sum(mode == 4 && certified_sum);
        Cuda::set_gpu_order_long_attention(strict);
        let allocation = Instant::now();
        let mut work = net.workspace(capacity).unwrap();
        let workspace_ms = allocation.elapsed().as_secs_f64() * 1000.0;
        let started = Instant::now();
        net.evaluate(&ids[..prefix - 1], 0, &mut work, None, false)
            .unwrap();
        let prefill_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut logits = vec![0.0; 128_000];
        net.evaluate(
            &ids[prefix - 1..prefix],
            prefix - 1,
            &mut work,
            Some(&mut logits),
            false,
        )
        .unwrap();
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let error = difference(&logits, &cpu);
        if strict {
            assert!(error.0 <= 1e-4 && error.2 == 0);
        }
        eprintln!(
            "same_process_pair index={index} strict={strict} score_mode={mode} parallel_exp={parallel_exp} certified_sum={} workspace_ms={workspace_ms:.1} prefill_ms={prefill_ms:.1} total_ms={total_ms:.1} max_abs={} above={}",
            mode == 4 && certified_sum,
            error.0,
            error.2
        );
        save_row(
            Path::new(&output_path),
            prefix,
            &format!("pair-{index}-mode{mode}"),
            &logits,
        );
        drop(work);
    }
    let memory = net.device.memory().unwrap();
    eprintln!(
        "same_process_device_peak={} allocated={} free={}",
        memory.peak_allocated, memory.allocated, memory.free
    );
}
