//! Same prepared Q/K/V on the first trained global-attention decode row.

use super::{
    begin_capture, difference, ids, ids_for, save_row, saved_last_for, saved_prefix,
    saved_prefix_for, take_capture,
};
use crate::{
    CudaCompute,
    cpu::{dot, softmax},
    cuda::Cuda,
    gguf::Gguf,
    lfm3::Network,
};
use std::{fs, path::Path};

fn saved_winners(path: &Path) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    let mut offset = 20;
    for _ in 0..2 {
        let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4 + count * 4;
    }
    let count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
    assert_eq!(count, 65);
    bytes[offset + 4..offset + 4 + count * 4]
        .chunks_exact(4)
        .map(|part| u32::from_le_bytes(part.try_into().unwrap()))
        .collect()
}

pub(super) fn winner(logits: &[f32]) -> u32 {
    assert!(logits.iter().all(|value| value.is_finite()));
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map_or(0, |(id, _)| id as u32)
}

struct Restore(bool);
impl Drop for Restore {
    fn drop(&mut self) {
        if self.0 {
            Cuda::set_gpu_order_long_attention(false);
            Cuda::set_gpu_score_mode(0);
            Cuda::set_gpu_phase_timing(false);
            Cuda::set_gpu_parallel_exp(false);
            Cuda::set_gpu_certified_sum(false);
        } else {
            Cuda::set_cpu_order_long_attention(false);
        }
    }
}

struct RotaryRestore;
impl Drop for RotaryRestore {
    fn drop(&mut self) {
        Cuda::set_canonical_rotations(false);
    }
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and 16K trained GPU replay"]
fn first_global_same_prepared_attention() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let output_path =
        std::env::var("INFERENCE_LFM_ATTENTION_DIR").expect("private attention output directory");
    let path = Path::new(&model_path);
    let ids = ids(&crate::Tokenizer::from_gguf(path).unwrap());
    let mut gpu = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    gpu.layers.truncate(3);
    let heads = gpu.config.heads;
    let mut work = gpu.workspace(16_384).unwrap();
    gpu.evaluate(&ids[..16_319], 0, &mut work, None, false)
        .unwrap();
    let mut logits = vec![0.0; 128_000];
    begin_capture();
    gpu.evaluate(&ids[16_319..], 16_319, &mut work, Some(&mut logits), false)
        .unwrap();
    let captured = take_capture();
    let row = |name| {
        captured
            .iter()
            .find(|(label, _)| *label == name)
            .unwrap()
            .1
            .as_slice()
    };
    let (keys, values) = work.probe_global_kv(&gpu.device, 2, 16_320, heads).unwrap();
    let (strict_scores, strict_probabilities, strict_attended) = work
        .probe_strict_attention_stages(&gpu.device, 2, 16_319, heads, row("q"), row("gates"))
        .unwrap();
    Cuda::set_gpu_score_mode(1);
    let (fast_scores, fast_probabilities, fast_attended) = work
        .probe_strict_attention_stages(&gpu.device, 2, 16_319, heads, row("q"), row("gates"))
        .unwrap();
    Cuda::set_gpu_score_mode(2);
    let (shared_scores, shared_probabilities, shared_attended) = work
        .probe_strict_attention_stages(&gpu.device, 2, 16_319, heads, row("q"), row("gates"))
        .unwrap();
    Cuda::set_gpu_parallel_exp(true);
    let (_, parallel_probabilities, parallel_attended) = work
        .probe_strict_attention_stages(&gpu.device, 2, 16_319, heads, row("q"), row("gates"))
        .unwrap();
    Cuda::set_gpu_parallel_exp(false);
    Cuda::set_gpu_score_mode(0);
    let stride = heads.kv_width();
    let width = heads.width;
    let group = heads.query / heads.kv;
    let scale = (width as f32).sqrt().recip();
    let mut reference = vec![0.0; heads.query_width()];
    let mut scores = vec![0.0; 16_320];
    let mut score_worst = (0.0, 0);
    let mut probability_worst = (0.0, 0);
    let mut fast_score_worst = (0.0, 0);
    let mut fast_probability_worst = (0.0, 0);
    let mut shared_score_worst = (0.0, 0);
    let mut shared_probability_worst = (0.0, 0);
    let mut parallel_probability_delta = (0.0, 0);
    for head in 0..heads.query {
        let query = &row("q")[head * width..(head + 1) * width];
        let kv_head = head / group;
        for (time, score) in scores.iter_mut().enumerate() {
            let begin = time * stride + kv_head * width;
            *score = dot(query, &keys[begin..begin + width]) * scale;
        }
        let score_delta = difference(
            &scores,
            &strict_scores[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
        );
        if score_delta.0 > score_worst.0 {
            score_worst = (score_delta.0, head);
        }
        let fast_score_delta = difference(
            &scores,
            &fast_scores[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
        );
        if fast_score_delta.0 > fast_score_worst.0 {
            fast_score_worst = (fast_score_delta.0, head);
        }
        let shared_score_delta = difference(
            &scores,
            &shared_scores[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
        );
        if shared_score_delta.0 > shared_score_worst.0 {
            shared_score_worst = (shared_score_delta.0, head);
        }
        softmax(&mut scores);
        let probability_delta = difference(
            &scores,
            &strict_probabilities[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
        );
        if probability_delta.0 > probability_worst.0 {
            probability_worst = (probability_delta.0, head);
        }
        let fast_probability_delta = difference(
            &scores,
            &fast_probabilities[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
        );
        if fast_probability_delta.0 > fast_probability_worst.0 {
            fast_probability_worst = (fast_probability_delta.0, head);
        }
        let shared_probability_delta = difference(
            &scores,
            &shared_probabilities[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
        );
        if shared_probability_delta.0 > shared_probability_worst.0 {
            shared_probability_worst = (shared_probability_delta.0, head);
        }
        let parallel_delta = difference(
            &shared_probabilities[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
            &parallel_probabilities[head * (16_384 + 2)..head * (16_384 + 2) + scores.len()],
        );
        if parallel_delta.0 > parallel_probability_delta.0 {
            parallel_probability_delta = (parallel_delta.0, head);
        }
        let output = &mut reference[head * width..(head + 1) * width];
        for (time, &probability) in scores.iter().enumerate() {
            let begin = time * stride + kv_head * width;
            for (dst, &value) in output.iter_mut().zip(&values[begin..begin + width]) {
                *dst += probability * value;
            }
        }
        let gate = (1.0 + (-row("gates")[head]).exp()).recip();
        for value in output {
            *value *= gate;
        }
    }
    eprintln!(
        "same_prepared_attention={} positions={} score={score_worst:?} probability={probability_worst:?} strict_value={:?} fast_score={fast_score_worst:?} fast_probability={fast_probability_worst:?} fast_value={:?} shared_score={shared_score_worst:?} shared_probability={shared_probability_worst:?} shared_value={:?} parallel_prob_delta={parallel_probability_delta:?} parallel_value_delta={:?} current={:?}",
        heads.query,
        scores.len(),
        difference(&reference, &strict_attended),
        difference(&reference, &fast_attended),
        difference(&reference, &shared_attended),
        difference(&shared_attended, &parallel_attended),
        difference(&reference, row("attended"))
    );
    let output = Path::new(&output_path);
    save_row(output, 3, "same-prepared-cpu-attended", &reference);
    save_row(output, 3, "same-prepared-strict-attended", &strict_attended);
    save_row(output, 3, "same-prepared-fast-attended", &fast_attended);
    save_row(output, 3, "same-prepared-shared-attended", &shared_attended);
    save_row(
        output,
        3,
        "same-prepared-parallel-attended",
        &parallel_attended,
    );
    for name in ["q", "k", "v", "gates", "attended"] {
        save_row(output, 3, &format!("same-prepared-cuda-{name}"), row(name));
    }
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and sealed packed CPU/CUDA anchors"]
fn cpu_order_global_attention_full_prefix_against_packed_anchor() {
    strict_global_attention_full_prefix(false);
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and sealed packed CPU/CUDA anchors"]
fn gpu_order_global_attention_full_prefix_against_packed_anchor() {
    strict_global_attention_full_prefix(true);
}

fn strict_global_attention_full_prefix(gpu_order: bool) {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let cpu_path = std::env::var("INFERENCE_LFM_CPU_ANCHOR").expect("saved packed CPU anchor");
    let cuda_path = std::env::var("INFERENCE_LFM_CUDA_ANCHOR").ok();
    let output_path =
        std::env::var("INFERENCE_LFM_CANDIDATE_DIR").expect("private candidate output");
    let path = Path::new(&model_path);
    let capacity = std::env::var("INFERENCE_LFM_ATTENTION_CAPACITY")
        .expect("8K, 16K or 32K strict attention capacity")
        .parse::<usize>()
        .unwrap();
    let ids = ids_for(&crate::Tokenizer::from_gguf(path).unwrap(), capacity);
    let canonical = std::env::var("INFERENCE_LFM_CANONICAL_ROTARY").is_ok_and(|value| value == "1");
    let fast_score = std::env::var("INFERENCE_LFM_FAST_SCORE").is_ok_and(|value| value == "1");
    let shared_attention =
        std::env::var("INFERENCE_LFM_SHARED_ATTENTION").is_ok_and(|value| value == "1");
    let score_mode = std::env::var("INFERENCE_LFM_SCORE_MODE").map_or_else(
        |_| {
            if shared_attention {
                2
            } else {
                u8::from(fast_score)
            }
        },
        |value| value.parse::<u8>().expect("score mode 0 through 4"),
    );
    assert!(score_mode <= 4);
    let phase_timing = std::env::var("INFERENCE_LFM_PHASE_TIMING").is_ok_and(|value| value == "1");
    let parallel_exp = std::env::var("INFERENCE_LFM_PARALLEL_EXP").is_ok_and(|value| value == "1");
    let certified_sum =
        std::env::var("INFERENCE_LFM_CERTIFIED_SUM").is_ok_and(|value| value == "1");
    assert!(!certified_sum || parallel_exp);
    let prefill_only = std::env::var("INFERENCE_LFM_STRICT_PREFILL_ONLY").is_ok_and(|v| v == "1");
    assert!(!prefill_only || gpu_order);
    let label = match (
        gpu_order,
        score_mode,
        parallel_exp,
        certified_sum,
        fast_score,
    ) {
        (false, ..) => "cpu-order-global",
        (true, 4, _, true, _) => "gpu-key-rows-certified",
        (true, 4, true, _, _) => "gpu-key-rows-parallel",
        (true, 4, ..) => "gpu-key-rows",
        (true, 3, true, ..) => "gpu-shared4-parallel",
        (true, 3, ..) => "gpu-shared4",
        (true, 2, true, ..) => "gpu-shared-parallel",
        (true, 2, ..) => "gpu-shared-attention",
        (true, _, _, _, true) => "gpu-fast-score-global",
        _ => "gpu-order-global",
    };
    Cuda::set_canonical_rotations(canonical);
    let _rotary_restore = RotaryRestore;
    let prefix = capacity - 64;
    let net = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    if gpu_order {
        Cuda::set_gpu_score_mode(score_mode);
        Cuda::set_gpu_phase_timing(phase_timing);
        Cuda::set_gpu_parallel_exp(parallel_exp);
        Cuda::set_gpu_certified_sum(certified_sum);
        Cuda::set_gpu_order_long_attention(true);
    } else {
        Cuda::set_cpu_order_long_attention(true);
    }
    let _restore = Restore(gpu_order);
    let mut work = net.workspace(capacity).unwrap();
    net.evaluate(&ids[..prefix - 1], 0, &mut work, None, false)
        .unwrap();
    if prefill_only {
        Cuda::set_gpu_order_long_attention(false);
    }
    let mut logits = vec![0.0; 128_000];
    net.evaluate(
        &ids[prefix - 1..prefix],
        prefix - 1,
        &mut work,
        Some(&mut logits),
        false,
    )
    .unwrap();
    let global_layers = net
        .config
        .kinds
        .iter()
        .filter(|&&kind| matches!(kind, super::super::config::LayerKind::GlobalAttention))
        .count();
    let attention_layers = net
        .config
        .kinds
        .iter()
        .filter(|&&kind| !matches!(kind, super::super::config::LayerKind::ShortConv))
        .count();
    let selected_layers = if gpu_order {
        attention_layers
    } else {
        global_layers
    };
    let stats = if gpu_order {
        Cuda::gpu_order_attention_stats()
    } else {
        Cuda::cpu_order_attention_stats()
    };
    eprintln!(
        "strict_attention_stats={stats:?} global_layers={global_layers} attention_layers={attention_layers} canonical_rotary={canonical} gpu_order={gpu_order} score_mode={score_mode} phase_timing={phase_timing} parallel_exp={parallel_exp} certified_sum={certified_sum} prefill_only={prefill_only}"
    );
    let strict_prefix = prefix - usize::from(prefill_only);
    assert!(stats.0 >= selected_layers);
    assert_eq!(stats.1, selected_layers * strict_prefix);
    assert_eq!(stats.2, strict_prefix - 1);
    let cpu = saved_prefix_for(Path::new(&cpu_path), capacity);
    let baseline_cuda = cuda_path
        .as_ref()
        .map(|path| saved_prefix_for(Path::new(path), capacity));
    let expected_winners = saved_winners(Path::new(&cpu_path));
    if let Some(path) = &cuda_path {
        assert_eq!(expected_winners, saved_winners(Path::new(path)));
    }
    let mut observed_winners = vec![winner(&logits)];
    let prefix_error = difference(&logits, &cpu);
    eprintln!("candidate_vs_packed_cpu={prefix_error:?}");
    if let Some(baseline_cuda) = &baseline_cuda {
        eprintln!(
            "baseline_cuda_vs_packed_cpu={:?}",
            difference(baseline_cuda, &cpu)
        );
        eprintln!(
            "candidate_vs_baseline_cuda={:?}",
            difference(&logits, baseline_cuda)
        );
    }
    save_row(
        Path::new(&output_path),
        prefix,
        &format!(
            "{label}{}-prefix",
            if prefill_only { "-prefill-only" } else { "" }
        ),
        &logits,
    );
    if gpu_order {
        assert!(prefix_error.0 <= 1e-4 && prefix_error.2 == 0);
    }
    for (offset, &token) in ids[prefix..capacity].iter().enumerate() {
        net.evaluate(
            &[token],
            prefix + offset,
            &mut work,
            Some(&mut logits),
            false,
        )
        .unwrap();
        observed_winners.push(winner(&logits));
    }
    let winner_mismatches = observed_winners
        .iter()
        .zip(&expected_winners)
        .filter(|(left, right)| left != right)
        .count();
    eprintln!(
        "forced_winners={} mismatches={winner_mismatches}",
        observed_winners.len()
    );
    assert_eq!(observed_winners, expected_winners);
    let device_memory = net.device.memory().unwrap();
    eprintln!(
        "strict_device_memory allocated={} peak={} free={} total={}",
        device_memory.allocated,
        device_memory.peak_allocated,
        device_memory.free,
        device_memory.total
    );
    let tail_stats = if gpu_order {
        Cuda::gpu_order_attention_stats()
    } else {
        Cuda::cpu_order_attention_stats()
    };
    eprintln!("strict_attention_tail_stats={tail_stats:?}");
    let strict_end = if prefill_only {
        strict_prefix
    } else {
        capacity
    };
    assert_eq!(tail_stats.1, selected_layers * strict_end);
    assert_eq!(tail_stats.2, strict_end - 1);
    let cpu_last = saved_last_for(Path::new(&cpu_path), capacity);
    let cuda_last = cuda_path
        .as_ref()
        .map(|path| saved_last_for(Path::new(path), capacity));
    let last_error = difference(&logits, &cpu_last);
    eprintln!("candidate_last_vs_packed_cpu={last_error:?}");
    if let Some(cuda_last) = &cuda_last {
        eprintln!(
            "baseline_last_vs_packed_cpu={:?}",
            difference(cuda_last, &cpu_last)
        );
        eprintln!(
            "candidate_last_vs_baseline_cuda={:?}",
            difference(&logits, cuda_last)
        );
    }
    save_row(
        Path::new(&output_path),
        capacity,
        &format!(
            "{label}{}-last",
            if prefill_only { "-prefill-only" } else { "" }
        ),
        &logits,
    );
    if gpu_order {
        assert!(last_error.0 <= 1e-4 && last_error.2 == 0);
    }
}

#[test]
#[ignore = "requires pinned LFM3 GGUF and saved 16K packed CPU/CUDA anchors"]
fn canonical_rotary_full_prefix_against_packed_anchor() {
    let model_path = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let cpu_path = std::env::var("INFERENCE_LFM_CPU_ANCHOR").expect("saved packed CPU anchor");
    let cuda_path = std::env::var("INFERENCE_LFM_CUDA_ANCHOR").expect("saved CUDA anchor");
    let output_path =
        std::env::var("INFERENCE_LFM_CANDIDATE_DIR").expect("private candidate output");
    let path = Path::new(&model_path);
    let ids = ids(&crate::Tokenizer::from_gguf(path).unwrap());
    Cuda::set_canonical_rotations(true);
    let _restore = RotaryRestore;
    let net = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    let mut work = net.workspace(16_384).unwrap();
    net.evaluate(&ids[..16_319], 0, &mut work, None, false)
        .unwrap();
    let mut logits = vec![0.0; 128_000];
    net.evaluate(&ids[16_319..], 16_319, &mut work, Some(&mut logits), false)
        .unwrap();
    let cpu = saved_prefix(Path::new(&cpu_path));
    let baseline_cuda = saved_prefix(Path::new(&cuda_path));
    eprintln!("canonical_vs_packed_cpu={:?}", difference(&logits, &cpu));
    eprintln!(
        "baseline_cuda_vs_packed_cpu={:?}",
        difference(&baseline_cuda, &cpu)
    );
    eprintln!(
        "canonical_vs_baseline_cuda={:?}",
        difference(&logits, &baseline_cuda)
    );
    save_row(
        Path::new(&output_path),
        16_320,
        "canonical-rotary-prefix",
        &logits,
    );
}
