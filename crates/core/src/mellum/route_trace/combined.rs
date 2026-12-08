//! One full-prefix numerical candidate shared with the LFM attention work.

use super::{
    Record,
    tests::{log_difference, run_anchor, write_logits, write_trace},
};
use crate::{CpuConfig, CpuKernel, CudaCompute, cpu::Cpu, cuda::Cuda, mellum::config::VOCAB};
use std::{fs, path::Path, sync::atomic::Ordering};

fn route_difference(cpu: &[Record], gpu: &[Record]) -> (usize, Option<(usize, usize)>) {
    assert_eq!(cpu.len(), gpu.len());
    let mut count = 0;
    let mut first = None;
    for (reference, actual) in cpu.iter().zip(gpu) {
        assert_eq!(
            (reference.position, reference.layer),
            (actual.position, actual.layer)
        );
        if reference.selected != actual.selected {
            count += 1;
            first.get_or_insert((reference.position, reference.layer));
        }
    }
    (count, first)
}

#[test]
#[ignore = "requires verified Q4 GGUF and exclusive CPU/GPU model slot"]
fn q4_ordered_attention_and_canonical_rotations_at_960() {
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
    let prefix = std::env::var("INFERENCE_COMBINED_PREFIX")
        .ok()
        .map_or(960, |value| value.parse::<usize>().unwrap());
    assert!((1..=960).contains(&prefix));
    let math_mode = std::env::var("INFERENCE_COMBINED_MATH_MODE")
        .ok()
        .map_or(0, |value| value.parse::<u8>().unwrap());
    assert!(math_mode <= 7);
    let tile: usize = std::env::var("INFERENCE_COMBINED_TILE")
        .ok()
        .map_or(32, |value| value.parse().unwrap());
    assert!(matches!(tile, 32 | 128 | 256 | 512 | 1024));
    let score_mode: u8 = std::env::var("INFERENCE_COMBINED_SCORE_MODE")
        .ok()
        .map_or(0, |value| value.parse().unwrap());
    assert!(score_mode <= 4);
    let parallel_exp = std::env::var("INFERENCE_COMBINED_PARALLEL_EXP").as_deref() == Ok("1");
    let certified_sum = std::env::var("INFERENCE_COMBINED_CERTIFIED_SUM").as_deref() == Ok("1");
    assert!(!certified_sum || parallel_exp);
    let only_ordered = std::env::var("INFERENCE_COMBINED_ONLY_ORDERED")
        .ok()
        .as_deref()
        == Some("1");
    fs::create_dir(&output).unwrap();
    let output = Path::new(&output);
    let model = Path::new(&model);
    crate::cpu::LIBM_PROBE.store(math_mode, Ordering::Relaxed);
    println!(
        "prefix={prefix} cpu_math_mode={math_mode} cuda_tile={tile} score_mode={score_mode} parallel_exp={parallel_exp} certified_sum={certified_sum}"
    );
    let cpu = run_anchor(
        model,
        &ids[..prefix],
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        })
        .unwrap(),
    );
    assert_eq!(cpu.1.len(), VOCAB);
    write_logits(&output.join(format!("CPU-{prefix}.f32")), &cpu.1);
    write_trace(&output.join("CPU-ROUTES.bin"), &cpu.0);
    let include_projection_order = std::env::var("INFERENCE_COMBINED_PROJECTIONS")
        .ok()
        .as_deref()
        == Some("1");
    let roles = std::env::var("INFERENCE_COMBINED_ROLES")
        .ok()
        .map_or(6, |value| value.parse().unwrap());
    let projection_mode = std::env::var("INFERENCE_COMBINED_PROJECTION_MODE")
        .ok()
        .map_or(2, |value| value.parse::<u8>().unwrap());
    assert!((2..=5).contains(&projection_mode));
    let mut cases = vec![];
    if !only_ordered {
        cases.push(("baseline", false, false, 0, 0xff));
        cases.push(("ordered_canonical", true, true, 0, 0xff));
    }
    if include_projection_order {
        cases.push((
            "ordered_canonical_projection",
            true,
            true,
            projection_mode,
            roles,
        ));
    } else if only_ordered {
        cases.push(("ordered_canonical", true, true, 0, 0xff));
    }
    for (label, ordered, canonical, mode, roles) in cases {
        Cuda::set_gpu_order_long_attention(ordered);
        Cuda::set_gpu_score_mode(score_mode);
        Cuda::set_gpu_parallel_exp(parallel_exp);
        Cuda::set_gpu_certified_sum(certified_sum);
        Cuda::set_canonical_rotations(canonical);
        Cuda::set_encoded_diagnostic_sum(mode, roles);
        Cuda::set_q4_panel_probe(mode == 5);
        let device = Cuda::open(0, CudaCompute::F32).unwrap();
        device.routed_probe_tile.store(tile, Ordering::Relaxed);
        let started = std::time::Instant::now();
        let gpu = run_anchor(model, &ids[..prefix], device);
        println!("{label} loaded_eval_us={}", started.elapsed().as_micros());
        Cuda::set_q4_panel_probe(false);
        write_logits(&output.join(format!("{label}-{prefix}.f32")), &gpu.1);
        write_trace(&output.join(format!("{label}-ROUTES.bin")), &gpu.0);
        let (mismatches, first) = route_difference(&cpu.0, &gpu.0);
        println!("{label} route_mismatches={mismatches} first_route_mismatch={first:?}");
        let max_mass_error = cpu
            .0
            .iter()
            .zip(&gpu.0)
            .filter(|(a, b)| a.selected == b.selected)
            .flat_map(|(a, b)| a.weights.iter().zip(b.weights))
            .map(|(a, b)| (*a - b).abs())
            .fold(0.0_f32, f32::max);
        let unequal_bits = cpu
            .1
            .iter()
            .zip(&gpu.1)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "{label} max_equal_route_mass_error={max_mass_error} unequal_logit_bits={unequal_bits}"
        );
        log_difference(label, &cpu.1, &gpu.1);
    }
    Cuda::set_encoded_diagnostic_sum(0, 0xff);
    Cuda::set_gpu_order_long_attention(false);
    Cuda::set_gpu_score_mode(0);
    Cuda::set_gpu_parallel_exp(false);
    Cuda::set_gpu_certified_sum(false);
    Cuda::set_canonical_rotations(false);
    crate::cpu::LIBM_PROBE.store(0, Ordering::Relaxed);
}
