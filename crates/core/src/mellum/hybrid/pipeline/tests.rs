use super::*;
use crate::{CpuConfig, CpuKernel, CudaCompute, mellum::config::VOCAB};
use std::{collections::BTreeMap, fs, path::Path, time::Instant};

#[test]
#[ignore = "requires the pinned GGUF metadata, no weight allocation"]
fn pinned_mellum_mixed_weight_inventory() {
    let path = std::env::var("INFERENCE_HYBRID_MODEL").unwrap();
    let gguf = Gguf::open(Path::new(&path)).unwrap();
    let config = Config::read(&gguf, VOCAB).unwrap();
    assert!(matches!(config.file_type, 7 | 18));
    let budget = 7_u64 * 1024 * 1024 * 1024;
    let draft = 1_766_609_280_u64;
    println!("gpu_layers\tresident_bytes\tunder_7gib\twith_bf16_head_under_7gib");
    for layers in 1..LAYERS {
        let bytes = resident_weight_bytes(&gguf, LAYERS - layers).unwrap();
        println!(
            "{layers}\t{bytes}\t{}\t{}",
            bytes <= budget,
            bytes + draft <= budget
        );
    }
}

#[test]
#[ignore = "requires a pinned mixed Mellum model and exclusive CPU/GPU slot"]
fn trained_hybrid_pipeline_keeps_every_state_bit_at_fixed_tile() {
    let model = std::env::var("INFERENCE_HYBRID_MODEL").unwrap();
    let raw = fs::read_to_string(std::env::var("INFERENCE_RAW_MANIFEST").unwrap()).unwrap();
    let fields: Vec<_> = raw.trim().split('\t').collect();
    assert_eq!(fields.len(), 3);
    let ids: Vec<u32> = fields[2]
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let prefix: usize = std::env::var("INFERENCE_HYBRID_PREFIX")
        .unwrap()
        .parse()
        .unwrap();
    let layers: usize = std::env::var("INFERENCE_HYBRID_LAYERS")
        .unwrap()
        .parse()
        .unwrap();
    assert!((256..=ids.len() - 8).contains(&prefix));
    let output = std::env::var("INFERENCE_HYBRID_OUTPUT").unwrap();
    let output = Path::new(&output);
    fs::create_dir(output).unwrap();
    let net = Hybrid::load(
        Gguf::open(Path::new(&model)).unwrap(),
        VOCAB,
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        })
        .unwrap(),
        Cuda::open(0, CudaCompute::F32).unwrap(),
        layers,
    )
    .unwrap();
    let mut first = BTreeMap::<(usize, bool), Vec<f32>>::new();
    println!(
        "device_tile\tpipeline\tprefix_us\tlast_us\twinner\tmax_abs_vs_32\tunequal_bits_vs_32"
    );
    for tile in [32, 128] {
        net.gpu.routed_probe_tile.store(tile, Ordering::Relaxed);
        for pipeline in [false, true, true, false] {
            ACTIVE.store(pipeline, Ordering::Relaxed);
            let mut work = net.workspace(8192).unwrap();
            let mut logits = vec![0.0; VOCAB];
            let t = Instant::now();
            net.evaluate(&ids[..prefix], 0, &mut work, Some(&mut logits), false)
                .unwrap();
            let prefill = t.elapsed().as_micros();
            let prefill_vector = logits.clone();
            let mut forced = Vec::new();
            let tail = Instant::now();
            for (i, &token) in ids[prefix..].iter().take(8).enumerate() {
                net.evaluate(&[token], prefix + i, &mut work, Some(&mut logits), false)
                    .unwrap();
                forced.extend_from_slice(&logits);
            }
            let last = tail.elapsed().as_micros();
            let base = first
                .get(&(32, false))
                .map_or(prefill_vector.as_slice(), |v| &v[..VOCAB]);
            let max = prefill_vector
                .iter()
                .zip(base)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let bits = prefill_vector
                .iter()
                .zip(base)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let winner = prefill_vector
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            println!("{tile}\t{pipeline}\t{prefill}\t{last}\t{winner}\t{max}\t{bits}");
            let mut all = prefill_vector;
            all.extend(forced);
            assert!(all.iter().all(|v| v.is_finite()));
            if let Some(prior) = first.get(&(tile, false)) {
                assert!(
                    prior
                        .iter()
                        .zip(&all)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "hybrid pipeline changed a logit at tile={tile}"
                );
            }
            if let Some(prior) = first.get(&(tile, pipeline)) {
                assert!(
                    prior
                        .iter()
                        .zip(&all)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            } else {
                fs::write(
                    output.join(format!("TILE-{tile}-PIPELINE-{pipeline}.f32")),
                    all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
                )
                .unwrap();
                first.insert((tile, pipeline), all);
            }
        }
    }
    ACTIVE.store(false, Ordering::Relaxed);
}
