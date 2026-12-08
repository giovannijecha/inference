//! Isolate exact route reuse and full-precision MMA grouping on trained weights.

use super::*;
use std::collections::BTreeMap;

#[test]
#[ignore = "requires the pinned Q4 model and an exclusive CUDA device"]
fn trained_routed_pipeline_full_vocab_crossover() {
    let path = std::env::var("INFERENCE_Q4_MODEL").unwrap();
    let manifest = fs::read_to_string(std::env::var("INFERENCE_RAW_MANIFEST").unwrap()).unwrap();
    let fields: Vec<_> = manifest.trim().split('\t').collect();
    assert_eq!(fields.len(), 3);
    assert_eq!(fields[1], "64");
    let ids: Vec<u32> = fields[2]
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let prefix: usize = std::env::var("INFERENCE_PIPELINE_PREFIX")
        .unwrap()
        .parse()
        .unwrap();
    let tile: usize = std::env::var("INFERENCE_RAW_TILE")
        .unwrap()
        .parse()
        .unwrap();
    assert!(prefix >= tile && prefix <= ids.len() && matches!(tile, 128 | 256));
    let output = std::path::PathBuf::from(std::env::var("INFERENCE_PIPELINE_OUTPUT").unwrap());
    fs::create_dir(&output).unwrap();
    Cuda::set_q4_panel_probe(true);
    let net = Network::load(
        Gguf::open(Path::new(&path)).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    Cuda::set_q4_panel_probe(false);
    net.device.set_warp_route_probe(true);
    Cuda::set_q4_affine_probe(true);
    Cuda::set_routed_affine_probe(true);
    let mut first = BTreeMap::<u8, Vec<f32>>::new();
    let choose = |mode| {
        Cuda::set_routed_reuse_probe(mode >= 1);
        Cuda::set_routed_down_mma_probe(mode >= 2);
        Cuda::set_parallel_route_plan(mode >= 3);
        Cuda::set_attention_pair_probe(mode >= 4);
    };
    for mode in 0..=4 {
        choose(mode);
        let mut work = net
            .stage
            .tile_workspace(&net.device, ids.len() + 64, tile)
            .unwrap();
        net.evaluate(&ids[..tile], 0, &mut work, None, false)
            .unwrap();
    }
    println!(
        "mode\tprefix\ttile\teval_us\tmax_abs_vs_base\tabove_1e-4\tunequal_bits_vs_base\twinner"
    );
    for mode in [0, 1, 1, 0, 2, 3, 3, 2, 3, 4, 4, 3] {
        choose(mode);
        let mut work = net
            .stage
            .tile_workspace(&net.device, ids.len() + 64, tile)
            .unwrap();
        let mut logits = vec![0.0; VOCAB];
        let start = Instant::now();
        net.evaluate(&ids[..prefix], 0, &mut work, Some(&mut logits), false)
            .unwrap();
        let elapsed = start.elapsed().as_micros();
        assert!(logits.iter().all(|v| v.is_finite()));
        let base = first.get(&0).unwrap_or(&logits);
        let (max, _, above) = difference(&logits, base);
        let bits = base
            .iter()
            .zip(&logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let winner = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        println!("{mode}\t{prefix}\t{tile}\t{elapsed}\t{max}\t{above}\t{bits}\t{winner}");
        if let Some(previous) = first.get(&mode) {
            assert!(
                previous
                    .iter()
                    .zip(&logits)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "unstable repeat mode={mode}"
            );
        } else {
            fs::write(
                output.join(format!("MODE-{mode}.f32")),
                logits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            first.insert(mode, logits);
        }
    }
    for (a, b) in [(0, 1), (2, 3), (3, 4)] {
        assert!(
            first[&a]
                .iter()
                .zip(&first[&b])
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "route reuse changed full logits modes={a}/{b}"
        );
    }
    Cuda::reset_routed_reuse_probe();
    Cuda::set_routed_down_mma_probe(false);
    Cuda::reset_parallel_route_plan();
    Cuda::reset_attention_pair_probe();
    Cuda::set_routed_affine_probe(false);
    Cuda::set_q4_affine_probe(false);
}
