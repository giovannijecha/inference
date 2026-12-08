//! Measure ordinary Q4_K prefill projections and tile size on a trained prefix.

use super::*;
use std::collections::BTreeMap;

#[test]
#[ignore = "requires a pinned Mellum GGUF, packed CPU anchor and exclusive CUDA device"]
fn measure_trained_q4_affine_prefill() {
    let path = std::env::var("INFERENCE_Q4_MODEL").unwrap();
    let manifest = fs::read_to_string(std::env::var("INFERENCE_ROUTE_MANIFEST").unwrap()).unwrap();
    let input: Vec<u32> = manifest
        .lines()
        .nth(3)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(input.len(), 1057);
    let cpu = saved_vector(Path::new(&std::env::var("INFERENCE_CPU_960").unwrap()));
    assert!(cpu.iter().all(|v| v.is_finite()));
    let output = std::path::PathBuf::from(std::env::var("INFERENCE_AFFINE_OUTPUT").unwrap());
    fs::create_dir(&output).unwrap();
    Cuda::set_q4_panel_probe(std::env::var("INFERENCE_AFFINE_PANELS").as_deref() == Ok("1"));
    let net = Network::load(
        Gguf::open(Path::new(&path)).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    Cuda::set_q4_panel_probe(false);
    net.device
        .set_warp_route_probe(std::env::var("INFERENCE_ROUTE_WARP").as_deref() == Ok("1"));
    let routed = std::env::var("INFERENCE_AFFINE_ROUTED").as_deref() == Ok("1");
    let cases = if routed {
        vec![
            (32, false, false),
            (32, true, true),
            (128, false, false),
            (128, true, false),
            (128, false, true),
            (128, true, true),
        ]
    } else {
        vec![
            (32, false, false),
            (32, true, false),
            (128, false, false),
            (128, true, false),
        ]
    };
    let mut previous = BTreeMap::new();
    for &(tile, mma, experts) in &cases {
        Cuda::set_q4_affine_probe(mma);
        Cuda::set_routed_affine_probe(experts);
        let mut work = net.stage.tile_workspace(&net.device, 8192, tile).unwrap();
        net.evaluate(&input[..tile], 0, &mut work, None, false)
            .unwrap();
    }
    println!(
        "tile\tmma\trouted_mma\trows\teval_us\tprojection_calls\texpert_calls\tmax_abs_vs_cpu\tmax_index\tabove_1e-4\twinner"
    );
    for &(tile, mma, experts) in cases.iter().chain(cases.iter().rev()) {
        Cuda::set_q4_affine_probe(mma);
        Cuda::set_routed_affine_probe(experts);
        let mut work = net.stage.tile_workspace(&net.device, 8192, tile).unwrap();
        let mut logits = vec![0.0; VOCAB];
        let start = Instant::now();
        net.evaluate(&input[..960], 0, &mut work, Some(&mut logits), false)
            .unwrap();
        let micros = start.elapsed().as_micros();
        let calls = Cuda::set_q4_affine_probe(false);
        let expert_calls = Cuda::set_routed_affine_probe(false);
        assert_eq!(calls != 0, mma);
        assert_eq!(expert_calls != 0, experts);
        assert!(logits.iter().all(|v| v.is_finite()));
        let (max, index, above) = difference(&logits, &cpu);
        let winner = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        println!(
            "{tile}\t{mma}\t{experts}\t960\t{micros}\t{calls}\t{expert_calls}\t{max}\t{index}\t{above}\t{winner}"
        );
        let bytes: Vec<_> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
        if let Some(first) = previous.get(&(tile, mma, experts)) {
            assert!(first == &bytes, "unstable repeated projection");
        } else {
            let mode = if mma { "MMA" } else { "ORDINARY" };
            let suffix = if experts { "-ROUTED" } else { "" };
            fs::write(output.join(format!("Q4-{mode}-{tile}{suffix}.f32")), &bytes).unwrap();
            previous.insert((tile, mma, experts), bytes);
        }
    }
}
