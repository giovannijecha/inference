//! Real Q4_K_M full-network crossover for device-resident expert groups.

use super::*;

#[test]
#[ignore = "requires verified Q4 GGUF and exclusive CUDA model slot"]
fn q4_grouped_gate_up_full_logits_and_crossover() {
    let path = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let manifest = std::env::var("INFERENCE_ROUTE_MANIFEST").expect("sealed 1056-token manifest");
    let raw = fs::read_to_string(manifest).unwrap();
    let ids: Vec<u32> = raw
        .lines()
        .nth(3)
        .unwrap()
        .split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect();
    assert_eq!(ids.len(), 1057);
    let output = std::env::var("INFERENCE_GROUPED_OUTPUT").ok();
    if let Some(directory) = &output {
        fs::create_dir(directory).unwrap();
    }
    let net = Network::load(
        Gguf::open(Path::new(&path)).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    println!("count\tmode\teval_us\tbit_differences");
    for count in [1, 4, 8, 16, 32] {
        for grouped in [false, true] {
            Cuda::set_grouped_routes(grouped);
            let mut work = net.workspace(8192).unwrap();
            net.evaluate(&ids[..count], 0, &mut work, None, false)
                .unwrap();
        }
        let mut reference = Vec::new();
        let mut grouped_saved = false;
        for grouped in [false, true, true, false] {
            Cuda::set_grouped_routes(grouped);
            let mut work = net.workspace(8192).unwrap();
            let mut logits = vec![0.0; VOCAB];
            let start = Instant::now();
            net.evaluate(&ids[..count], 0, &mut work, Some(&mut logits), false)
                .unwrap();
            let elapsed = start.elapsed().as_micros();
            assert!(logits.iter().all(|value| value.is_finite()));
            let differing = if reference.is_empty() {
                reference = logits.clone();
                0
            } else {
                reference
                    .iter()
                    .zip(&logits)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            };
            println!(
                "{count}\t{}\t{elapsed}\t{differing}",
                if grouped { "grouped" } else { "current" }
            );
            assert_eq!(differing, 0, "grouped Q4 logits differ");
            if count == 32 && grouped && !grouped_saved {
                if let Some(directory) = &output {
                    let mut bytes = Vec::with_capacity(VOCAB * 4);
                    for value in logits {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    fs::write(Path::new(directory).join("COUNT-32-GROUPED.f32"), bytes).unwrap();
                    grouped_saved = true;
                }
            }
        }
        if count == 32 {
            if let Some(directory) = &output {
                let mut bytes = Vec::with_capacity(VOCAB * 4);
                for value in reference {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                fs::write(Path::new(directory).join("COUNT-32-CURRENT.f32"), bytes).unwrap();
            }
        }
    }
    Cuda::set_grouped_routes(false);
}
