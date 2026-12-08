//! Isolate platform transcendental differences on one loaded packed CPU model.

use super::*;
use std::sync::atomic::Ordering;

#[test]
#[ignore = "requires the pinned Q8_0 Mellum model and an exclusive CPU slot"]
fn measure_platform_exp_and_rotations_on_fixed_inputs() {
    let path = std::env::var("INFERENCE_MATH_MODEL")
        .or_else(|_| std::env::var("INFERENCE_Q8_MODEL"))
        .unwrap();
    let manifest = fs::read_to_string(std::env::var("INFERENCE_ROUTE_MANIFEST").unwrap()).unwrap();
    let ids: Vec<u32> = manifest
        .lines()
        .nth(3)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(ids.len(), 1057);
    let out = std::path::PathBuf::from(std::env::var("INFERENCE_MATH_OUTPUT").unwrap());
    fs::create_dir(&out).unwrap();
    let cpu = Cpu::configured(crate::CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads: 24,
        affinity: None,
    })
    .unwrap();
    let net = Network::load(Gguf::open(Path::new(&path)).unwrap(), VOCAB, cpu).unwrap();
    let names = [
        (0, "NATIVE"),
        (1, "WIDE-TRIG"),
        (2, "WIDE-EXP"),
        (3, "BOTH"),
        (4, "PORTABLE-EXP"),
        (5, "WIDE-TRIG-PORTABLE-EXP"),
    ];
    let requested = std::env::var("INFERENCE_MATH_MODES").unwrap_or_else(|_| "0,1,2,3".to_owned());
    let modes: Vec<u8> = requested.split(',').map(|v| v.parse().unwrap()).collect();
    assert!(!modes.is_empty() && modes.iter().all(|m| *m < 6));
    assert_eq!(
        modes
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        modes.len()
    );
    for mode in modes {
        let name = names[mode as usize].1;
        crate::cpu::LIBM_PROBE.store(mode, Ordering::Relaxed);
        let mut work = net.workspace(1024).unwrap();
        let mut start = 0;
        let mut logits = vec![0.0; VOCAB];
        for end in [32, 128, 384, 960] {
            net.evaluate(&ids[start..end], start, &mut work, Some(&mut logits), false)
                .unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            let bytes: Vec<_> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
            fs::write(out.join(format!("{name}-{end}.f32")), bytes).unwrap();
            start = end;
        }
    }
    crate::cpu::LIBM_PROBE.store(0, Ordering::Relaxed);
}
