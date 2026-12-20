use super::*;
use crate::cuda::device::dispatch::{dim, grid, launch};

#[test]
#[ignore = "requires a CUDA device"]
fn range_reduced_exp_is_cpu_gpu_reproducible() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let mut values: Vec<f32> = (-104_000..=89_000).map(|i| i as f32 / 1000.0).collect();
    let mut state = 0x4cd3_7b1a_u32;
    for _ in 0..262_144 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        values.push((state as i32 as f32) * (107.0 / 2_147_483_648.0));
    }
    values.extend([
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]);
    let gpu_input = d.vector(values.clone()).unwrap();
    let output = d.scratch(values.len()).unwrap();
    for wide in [false, true] {
        launch!(d, PortableExpProbe, grid(values.len(),256),256;
            gpu_input.pointer(), output.pointer(), dim(values.len()),u32::from(wide))
        .unwrap();
        let actual = download(&output, values.len());
        let mut max_ulp = 0;
        let mut different = 0;
        for (&x, &got) in values.iter().zip(&actual) {
            let cpu = if wide {
                cpu::portable::exp_wide(x)
            } else {
                cpu::portable::exp(x)
            };
            assert_eq!(cpu.to_bits(), got.to_bits(), "x={x}");
            let reference = f64::from(x).exp() as f32;
            let ulp = reference.to_bits().abs_diff(cpu.to_bits());
            max_ulp = max_ulp.max(ulp);
            different += usize::from(ulp != 0);
        }
        println!(
            "portable_exp wide={wide} values={} cpu_cuda_differences=0 different_from_f64_rounding={different} max_ulp={max_ulp}",
            values.len()
        );
        assert!(max_ulp <= 1);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn compensated_exp_certification_matches_wide_rounding() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let mut values: Vec<f32> = (-800_000..=800_000)
        .step_by(3)
        .map(|i| i as f32 / 10_000.0)
        .collect();
    let mut state = 0x9b2a_c47d_u32;
    for _ in 0..524_288 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        values.push((state as i32 as f32) * (80.0 / 2_147_483_648.0));
    }
    // Adjacent representable inputs around every range-reduction midpoint.
    for i in -1847..=1847 {
        let x = ((f64::from(i) + 0.5) * std::f64::consts::LN_2 / 16.0) as f32;
        for j in -2_i32..=2 {
            values.push(f32::from_bits((x.to_bits() as i32).wrapping_add(j) as u32));
        }
    }
    values.extend([
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -104.0,
        89.0,
    ]);
    let expected: Vec<_> = values.iter().map(|&v| cpu::portable::exp_wide(v)).collect();
    let mut cpu_fallbacks = 0;
    for (&v, &wide) in values.iter().zip(&expected) {
        let (got, fallback) = cpu::portable::exp_certified(v);
        assert_eq!(
            got.to_bits(),
            wide.to_bits(),
            "host x={v} fallback={fallback}"
        );
        cpu_fallbacks += usize::from(fallback);
    }
    let input = d.vector(values).unwrap();
    let output = d.scratch(expected.len()).unwrap();
    let fallbacks = d.scratch(expected.len()).unwrap();
    for certified in [false, true, true, false] {
        d.synchronize().unwrap();
        let start = std::time::Instant::now();
        for _ in 0..8 {
            launch!(d, PortableExpCertifiedProbe,grid(expected.len(),256),256;
                input.pointer(),output.pointer(),fallbacks.pointer(),dim(expected.len()),u32::from(certified)).unwrap();
        }
        d.synchronize().unwrap();
        let elapsed = start.elapsed().as_micros();
        let actual = download(&output, expected.len());
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "certified={certified} index={i} got={a} expected={b}"
            );
        }
        let fallback_count = download(&fallbacks, expected.len())
            .iter()
            .filter(|&&x| x != 0.0)
            .count();
        assert_eq!(
            fallback_count,
            if certified {
                cpu_fallbacks
            } else {
                expected.len()
            }
        );
        println!(
            "exp certified={certified} values={} fallback_count={fallback_count} calls=8 elapsed_us={elapsed}",
            expected.len()
        );
    }
}
