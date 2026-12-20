use super::*;

pub(super) fn matrix_bytes(kind: WeightType, cols: usize, rows: usize, seed: u32) -> Vec<u8> {
    let (values, bytes) = kind.block();
    let mut state = seed;
    let mut raw = Vec::with_capacity(rows * cols / values * bytes);
    for _ in 0..rows * cols / values {
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let scale: u16 = [0x2c00, 0x3000, 0x3400, 0x3800][(next() % 4) as usize];
        raw.extend(scale.to_le_bytes());
        raw.extend((2..bytes).map(|_| next()));
    }
    raw
}

#[test]
#[ignore = "requires a CUDA device"]
fn reused_q8_and_q5_routes_preserve_every_intermediate_bit() {
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    let width = 256;
    let inner = 128;
    for down_kind in [WeightType::Q8_0, WeightType::Q5_0] {
        d.begin_weights().unwrap();
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for expert in 0..64 {
            for (list, kind, rows, cols, seed) in [
                (&mut gate, WeightType::Q8_0, inner, width, 1 + expert),
                (&mut up, WeightType::Q8_0, inner, width, 97 + expert),
                (&mut down, down_kind, width, inner, 199 + expert),
            ] {
                list.push(
                    d.matrix(kind, cols, rows, matrix_bytes(kind, cols, rows, seed))
                        .unwrap(),
                );
            }
        }
        d.finish_weights().unwrap();
        let table = OnceLock::new();
        for (count, repeated) in [(8, false), (17, false), (32, true), (128, false)] {
            let routes = count * 8;
            let x: Vec<_> = (0..count * width)
                .map(|i| (i as f32 % 119.0 - 59.0) * 0.0004)
                .collect();
            let mut scores = vec![-4.0; count * 64];
            for token in 0..count {
                for slot in 0..8 {
                    let id = if repeated {
                        slot
                    } else {
                        (token * 9 + slot * 7) % 64
                    };
                    scores[token * 64 + id] = 0.5 - slot as f32 / 31.0;
                }
            }
            let x = d.vector(x).unwrap();
            let mut router = d.vector(scores.clone()).unwrap();
            let mut output = d.scratch(count * width).unwrap();
            let mut gates = d.scratch(routes * inner).unwrap();
            let mut ups = d.scratch(routes * inner).unwrap();
            let mut projected = d.scratch(routes * width).unwrap();
            let plan = d
                .scratch(crate::ops::routed_plan_words(count, 8, 64))
                .unwrap();
            let mut baseline = vec![];
            for reuse in [false, true, true, false] {
                Cuda::set_routed_reuse_probe(reuse);
                router.upload_f32(&scores).unwrap();
                d.synchronize().unwrap();
                let start = std::time::Instant::now();
                d.routed_ffn(
                    &table,
                    [&gate, &up, &down],
                    &x,
                    &mut output,
                    &mut router,
                    &mut gates,
                    &mut ups,
                    &mut projected,
                    &plan,
                    count,
                )
                .unwrap();
                d.synchronize().unwrap();
                let us = start.elapsed().as_micros();
                let mut actual = Vec::new();
                for b in [&router, &gates, &ups, &projected, &output] {
                    let mut v = vec![0.0; b.len()];
                    b.download_f32(&mut v).unwrap();
                    assert!(v.iter().all(|x| x.is_finite()));
                    actual.extend(v.into_iter().map(f32::to_bits));
                }
                if baseline.is_empty() {
                    baseline = actual;
                } else {
                    assert_eq!(baseline.len(), actual.len());
                    assert!(
                        baseline.iter().zip(&actual).all(|(a, b)| a == b),
                        "count={count} repeated={repeated} kind={down_kind:?}"
                    );
                }
                println!(
                    "kind={down_kind:?} count={count} repeated={repeated} reuse={reuse} elapsed_us={us}"
                );
            }
            Cuda::reset_routed_reuse_probe();
        }
    }
}
