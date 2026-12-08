use super::*;

fn reference(row: &[u8], kind: WeightType, input: &[f32]) -> (f64, f64) {
    let mut sum = 0.0;
    let mut absolute = 0.0;
    for (block, x) in row.chunks_exact(kind.block().1).zip(input.chunks_exact(32)) {
        let scale = match u16::from_le_bytes(block[..2].try_into().unwrap()) {
            0x2c00 => 0.0625,
            0x3000 => 0.125,
            0x3400 => 0.25,
            0x3800 => 0.5,
            _ => panic!("wrong fixture scale"),
        };
        for (k, &v) in x.iter().enumerate() {
            let code = if kind == WeightType::Q8_0 {
                i32::from(block[2 + k] as i8)
            } else {
                let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
                let low = (block[6 + k % 16] >> (4 * (k / 16))) & 15;
                i32::from(low) + (((high >> k) & 1) as i32) * 16 - 16
            };
            let product = f64::from(v) * f64::from(code) * scale;
            sum += product;
            absolute += product.abs();
        }
    }
    (sum, absolute)
}

#[test]
#[ignore = "requires a CUDA device"]
fn all_down_mma_digits_preserve_route_slots_and_f64_dot_accuracy() {
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    let (columns, rows) = (256, 80);
    for kind in [WeightType::Q8_0, WeightType::Q5_0] {
        let weights: Vec<_> = (0..64)
            .map(|id| super::reuse::matrix_bytes(kind, columns, rows, 1901 + id))
            .collect();
        d.begin_weights().unwrap();
        let matrices: Vec<_> = weights
            .iter()
            .map(|raw| d.matrix(kind, columns, rows, raw.clone()).unwrap())
            .collect();
        d.finish_weights().unwrap();
        let table = OnceLock::new();
        let table = d
            .expert_table(&table, [&matrices, &matrices, &matrices])
            .unwrap();
        for repeated in [false, true] {
            let mut anchor = Vec::new();
            for count in [1, 8, 17, 32, 73] {
                let routes = count * 8;
                let mut coefficients = vec![0.0; count * 64];
                let experts: Vec<_> = (0..routes)
                    .map(|route| {
                        if repeated {
                            route % 8
                        } else {
                            (route * 23 + route / 8 * 13) % 64
                        }
                    })
                    .collect();
                for (route, &expert) in experts.iter().enumerate() {
                    coefficients[(route / 8) * 64 + route % 8] = expert as f32;
                }
                let router = d.vector(coefficients).unwrap();
                let source: Vec<_> = (0..routes * columns)
                    .map(|i| match i % 691 {
                        2 => f32::from_bits(5),
                        4 => -1e-12,
                        _ => (i as i32 * 17 % 117 - 43) as f32 / 97.0,
                    })
                    .collect();
                let input = d.vector(source.clone()).unwrap();
                let plan = d.scratch(crate::mellum::group_plan_words(count)).unwrap();
                let output = d.scratch(routes * rows).unwrap();
                d.routed_down_mma(
                    table,
                    &router,
                    &input,
                    &output,
                    &plan,
                    (columns, rows, count),
                    false,
                )
                .unwrap();
                let mut result = vec![0.0; routes * rows];
                output.download_f32(&mut result).unwrap();
                let reused = d.vector(vec![0.0; routes * rows]).unwrap();
                d.routed_down_mma(
                    table,
                    &router,
                    &input,
                    &reused,
                    &plan,
                    (columns, rows, count),
                    true,
                )
                .unwrap();
                let mut repeated_result = vec![0.0; routes * rows];
                reused.download_f32(&mut repeated_result).unwrap();
                assert!(
                    result
                        .iter()
                        .zip(&repeated_result)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                if anchor.is_empty() {
                    anchor = result.clone();
                } else {
                    assert!(
                        anchor
                            .iter()
                            .zip(&result)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                let row_bytes = columns / 32 * kind.block().1;
                let mut maximum = 0.0_f64;
                for (r, (&expert, values)) in
                    experts.iter().zip(source.chunks_exact(columns)).enumerate()
                {
                    for (row, raw) in weights[expert].chunks_exact(row_bytes).enumerate() {
                        let (want, absolute) = reference(raw, kind, values);
                        let got = f64::from(result[r * rows + row]);
                        let error = (want - got).abs();
                        maximum = maximum.max(error);
                        assert!(
                            error <= 2e-6 * absolute.max(1.0),
                            "{kind:?} r={r} row={row} got={got} want={want}"
                        );
                    }
                }
                println!(
                    "down_mma kind={kind:?} count={count} repeated={repeated} max_abs={maximum}"
                );
            }
        }
    }
}
