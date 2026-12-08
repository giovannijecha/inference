use super::*;

#[test]
#[ignore = "requires a CUDA device"]
fn direct_mma_matches_ordinary_expert_rows_in_original_route_slots() {
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    let (columns, rows) = (256, 80);
    d.begin_weights().unwrap();
    let make = |role: usize| -> Vec<_> {
        (0..64)
            .map(|expert| {
                let raw = (0..rows)
                    .flat_map(|row| dense_q4k(role * 997 + expert * 43 + row))
                    .collect();
                d.matrix(WeightType::Q4K, columns, rows, raw).unwrap()
            })
            .collect()
    };
    let gate = make(0);
    let up = make(1);
    d.finish_weights().unwrap();
    let table = OnceLock::new();
    let table = d.expert_table(&table, [&gate, &up, &gate]).unwrap();
    for (count, repeated) in [(16, false), (37, false), (64, true), (73, true)] {
        let routes = count * 8;
        let mut router = vec![0.0; count * 64];
        let mut experts = vec![0; routes];
        for (i, expert) in experts.iter_mut().enumerate() {
            let (token, slot) = (i / 8, i % 8);
            *expert = if repeated {
                slot
            } else {
                (token * 7 + slot * 5) % 64
            };
            router[token * 64 + slot] = *expert as f32;
        }
        let router = d.vector(router).unwrap();
        let input = d
            .vector(
                (0..count * columns)
                    .map(|i| {
                        if i % 691 == 2 {
                            f32::from_bits(5)
                        } else {
                            (i as i32 * 17 % 117 - 43) as f32 / 97.0
                        }
                    })
                    .collect(),
            )
            .unwrap();
        let plan = d.scratch(crate::mellum::group_plan_words(count)).unwrap();
        let gate_output = d.scratch(routes * rows).unwrap();
        let up_output = d.scratch(routes * rows).unwrap();
        d.q4_routed_affine(
            table,
            &router,
            &input,
            [&gate_output, &up_output],
            &plan,
            (columns, rows, count),
        )
        .unwrap();
        for (matrices, output) in [(&gate, &gate_output), (&up, &up_output)] {
            let mut selected = vec![0.0; routes * rows];
            output.download_f32(&mut selected).unwrap();
            let mut expected = vec![0.0; count * rows];
            let mut direct = d.scratch(expected.len()).unwrap();
            for (expert, matrix) in matrices.iter().enumerate() {
                if !experts.contains(&expert) {
                    continue;
                }
                d.q4_affine_projection(matrix, &input, &mut direct, count, None)
                    .unwrap();
                direct.download_f32(&mut expected).unwrap();
                for (i, &id) in experts.iter().enumerate() {
                    if id != expert {
                        continue;
                    }
                    let wanted = &expected[(i / 8) * rows..][..rows];
                    let actual = &selected[i * rows..][..rows];
                    assert!(
                        wanted
                            .iter()
                            .zip(actual)
                            .all(|(&a, &b)| a.is_finite() && a.to_bits() == b.to_bits()),
                        "count={count} route={i} expert={expert}"
                    );
                }
            }
        }
    }
}
