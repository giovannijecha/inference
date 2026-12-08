use super::*;
use crate::{CudaCompute, ops::WeightType};

/// A row with a single positive integer at its first column.
fn row(kind: WeightType, coefficient: u8) -> Vec<u8> {
    let (_, bytes) = kind.block();
    let mut raw = vec![0; bytes];
    raw[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    match kind {
        WeightType::Q8_0 => raw[2] = coefficient,
        WeightType::Q4K => {
            raw[4] = 1;
            raw[16] = coefficient;
        }
        WeightType::Q5_0 => {
            raw[2..6].fill(0xff);
            raw[6] = coefficient;
        }
        _ => unreachable!(),
    }
    raw
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_routes_keep_weights_and_slots_distinct_for_each_token() {
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    for (input_kind, output_kind) in [
        (WeightType::Q8_0, WeightType::Q8_0),
        (WeightType::Q4K, WeightType::Q5_0),
    ] {
        let width = input_kind.block().0;
        let inner = output_kind.block().0;
        d.begin_weights().unwrap();
        let make = |kind, cols, rows, coefficient| {
            d.matrix(kind, cols, rows, row(kind, coefficient).repeat(rows))
                .unwrap()
        };
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for id in 0..64 {
            gate.push(make(input_kind, width, inner, 1 + id % 5));
            up.push(make(input_kind, width, inner, 1 + id % 3));
            down.push(make(output_kind, inner, width, 1 + id % 7));
        }
        d.finish_weights().unwrap();
        let table = OnceLock::new();
        for count in [1, 3] {
            let mut input = vec![0.0; count * width];
            let mut router = vec![-80.0; count * 64];
            let mut expected = vec![0.0; count];
            for token in 0..count {
                let x = 0.125 * (1 + token) as f32;
                input[token * width] = x;
                let first = 27 * token;
                for id in 0..64 {
                    if (id + 64 - first) % 64 >= 8 {
                        continue;
                    }
                    router[token * 64 + id] = 0.0;
                    let g = x * (1 + id % 5) as f32;
                    let u = x * (1 + id % 3) as f32;
                    let y = g / (1.0 + (-g).exp()) * u * (1 + id % 7) as f32;
                    expected[token] += 0.125 * y;
                }
            }
            let input = d.vector(input).unwrap();
            let mut router = d.vector(router).unwrap();
            let mut output = d.scratch(count * width).unwrap();
            d.routed_ffn(
                &table,
                [&gate, &up, &down],
                &input,
                &mut output,
                &mut router,
                &mut d.scratch(count * 8 * inner).unwrap(),
                &mut d.scratch(count * 8 * inner).unwrap(),
                &mut d.scratch(count * 8 * width).unwrap(),
                &d.scratch(2048).unwrap(),
                count,
            )
            .unwrap();
            let mut result = vec![0.0; count * width];
            output.download_f32(&mut result).unwrap();
            for (row, wanted) in result.chunks_exact(width).zip(expected) {
                assert!(
                    row.iter().all(|&y| (y - wanted).abs() <= 2e-6),
                    "{input_kind:?} {wanted} {}",
                    row[0]
                );
            }
        }
    }
}

fn dense_q4k(seed: usize) -> Vec<u8> {
    let mut block = vec![0; 144];
    block[..4].copy_from_slice(&[0x00, 0x30, 0x00, 0x2c]);
    for (i, byte) in block[4..].iter_mut().enumerate() {
        *byte = ((seed * 31 + i * 17 + 3) % 256) as u8;
    }
    block
}

#[test]
#[ignore = "requires a CUDA device"]
fn grouped_q4_routes_preserve_raw_rows_and_final_branch() {
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    let (width, inner) = (256, 256);
    d.begin_weights().unwrap();
    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut down = Vec::new();
    for expert in 0_usize..64 {
        let make = |role: usize| {
            let bytes: Vec<u8> = (0..inner)
                .flat_map(|row| dense_q4k(expert * 257 + role * 4093 + row))
                .collect();
            d.matrix(WeightType::Q4K, width, inner, bytes).unwrap()
        };
        gate.push(make(0));
        up.push(make(1));
        down.push(
            d.matrix(
                WeightType::Q5_0,
                inner,
                width,
                row(WeightType::Q5_0, (1 + expert % 7) as u8).repeat(width * inner / 32),
            )
            .unwrap(),
        );
    }
    d.finish_weights().unwrap();
    let table = OnceLock::new();
    let addresses = d.expert_table(&table, [&gate, &up, &down]).unwrap();
    for count in [8, 16, 32] {
        for repeated in [false, true] {
            let routes = count * 8;
            let mut scores = vec![-100.0; count * 64];
            for token in 0..count {
                for slot in 0..8 {
                    let expert = if repeated {
                        slot
                    } else {
                        (token * 7 + slot * 5) % 64
                    };
                    scores[token * 64 + expert] = 8.0 - slot as f32;
                }
            }
            let input_host: Vec<f32> = (0..count * width)
                .map(|i| ((i * 19 % 101) as f32 - 50.0) / 97.0)
                .collect();
            let input = d.vector(input_host).unwrap();
            let router = d.vector(scores.clone()).unwrap();
            launch!(d, MellumRoutes, [dim(count),1,1], 32; router.pointer()).unwrap();
            let base_gate = d.scratch(routes * inner).unwrap();
            let base_up = d.scratch(routes * inner).unwrap();
            launch!(d, RoutedProject, [dim(inner.div_ceil(4)*2),dim(routes),1], 128;
                addresses.addresses.pointer(), router.pointer(), input.pointer(),
                base_gate.pointer(), base_up.pointer(),
                dim(width), dim(inner), 4_u32, 0_u32)
            .unwrap();
            let plan = d.scratch(crate::mellum::group_plan_words(count)).unwrap();
            let max_groups = crate::mellum::group_plan_groups(count);
            let group_gate = d.scratch(routes * inner).unwrap();
            let group_up = d.scratch(routes * inner).unwrap();
            launch!(d, RoutedGroupPlan, [1,1,1], 64;
                router.pointer(), plan.pointer(), group_gate.pointer(), group_up.pointer(),
                dim(count), dim(inner), dim(max_groups))
            .unwrap();
            launch!(d, RoutedProjectGrouped, [dim(inner.div_ceil(4)*2),dim(max_groups),1], 128;
                addresses.addresses.pointer(), input.pointer(), group_gate.pointer(), group_up.pointer(),
                plan.pointer(), dim(width), dim(inner), dim(count), dim(max_groups)).unwrap();
            let read = |buffer: &Buffer| {
                let mut values = vec![0.0; routes * inner];
                buffer.download_f32(&mut values).unwrap();
                values
            };
            for (name, left, right) in [
                ("gate", read(&base_gate), read(&group_gate)),
                ("up", read(&base_up), read(&group_up)),
            ] {
                for (i, (a, b)) in left.iter().zip(&right).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{name} count={count} repeated={repeated} lane={i}"
                    );
                }
            }
            let mut words = vec![0.0; plan.len()];
            plan.download_f32(&mut words).unwrap();
            let active = words[routes + 3 * max_groups].to_bits() as usize;
            assert!(active <= max_groups);
            let mut seen = vec![0; routes];
            for word in &words[..routes] {
                seen[word.to_bits() as usize] += 1;
            }
            assert!(seen.iter().all(|&count| count == 1));
            let full = |grouped: bool| {
                Cuda::set_grouped_routes(grouped);
                let mut router = d.vector(scores.clone()).unwrap();
                let mut output = d.scratch(count * width).unwrap();
                d.routed_ffn(
                    &table,
                    [&gate, &up, &down],
                    &input,
                    &mut output,
                    &mut router,
                    &mut d.scratch(routes * inner).unwrap(),
                    &mut d.scratch(routes * inner).unwrap(),
                    &mut d.scratch(routes * width).unwrap(),
                    &plan,
                    count,
                )
                .unwrap();
                let mut values = vec![0.0; count * width];
                output.download_f32(&mut values).unwrap();
                values
            };
            let ordinary = full(false);
            let grouped = full(true);
            Cuda::set_grouped_routes(false);
            assert!(
                ordinary
                    .iter()
                    .zip(&grouped)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            Cuda::set_encoded_diagnostic_sum(3, 0xff);
            let serial = full(false);
            Cuda::set_encoded_diagnostic_sum(5, 0xff);
            let row_group = full(false);
            Cuda::set_encoded_diagnostic_sum(0, 0xff);
            assert!(
                serial
                    .iter()
                    .zip(&row_group)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "strict grouped rows count={count} repeated={repeated}"
            );
            println!(
                "count={count} repeated={repeated} active_groups={active} raw_and_branch_bitwise=true"
            );
        }
    }
}
mod affine;
mod down_mma;
mod plan;
mod reuse;
