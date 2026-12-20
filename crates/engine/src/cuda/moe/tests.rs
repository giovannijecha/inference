use super::*;
use crate::{CudaCompute, ops::WeightType};

/// A row with a single positive integer at its first column.
fn row(kind: WeightType, coefficient: u8) -> Vec<u8> {
    if kind == WeightType::Bf16 {
        let mut raw = vec![0; 32 * 2];
        let bits = ((f32::from(coefficient)).to_bits() >> 16) as u16;
        raw[..2].copy_from_slice(&bits.to_le_bytes());
        return raw;
    }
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
    verify_resident_routes(CudaCompute::F32, 2e-6);
}

#[test]
#[ignore = "requires a CUDA device"]
fn balanced_routed_ffn_matches_scalar_cpu() {
    verify_resident_routes(CudaCompute::Balanced, 2e-2);
}

fn verify_resident_routes(compute: CudaCompute, tolerance: f32) {
    let d = Cuda::open(0, compute).unwrap();
    let _guard = d.enter().unwrap();
    for (input_kind, output_kind) in [
        (WeightType::Q8_0, WeightType::Q8_0),
        (WeightType::Q4K, WeightType::Q8_0),
        (WeightType::Q4K, WeightType::Q5_0),
        (WeightType::Bf16, WeightType::Bf16),
    ] {
        let width = if input_kind == WeightType::Bf16 {
            32
        } else {
            input_kind.block().0
        };
        let inner = if output_kind == WeightType::Bf16 {
            32
        } else {
            output_kind.block().0
        };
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
        for (count, stride) in [(1, 27), (3, 27), (4, 3)] {
            let mut input = vec![0.0; count * width];
            let mut router = vec![-80.0; count * 64];
            let mut expected = vec![0.0; count];
            for token in 0..count {
                let x = 0.125 * (1 + token) as f32;
                input[token * width] = x;
                let first = stride * token;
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
                    row.iter().all(|&y| (y - wanted).abs() <= tolerance),
                    "{compute:?} {input_kind:?} count={count} {wanted} {}",
                    row[0]
                );
            }
        }
    }
}

mod plan;
mod reuse;
mod routes;
