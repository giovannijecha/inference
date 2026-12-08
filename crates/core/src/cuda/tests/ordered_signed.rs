use super::*;
use crate::cuda::dispatch::{dim, launch};

#[test]
#[ignore = "requires a CUDA device"]
fn signed_integer_prefix_certificate_preserves_serial_f32_sums() {
    let device = gpu();
    let _guard = device.enter().unwrap();
    let columns = 2304;
    let rows = 512;
    let mut rng = 0x9a8d_5b70_u32;
    let mut all = vec![0.0; rows * columns];
    for (row, terms) in all.chunks_exact_mut(columns).enumerate() {
        for (k, value) in terms.iter_mut().enumerate() {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let signed = rng as i32 as f32 / 2_147_483_648.0;
            *value = match row % 8 {
                0 => signed,
                1 => signed * f32::from_bits((100 + ((rng >> 24) & 31)) << 23),
                2 => {
                    if k == 0 {
                        1.5
                    } else {
                        (rng as i32 % 17) as f32 * f32::from_bits(0x3380_0000)
                    }
                }
                3 => {
                    if k == 0 {
                        -1.5
                    } else {
                        (rng as i32 % 17) as f32 * f32::from_bits(0x3380_0000)
                    }
                }
                4 => {
                    if k % 64 == 0 {
                        1.0
                    } else if k % 64 == 1 {
                        -1.0
                    } else {
                        signed * 0.0001
                    }
                }
                5 => f32::from_bits((rng & 0x807f_ffff) | ((1 + rng % 230) << 23)),
                6 => f32::from_bits(rng & 0x807f_ffff),
                _ => {
                    if k == 0 {
                        f32::from_bits(0x3fff_ffc0)
                    } else {
                        (rng as i32 % 200) as f32 * f32::from_bits(0x3380_0000)
                    }
                }
            };
        }
    }
    let reference: Vec<_> = all
        .chunks_exact(columns)
        .map(|row| row.iter().fold(0.0_f32, |acc, &v| acc + v))
        .collect();
    assert!(reference.iter().all(|v| v.is_finite()));
    let input = device.vector(all).unwrap();
    let result = device.scratch(rows).unwrap();
    let hits = device.scratch(rows).unwrap();
    for certificate in [false, true, true, false] {
        let start = std::time::Instant::now();
        for _ in 0..32 {
            launch!(device, OrderedSignedProbe, [dim(rows).div_ceil(4),1,1],128;
                input.pointer(), result.pointer(), hits.pointer(), dim(columns), dim(rows), u32::from(certificate))
            .unwrap();
        }
        device.synchronize().unwrap();
        let time = start.elapsed().as_micros();
        let actual = download(&result, rows);
        for (row, (&a, &b)) in reference.iter().zip(&actual).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "row={row} certificate={certificate} expected={a} actual={b}"
            );
        }
        let certified = download(&hits, rows);
        let counts: Vec<u32> = (0..8)
            .map(|class| {
                certified
                    .iter()
                    .skip(class)
                    .step_by(8)
                    .map(|v| *v as u32)
                    .sum()
            })
            .collect();
        if certificate {
            assert!(counts[2] > 4000 && counts[3] > 4000);
        } else {
            assert!(counts.iter().all(|&v| v == 0));
        }
        println!(
            "signed_prefix certificate={certificate} classes={counts:?} maximum_per_class={} elapsed_us={time}",
            columns / 32 * rows / 8
        );
    }
}
