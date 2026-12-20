use super::{download, gpu};
use crate::{cuda::device::dispatch::launch, ops::Ops};

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn positive_terms_match_serial_bits_at_ties_and_exponent_crossings() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let mut random = 0x37a4_c093_u32;
    for width in [33_usize, 1024, 2048, 2304, 4093] {
        let rows = 97;
        let mut terms = Vec::with_capacity(rows * width);
        for row in 0..rows {
            for col in 0..width {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let x = match row {
                    0 => 0.0,
                    1 | 2 if col == 0 => f32::from_bits(1.0_f32.to_bits() + row as u32 - 1),
                    1 | 2 => 2.0_f32.powi(-24),
                    3 if col == 0 => f32::from_bits(2.0_f32.to_bits() - 13),
                    3 => 2.0_f32.powi(-23),
                    4 => f32::from_bits(random % 16),
                    5 if col % 33 == 0 => f32::MAX,
                    5 => 1.0,
                    _ => {
                        let exponent = 92 + ((random >> 24) % 46);
                        f32::from_bits((exponent << 23) | (random & 0x7f_ffff))
                    }
                };
                terms.push(x);
            }
        }
        let x = d.vector(terms.clone()).unwrap();
        let y = d.scratch(2 * rows).unwrap();
        launch!(d, PositiveSumProbe, [rows as u32, 1, 1], 32;
            x.pointer(), y.pointer(), width as u32)
        .unwrap();
        let result = download(&y, 2 * rows);
        for (row, (input, pair)) in terms
            .chunks_exact(width)
            .zip(result.chunks_exact(2))
            .enumerate()
        {
            let scalar = input.iter().copied().fold(0.0_f32, |s, v| s + v);
            assert_eq!(
                pair[0].to_bits(),
                pair[1].to_bits(),
                "GPU width={width}, row={row}"
            );
            assert_eq!(
                pair[0].to_bits(),
                scalar.to_bits(),
                "CPU width={width}, row={row}"
            );
        }
    }
}
