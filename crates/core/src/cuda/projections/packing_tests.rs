use super::*;
use crate::CudaCompute;

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn five_planes_and_flagged_remainders_reconstruct_every_activation() {
    let d = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = d.enter().unwrap();
    let count = 13;
    let blocks = 7;
    let columns = blocks * 32;
    let mut random = 0x7429_ab1d_u32;
    let source: Vec<_> = (0..count * columns)
        .map(|i| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let b = (i / 32) % blocks;
            let peak = [31_u32, 39, 76, 127, 158, 214, 228][b];
            let exponent = if i % 32 == 0 {
                peak
            } else {
                peak.saturating_sub(random % 43)
            };
            let word = (random & 0x807f_ffff) | (exponent << 23);
            if i % 127 == 1 {
                f32::from_bits(1)
            } else {
                f32::from_bits(word)
            }
        })
        .collect();
    let input = d.vector(source.clone()).unwrap();
    d.with_packing(&input, columns, count, |a| {
        let tiles = count.div_ceil(8) * blocks;
        let mut words = vec![0; tiles * 1280 / 4];
        let mut scales = vec![0.0; tiles * 8];
        let mut flags = vec![0; tiles * 8];
        let mut residuals = vec![0.0; count * columns];
        a.digits.download_ids(&mut words)?;
        a.scales.download_f32(&mut scales)?;
        a.flags.download_ids(&mut flags)?;
        a.residuals.download_f32(&mut residuals)?;
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        for (i, block) in source.chunks_exact(32).enumerate() {
            let exponent = block
                .iter()
                .map(|x| (x.to_bits() >> 23) & 255)
                .max()
                .unwrap();
            let expected = if (39..=214).contains(&exponent) {
                f32::from_bits((exponent - 38) << 23)
            } else {
                0.0
            };
            let token = i / blocks;
            let tile = token / 8 * blocks + i % blocks;
            assert_eq!(scales[tile * 8 + token % 8].to_bits(), expected.to_bits());
        }
        for (i, &x) in source.iter().enumerate() {
            let t = i / columns;
            let b = i % columns / 32;
            let k = i % 32;
            let tile = t / 8 * blocks + b;
            let scale = scales[tile * 8 + t % 8];
            let lane = t % 8 * 4 + (k % 16) / 4;
            let element = k % 4 + (k / 16) * 4;
            let mut raw = 0_u64;
            for plane in 0..5 {
                let offset = if plane == 4 {
                    1024 + lane * 8
                } else {
                    plane / 2 * 512 + lane * 16 + plane % 2 * 8
                };
                raw |= u64::from(bytes[tile * 1280 + offset + element]) << (8 * plane);
            }
            let fixed = ((raw << 24) as i64) >> 24;
            let expected = if scale == 0.0 {
                0
            } else {
                (f64::from(x) / f64::from(scale)).round_ties_even() as i64
            };
            assert_eq!(fixed, expected, "fixed-point coefficient {i}");
            let remainder = x - (fixed as f32) * scale;
            let flagged = flags[tile * 8 + t % 8] & (1 << k) != 0;
            assert_eq!(flagged, remainder != 0.0, "remainder flag {i}");
            if flagged {
                assert_eq!(residuals[i].to_bits(), remainder.to_bits());
            }
        }
        Ok(())
    })
    .unwrap();
}
