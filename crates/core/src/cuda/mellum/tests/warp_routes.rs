use super::*;
use std::time::Instant;

#[test]
#[ignore = "requires a CUDA device"]
fn warp_selection_keeps_serial_ties_underflow_and_mass_bits() {
    let d = device();
    let _guard = d.enter().unwrap();
    let mut state = 0x85e2_3471_u32;
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state as i32 as f32) * 2.0_f32.powi(-27)
    };
    let mut scores = vec![0.0; 320 * 64];
    for (row, entries) in scores.chunks_exact_mut(64).enumerate() {
        let close = random();
        for (i, x) in entries.iter_mut().enumerate() {
            *x = match row % 8 {
                0 => 0.0,
                1 => {
                    if i % 13 == 0 {
                        350.0
                    } else {
                        -350.0
                    }
                }
                2 => f32::from_bits(close.to_bits().wrapping_add((i % 7) as u32)),
                3 => {
                    if i == 7 {
                        f32::NAN
                    } else {
                        random()
                    }
                }
                4 => {
                    if i == 35 {
                        f32::NEG_INFINITY
                    } else {
                        random()
                    }
                }
                5 => (i % 3) as f32,
                6 => {
                    if i % 3 == 0 {
                        -0.0
                    } else {
                        f32::from_bits(i as u32)
                    }
                }
                _ => random(),
            };
        }
    }
    let run = |warp| {
        d.set_warp_route_probe(warp);
        let buf = d.vector(scores.clone()).unwrap();
        d.select_mellum_routes(&buf, scores.len() / 64).unwrap();
        download(&buf)
    };
    assert!(
        run(false)
            .iter()
            .zip(run(true))
            .all(|(&x, y)| x.to_bits() == y.to_bits())
    );
    for (count, repeats) in [(1, 256), (128, 16)] {
        let len = count * 64;
        let all: Vec<_> = (0..len * repeats).map(|_| random()).collect();
        let buf = d.vector(all.clone()).unwrap();
        let views: Vec<_> = (0..repeats)
            .map(|i| buf.view(i * len, len).unwrap())
            .collect();
        for warp in [false, true, true, false] {
            buf.upload_f32(&all).unwrap();
            d.set_warp_route_probe(warp);
            d.synchronize().unwrap();
            let start = Instant::now();
            for view in &views {
                d.select_mellum_routes(view, count).unwrap();
            }
            d.synchronize().unwrap();
            println!(
                "warp={warp} rows={count} launches={repeats} us={}",
                start.elapsed().as_micros()
            );
        }
    }
}
