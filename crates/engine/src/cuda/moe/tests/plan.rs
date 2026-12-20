use super::*;

#[test]
#[ignore = "requires a CUDA device"]
fn parallel_route_plan_preserves_original_order_and_invalid_rows() {
    let device = Cuda::open(0, CudaCompute::F32).unwrap();
    let _guard = device.enter().unwrap();
    let rows = 80;
    for count in [1_usize, 8, 17, 128, 256] {
        let routes = count * 8;
        let mut ids = vec![0.0; count * 64];
        for route in 0..routes {
            ids[route / 8 * 64 + route % 8] = match route % 47 {
                3 => -1.0,
                5 => 64.0,
                7 => 0.5,
                11 => f32::NAN,
                _ => ((route * 19 + route / 8 * 13) % 64) as f32,
            };
        }
        let router = device.vector(ids.clone()).unwrap();
        for octets in [false, true] {
            let size = if octets { 8 } else { 4 };
            let groups = routes.min((routes + (size - 1) * 64).div_ceil(size));
            let mut baseline = Vec::new();
            for parallel in [false, true, true, false] {
                Cuda::set_parallel_route_plan(parallel);
                let plan = device.vector(vec![0.0; routes + 3 * groups + 1]).unwrap();
                let first = device.vector(vec![1.0; routes * rows]).unwrap();
                let second = device.vector(vec![2.0; routes * rows]).unwrap();
                let start = std::time::Instant::now();
                for _ in 0..32 {
                    device
                        .plan_routes(
                            &router,
                            &plan,
                            [&first, &second],
                            (count, rows, groups),
                            octets,
                        )
                        .unwrap();
                }
                device.synchronize().unwrap();
                let elapsed = start.elapsed().as_micros();
                let collect = |buffer: &Buffer| {
                    let mut values = vec![0.0; buffer.len()];
                    buffer.download_f32(&mut values).unwrap();
                    values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                };
                let actual_plan = collect(&plan);
                let first = collect(&first);
                let second = collect(&second);
                for route in 0..routes {
                    let id = ids[route / 8 * 64 + route % 8];
                    let valid = (0.0..64.0).contains(&id) && id == (id as u32) as f32;
                    assert!(first[route * rows..][..rows].iter().all(|bits| if valid {
                        *bits == 1.0_f32.to_bits()
                    } else {
                        f32::from_bits(*bits).is_nan()
                    }));
                    assert!(second[route * rows..][..rows].iter().all(|bits| if valid {
                        *bits == 2.0_f32.to_bits()
                    } else {
                        f32::from_bits(*bits).is_nan()
                    }));
                }
                let mut actual = actual_plan;
                actual.extend(first);
                actual.extend(second);
                if baseline.is_empty() {
                    baseline = actual;
                } else {
                    assert_eq!(actual, baseline, "count={count} octets={octets}");
                }
                println!(
                    "parallel_plan count={count} octets={octets} parallel={parallel} calls=32 elapsed_us={elapsed}"
                );
            }
        }
        let invalidated = device.vector(vec![3.0; routes * rows]).unwrap();
        launch!(device, RoutedInvalidateRows, [dim(routes).div_ceil(8),1,1],256;
            router.pointer(), invalidated.pointer(), dim(count), dim(rows))
        .unwrap();
        let mut actual = vec![0.0; routes * rows];
        invalidated.download_f32(&mut actual).unwrap();
        for route in 0..routes {
            let id = ids[route / 8 * 64 + route % 8];
            let valid = (0.0..64.0).contains(&id) && id == (id as u32) as f32;
            assert!(actual[route * rows..][..rows].iter().all(|v| if valid {
                *v == 3.0
            } else {
                v.is_nan()
            }));
        }
    }
    Cuda::reset_parallel_route_plan();
}
