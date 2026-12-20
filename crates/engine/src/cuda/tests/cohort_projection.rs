use super::*;
use crate::ops::CohortOps;

fn check_case(actual: &[f32], expected: &[f32], tolerance: f32, relative: bool, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&left, &right)) in actual.iter().zip(expected).enumerate() {
        let limit = if relative {
            0.5 + tolerance * right.abs()
        } else {
            tolerance
        };
        assert!(
            left.is_finite() && right.is_finite() && (left - right).abs() <= limit,
            "{label}: element={index} actual={left} expected={right} delta={} tolerance={limit}",
            (left - right).abs()
        );
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn small_cohort_projections_match_isolated_f32_and_balanced() {
    let columns = 2048;
    for (compute, tolerance, relative) in [
        (crate::CudaCompute::F32, 1e-4, false),
        (crate::CudaCompute::Balanced, 2e-2, true),
    ] {
        let d = Cuda::open(0, compute).unwrap();
        let _guard = d.enter().unwrap();
        let first = d
            .matrix(
                WeightType::Q8_0,
                columns,
                39,
                encoded(WeightType::Q8_0, columns, 39),
            )
            .unwrap();
        let gate = d
            .matrix(
                WeightType::Q8_0,
                columns,
                64,
                encoded(WeightType::Q8_0, columns, 64),
            )
            .unwrap();
        let mut up_weights = encoded(WeightType::Q8_0, columns, 64);
        up_weights.rotate_left(34);
        let up = d.matrix(WeightType::Q8_0, columns, 64, up_weights).unwrap();
        for count in [2, 4, 7, 8] {
            let mut source = values(columns * count, count + 55);
            if compute == crate::CudaCompute::Balanced
                || (compute == crate::CudaCompute::F32 && count == 8)
            {
                // Keep SwiGLU magnitudes representative of activations.
                for value in &mut source {
                    *value *= 0.0625;
                }
            }
            let input = d.projection_input(columns, count).unwrap();
            input.upload_f32(&source).unwrap();
            let mut first_out = d.scratch(39 * count).unwrap();
            let mut second_out = d.scratch(64 * count).unwrap();
            let mut third_out = d.scratch(64 * count).unwrap();
            let mut fourth_out = d.scratch(39 * count).unwrap();
            d.cohort_project_group(
                [&first, &gate, &up, &first],
                &input,
                [
                    &mut first_out,
                    &mut second_out,
                    &mut third_out,
                    &mut fourth_out,
                ],
                count,
            )
            .unwrap();
            let actual_first = download(&first_out, 39 * count);
            let actual_second = download(&second_out, 64 * count);
            let actual_third = download(&third_out, 64 * count);
            let actual_fourth = download(&fourth_out, 39 * count);
            let mut fused = d.scratch(64 * count).unwrap();
            let mut unused = d.scratch(64 * count).unwrap();
            d.cohort_gated_projection(
                [&gate, &up],
                &input,
                &mut fused,
                &mut unused,
                count,
                64 * count,
            )
            .unwrap();
            let actual_fused = download(&fused, 64 * count);
            for lane in 0..count {
                let row = d.projection_input(columns, 1).unwrap();
                row.upload_f32(&source[lane * columns..(lane + 1) * columns])
                    .unwrap();
                let mut expected_first = d.scratch(39).unwrap();
                let mut expected_second = d.scratch(64).unwrap();
                let mut expected_third = d.scratch(64).unwrap();
                let mut expected_fused = d.scratch(64).unwrap();
                let mut scratch = d.scratch(64).unwrap();
                d.project(&first, &row, &mut expected_first, 1).unwrap();
                d.project(&gate, &row, &mut expected_second, 1).unwrap();
                d.project(&up, &row, &mut expected_third, 1).unwrap();
                d.gated_projection([&gate, &up], &row, &mut expected_fused, &mut scratch, 1, 64)
                    .unwrap();
                check_case(
                    &actual_first[lane * 39..(lane + 1) * 39],
                    &download(&expected_first, 39),
                    tolerance,
                    relative,
                    &format!("{} B={count} lane={lane} group0", compute.name()),
                );
                check_case(
                    &actual_second[lane * 64..(lane + 1) * 64],
                    &download(&expected_second, 64),
                    tolerance,
                    relative,
                    &format!("{} B={count} lane={lane} group1", compute.name()),
                );
                check_case(
                    &actual_third[lane * 64..(lane + 1) * 64],
                    &download(&expected_third, 64),
                    tolerance,
                    relative,
                    &format!("{} B={count} lane={lane} group2", compute.name()),
                );
                check_case(
                    &actual_fourth[lane * 39..(lane + 1) * 39],
                    &download(&expected_first, 39),
                    tolerance,
                    relative,
                    &format!("{} B={count} lane={lane} group3", compute.name()),
                );
                check_case(
                    &actual_fused[lane * 64..(lane + 1) * 64],
                    &download(&expected_fused, 64),
                    tolerance,
                    relative,
                    &format!("{} B={count} lane={lane} swiglu", compute.name()),
                );
            }
        }
    }
}
