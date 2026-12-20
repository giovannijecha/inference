use super::*;
use crate::ops::{Cohort, CohortOps, LaneOutput, StateRef};

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn independent_convolution_lanes_match_isolated_decode() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let (width, taps) = (35, 7);
    let positions = [3, 17, 29, 45];
    let filter = d.vector(values(width * taps, 2)).unwrap();
    let mut cohort_states = Vec::new();
    let mut reference_states = Vec::new();
    for (lane, _) in positions.iter().enumerate() {
        let prior = values(width * taps, 50 + lane);
        let cohort = d.conv_state(width, taps).unwrap();
        cohort.history.upload_f32(&prior).unwrap();
        cohort_states.push(cohort);
        let reference = d.conv_state(width, taps).unwrap();
        reference.history.upload_f32(&prior).unwrap();
        reference_states.push(reference);
    }
    let count = positions.len();
    let mut ids = d.cohort_control(count, 1).unwrap();
    let states: Vec<_> = cohort_states.iter().map(StateRef::Conv).collect();
    d.prepare_cohort(&positions, &[4, 5, 6, 7], &states, &mut ids)
        .unwrap();
    let packed = values(count * width * 3, 3);
    let mut cohort_packed = d.vector(packed.clone()).unwrap();
    let mut cohort_out = d.scratch(count * width).unwrap();
    d.cohort_short_conv(
        Cohort {
            count,
            context: 64,
            ids: &ids,
            layer: 0,
        },
        width,
        taps,
        &filter,
        &mut cohort_packed,
        &mut cohort_out,
    )
    .unwrap();
    for (lane, &position) in positions.iter().enumerate() {
        let mut row = d
            .vector(packed[lane * 3 * width..(lane + 1) * 3 * width].to_vec())
            .unwrap();
        let mut out = d.scratch(width).unwrap();
        let cursor = cursor(
            &d,
            Batch {
                start: position,
                count: 1,
            },
        );
        d.short_conv(
            &mut reference_states[lane],
            Sequence {
                batch: Batch {
                    start: position,
                    count: 1,
                },
                ids: &cursor,
            },
            width,
            &filter,
            &mut row,
            &mut out,
        )
        .unwrap();
        close(
            &download(&cohort_out, count * width)[lane * width..(lane + 1) * width],
            &download(&out, width),
            0.0,
        );
        close(
            &download(&cohort_states[lane].history, width * taps),
            &download(&reference_states[lane].history, width * taps),
            0.0,
        );
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn mixed_attention_capacities_and_wrapped_positions_match_isolated_decode() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    for width in [18, 128] {
        let h = Heads {
            query: 4,
            kv: 2,
            width,
        };
        let norm = d.vector(values(h.width, 4)).unwrap();
        let frequencies = d.vector(values(h.width / 2, 5)).unwrap();
        for (contexts, positions, window) in [
            ([96, 512], [31, 301], None),
            ([96, 512], [34, 301], Some(31)),
        ] {
            let count = 2;
            let mut cohort_states = Vec::new();
            let mut reference_states = Vec::new();
            for (lane, &context) in contexts.iter().enumerate() {
                let capacity = window.map_or(context, |w| context.min(w));
                let keys = values(capacity * h.kv_width(), 12 + lane);
                let values = values(capacity * h.kv_width(), 16 + lane);
                let cohort = d.kv_state_window(context, h, window).unwrap();
                cohort.keys.upload_f32(&keys).unwrap();
                cohort.values.upload_f32(&values).unwrap();
                cohort_states.push(cohort);
                let reference = d.kv_state_window(context, h, window).unwrap();
                reference.keys.upload_f32(&keys).unwrap();
                reference.values.upload_f32(&values).unwrap();
                reference_states.push(reference);
            }
            let mut ids = d.cohort_control(count, 1).unwrap();
            let states: Vec<_> = cohort_states.iter().map(StateRef::Attention).collect();
            d.prepare_cohort(&positions, &[8, 9], &states, &mut ids)
                .unwrap();
            let rows = Cohort {
                count,
                context: 512,
                ids: &ids,
                layer: 0,
            };
            let q = values(count * h.query_width(), 21);
            let k = values(count * h.kv_width(), 22);
            let v = values(count * h.kv_width(), 23);
            let gates = values(count * h.query, 24);
            let mut cohort_q = d.vector(q.clone()).unwrap();
            let mut cohort_k = d.vector(k.clone()).unwrap();
            let cohort_v = d.vector(v.clone()).unwrap();
            let cohort_gates = d.vector(gates.clone()).unwrap();
            let mut cohort_out = d.scratch(count * h.query_width()).unwrap();
            let mut scores = d.cohort_attention_scratch(512, h, count).unwrap();
            let mut rotations = d.scratch(count * h.width).unwrap();
            d.cohort_rotations(&frequencies, rows, &mut rotations)
                .unwrap();
            d.cohort_attention(Attention {
                sequence: rows,
                heads: h,
                window,
                epsilon: 1e-5,
                q_norm: &norm,
                k_norm: &norm,
                rotations: &rotations,
                q: &mut cohort_q,
                k: &mut cohort_k,
                v: &cohort_v,
                gates: &cohort_gates,
                output: &mut cohort_out,
                scores: &mut scores,
            })
            .unwrap();
            let actual = download(&cohort_out, count * h.query_width());
            for lane in 0..count {
                let batch = Batch {
                    start: positions[lane],
                    count: 1,
                };
                let cursor = cursor(&d, batch);
                let sequence = Sequence {
                    batch,
                    ids: &cursor,
                };
                let mut reference_q = d
                    .vector(q[lane * h.query_width()..(lane + 1) * h.query_width()].to_vec())
                    .unwrap();
                let mut reference_k = d
                    .vector(k[lane * h.kv_width()..(lane + 1) * h.kv_width()].to_vec())
                    .unwrap();
                let reference_v = d
                    .vector(v[lane * h.kv_width()..(lane + 1) * h.kv_width()].to_vec())
                    .unwrap();
                let reference_gates = d
                    .vector(gates[lane * h.query..(lane + 1) * h.query].to_vec())
                    .unwrap();
                let mut reference_rotations = d.rotation_buffer(h.width / 2).unwrap();
                d.rotations(&frequencies, sequence, &mut reference_rotations)
                    .unwrap();
                let mut reference_out = d.scratch(h.query_width()).unwrap();
                let mut reference_scores = d.attention_scratch(contexts[lane], h).unwrap();
                d.attention(
                    &mut reference_states[lane],
                    Attention {
                        sequence,
                        heads: h,
                        window,
                        epsilon: 1e-5,
                        q_norm: &norm,
                        k_norm: &norm,
                        rotations: &reference_rotations,
                        q: &mut reference_q,
                        k: &mut reference_k,
                        v: &reference_v,
                        gates: &reference_gates,
                        output: &mut reference_out,
                        scores: &mut reference_scores,
                    },
                )
                .unwrap();
                close(
                    &actual[lane * h.query_width()..(lane + 1) * h.query_width()],
                    &download(&reference_out, h.query_width()),
                    1e-4,
                );
                close(
                    &download(&cohort_states[lane].keys, cohort_states[lane].keys.len()),
                    &download(
                        &reference_states[lane].keys,
                        reference_states[lane].keys.len(),
                    ),
                    0.0,
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn cohort_greedy_and_sampled_logits_keep_lanes_separate() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let (count, columns, vocab) = (4, 96, 39);
    let matrix = d
        .matrix(
            WeightType::Q8_0,
            columns,
            vocab,
            encoded(WeightType::Q8_0, columns, vocab),
        )
        .unwrap();
    let input = d.vector(values(count * columns, 29)).unwrap();
    let mut logits = d.cohort_logits_buffer(vocab, count).unwrap();
    d.cohort_logits(&matrix, &input, &mut logits, count)
        .unwrap();
    let mut sampled = vec![0.0; vocab];
    let mut empty0 = [];
    let mut empty2 = [];
    let mut empty3 = [];
    let mut outputs = [
        LaneOutput {
            host: &mut empty0,
            greedy: true,
            selected: None,
        },
        LaneOutput {
            host: &mut sampled,
            greedy: false,
            selected: None,
        },
        LaneOutput {
            host: &mut empty2,
            greedy: true,
            selected: None,
        },
        LaneOutput {
            host: &mut empty3,
            greedy: true,
            selected: None,
        },
    ];
    d.read_cohort_outputs(&logits, &mut outputs).unwrap();
    let all = download(&logits.values, count * vocab);
    close(outputs[1].host, &all[vocab..2 * vocab], 0.0);
    for lane in [0, 2, 3] {
        let row = &all[lane * vocab..(lane + 1) * vocab];
        let expected = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap()
            .0;
        assert_eq!(outputs[lane].selected, Some(expected as u32));
    }
    let mut broken = values(count * columns, 29);
    broken[2 * columns] = f32::NAN;
    let input = d.vector(broken).unwrap();
    d.cohort_logits(&matrix, &input, &mut logits, count)
        .unwrap();
    assert!(d.read_cohort_outputs(&logits, &mut outputs).is_err());
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn captured_cohort_reloads_state_descriptors_between_turns() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let (count, width, taps) = (2, 35, 7);
    let filter = d.vector(values(width * taps, 3)).unwrap();
    let mut ids = d.cohort_control(count, 1).unwrap();
    let mut packed = d.scratch(count * 3 * width).unwrap();
    let mut output = d.scratch(count * width).unwrap();
    let mut schedule: <Cuda as Ops>::Schedule = None;
    for turn in 0..2 {
        let positions = [turn + 2, turn + 11];
        let states: Vec<_> = (0..count)
            .map(|lane| {
                let state = d.conv_state(width, taps).unwrap();
                state
                    .history
                    .upload_f32(&values(width * taps, 30 + turn * 2 + lane))
                    .unwrap();
                state
            })
            .collect();
        let refs: Vec<_> = states.iter().map(StateRef::Conv).collect();
        d.prepare_cohort(&positions, &[1, 2], &refs, &mut ids)
            .unwrap();
        let input = values(count * 3 * width, 40 + turn);
        packed.upload_f32(&input).unwrap();
        let rows = Cohort {
            count,
            context: 32,
            ids: &ids,
            layer: 0,
        };
        d.cohort_schedule(&mut schedule, count, || {
            d.cohort_short_conv(rows, width, taps, &filter, &mut packed, &mut output)
        })
        .unwrap();
        let result = download(&output, count * width);
        for lane in 0..count {
            let mut reference = d.conv_state(width, taps).unwrap();
            reference
                .history
                .upload_f32(&values(width * taps, 30 + turn * 2 + lane))
                .unwrap();
            let mut row = d
                .vector(input[lane * 3 * width..(lane + 1) * 3 * width].to_vec())
                .unwrap();
            let mut expected = d.scratch(width).unwrap();
            let batch = Batch {
                start: positions[lane],
                count: 1,
            };
            let cursor = cursor(&d, batch);
            d.short_conv(
                &mut reference,
                Sequence {
                    batch,
                    ids: &cursor,
                },
                width,
                &filter,
                &mut row,
                &mut expected,
            )
            .unwrap();
            close(
                &result[lane * width..(lane + 1) * width],
                &download(&expected, width),
                0.0,
            );
            close(
                &download(&states[lane].history, width * taps),
                &download(&reference.history, width * taps),
                0.0,
            );
        }
    }
}

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn balanced_cohort_logits_capture_matches_isolated_decode() {
    let d = Cuda::open(0, crate::CudaCompute::Balanced).unwrap();
    let _guard = d.enter().unwrap();
    let (columns, vocab) = (96, 39);
    let matrix = d
        .matrix(
            WeightType::Q8_0,
            columns,
            vocab,
            encoded(WeightType::Q8_0, columns, vocab),
        )
        .unwrap();
    for count in [2, 4, 8] {
        let source = values(count * columns, 61 + count);
        let input = d.projection_input(columns, count).unwrap();
        input.upload_f32(&source).unwrap();
        let mut logits = d.cohort_logits_buffer(vocab, count).unwrap();
        let mut schedule: <Cuda as Ops>::Schedule = None;
        d.cohort_schedule(&mut schedule, count, || {
            d.cohort_logits(&matrix, &input, &mut logits, count)
        })
        .unwrap();
        let actual = download(&logits.values, count * vocab);
        for lane in 0..count {
            let row = d.projection_input(columns, 1).unwrap();
            row.upload_f32(&source[lane * columns..(lane + 1) * columns])
                .unwrap();
            let mut reference = d.logits_buffer(vocab).unwrap();
            d.project(&matrix, &row, &mut reference.values, 1).unwrap();
            let actual_lane = &actual[lane * vocab..(lane + 1) * vocab];
            let expected_lane = download(&reference.values, vocab);
            for (i, (&a, &b)) in actual_lane.iter().zip(&expected_lane).enumerate() {
                let tol = 0.25 + 2e-2 * b.abs();
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
                    "B={count} lane={lane} i={i}: {a} vs {b} (tol {tol})"
                );
            }
        }
    }
}
