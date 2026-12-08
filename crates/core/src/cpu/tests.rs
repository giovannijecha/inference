use super::*;

#[test]
fn cpu_team_rejects_unsupported_and_ambiguous_configurations() {
    assert!(
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Scalar,
            threads: 2,
            affinity: None,
        })
        .is_err()
    );
    assert!(
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 1,
            affinity: Some(vec![0]),
        })
        .is_err()
    );
    if std::thread::available_parallelism().is_ok_and(|count| count.get() >= 2)
        && CpuKernel::Avx2Packed.is_available()
    {
        assert!(
            Cpu::configured(CpuConfig {
                kernel: CpuKernel::Avx2Packed,
                threads: 2,
                affinity: Some(vec![0, 0]),
            })
            .is_err()
        );
    }
}

#[test]
fn packed_team_preserves_serial_bits_across_decode_and_partial_prefill() {
    if !CpuKernel::Avx2Packed.is_available()
        || std::thread::available_parallelism().is_ok_and(|count| count.get() < 2)
    {
        return;
    }
    const COLUMNS: usize = 96;
    const ROWS: usize = 97;
    let mut state = 0x6ab8_523f_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 24
    };
    let mut bytes = Vec::new();
    for row in 0..ROWS {
        for block in 0..COLUMNS / Q8_VALUES {
            let scale = [0x3800_u16, 0x3400, 0x2c00][(row + block) % 3];
            bytes.extend_from_slice(&scale.to_le_bytes());
            bytes.extend((0..Q8_VALUES).map(|_| next() as u8));
        }
    }
    let serial = Matrix::new(
        WeightType::Q8_0,
        COLUMNS,
        bytes.clone(),
        CpuKernel::Avx2Packed,
    )
    .unwrap();
    let team = std::sync::Arc::new(team::Team::new(2, None).unwrap());
    let parallel = Matrix::new_with_team(
        WeightType::Q8_0,
        COLUMNS,
        bytes,
        CpuKernel::Avx2Packed,
        Some(team),
    )
    .unwrap();
    for count in [1, 2, 3, 4, 7, 8, 9, 13, 128] {
        let input: Vec<f32> = (0..count * COLUMNS)
            .map(|_| (next() as i8 as f32) / 73.0)
            .collect();
        let mut expected = vec![0.0; count * ROWS];
        let mut actual = vec![0.0; count * ROWS];
        serial
            .project_checked(&input, &mut expected, count)
            .unwrap();
        parallel
            .project_checked(&input, &mut actual, count)
            .unwrap();
        assert_eq!(
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "count {count}"
        );
    }
}

#[test]
fn grouped_packed_projections_share_inputs_and_preserve_every_output_bit() {
    use crate::ops::Ops;
    if !CpuKernel::Avx2Packed.is_available()
        || std::thread::available_parallelism().is_ok_and(|n| n.get() < 2)
    {
        return;
    }
    let cpu = Cpu::configured(CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads: 2,
        affinity: None,
    })
    .unwrap();
    let matrices = [29, 67, 11].map(|rows| {
        let mut bytes = Vec::new();
        for i in 0..rows * 3 {
            bytes.extend_from_slice(&0x3400_u16.to_le_bytes());
            bytes.extend((0..32).map(|k| ((i * 13 + k * 31 + rows) % 253) as u8));
        }
        cpu.matrix(WeightType::Q8_0, 96, rows, bytes).unwrap()
    });
    let gate = cpu
        .matrix(
            WeightType::F32,
            96,
            2,
            [0.03125_f32.to_le_bytes(); 192].concat(),
        )
        .unwrap();
    let group = [&matrices[0], &gate, &matrices[1], &matrices[2]];
    for count in [1, 7, 17] {
        let input: Vec<_> = (0..96 * (count + 1))
            .map(|k| ((k * 7 % 213) as f32 - 56.0) / 113.0)
            .collect();
        let mut expected = group.map(|m| vec![f32::INFINITY; m.rows() * (count + 1)]);
        let mut actual = expected.clone();
        for (m, out) in group.into_iter().zip(&mut expected) {
            m.project_serial(&input[..count * 96], &mut out[..count * m.rows()], count);
        }
        cpu.project_group(group, &input, actual.each_mut(), count)
            .unwrap();
        for (a, b) in actual.iter().zip(&expected) {
            assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

#[test]
fn threaded_attention_preserves_causal_window_and_head_bits() {
    if !CpuKernel::Avx2Packed.is_available()
        || std::thread::available_parallelism().is_ok_and(|count| count.get() < 2)
    {
        return;
    }
    for width in [4, 32] {
        threaded_attention_wrap(width);
    }
}

fn threaded_attention_wrap(width: usize) {
    use crate::ops::{Attention, Batch, Heads, Ops, Sequence};
    let heads = Heads {
        query: 4,
        kv: 2,
        width,
    };
    let mut serial_cache = KvCache::new(600, heads).unwrap();
    let mut parallel_cache = KvCache::for_kernel(600, heads, CpuKernel::Avx2Packed).unwrap();
    let mut ring_cache = KvCache::for_kernel(256, heads, CpuKernel::Avx2Packed).unwrap();
    for position in 0..510 {
        let key = vec![position as f32 * 0.001; heads.kv_width()];
        let value = vec![position as f32 * 0.002; heads.kv_width()];
        serial_cache.store(position, &key, &value);
        parallel_cache.store(position, &key, &value);
        ring_cache.store(position, &key, &value);
    }
    let serial = Cpu::serial(CpuKernel::Avx2Packed);
    let parallel = Cpu::configured(CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads: 2,
        affinity: None,
    })
    .unwrap();
    let run = |device: &Cpu, cache: &mut KvCache, start: usize, count: usize| {
        let mut q = (0..count * heads.query_width())
            .map(|i| (i as f32 + 3.0) * 0.003)
            .collect::<Vec<_>>();
        let mut k = (0..count * heads.kv_width())
            .map(|i| (i as f32 + 7.0) * -0.002)
            .collect::<Vec<_>>();
        let v = (0..count * heads.kv_width())
            .map(|i| (i as f32 + 1.0) * 0.004)
            .collect::<Vec<_>>();
        let gates = (0..count * heads.query)
            .map(|i| (i as f32) * 0.01)
            .collect::<Vec<_>>();
        let rotations = vec![(0.2, 0.98); count * heads.width / 2];
        let norm = vec![1.0; heads.width];
        let mut output = vec![0.0; count * heads.query_width()];
        let mut scores = vec![0.0; 600];
        let ids = ();
        device
            .attention(
                cache,
                Attention {
                    sequence: Sequence {
                        batch: Batch { start, count },
                        ids: &ids,
                    },
                    heads,
                    window: Some(256),
                    epsilon: 1e-5,
                    q_norm: &norm,
                    k_norm: &norm,
                    rotations: &rotations,
                    q: &mut q,
                    k: &mut k,
                    v: &v,
                    gates: &gates,
                    output: &mut output,
                    scores: &mut scores,
                },
            )
            .unwrap();
        (q, k, output)
    };
    for (start, count) in [(510, 20), (530, 1)] {
        let expected = run(&serial, &mut serial_cache, start, count);
        let actual = run(&parallel, &mut parallel_cache, start, count);
        let wrapped = run(&parallel, &mut ring_cache, start, count);
        for (left, right) in [
            (&expected.0, &actual.0),
            (&expected.1, &actual.1),
            (&expected.2, &actual.2),
            (&expected.0, &wrapped.0),
            (&expected.1, &wrapped.1),
            (&expected.2, &wrapped.2),
        ] {
            assert_eq!(
                left.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                right.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn binary16_handles_subnormals_and_special_values() {
    assert_eq!(half(0x0001), 2.0_f32.powi(-24));
    assert_eq!(half(0x0400), 2.0_f32.powi(-14));
    assert_eq!(half(0xbc00), -1.0);
    assert_eq!(half(0x8000).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(half(0x7c00), f32::INFINITY);
    assert!(half(0x7e00).is_nan());
}

#[test]
fn q8_blocks_respect_signed_weights_and_distinct_scales() {
    let bytes = [
        vec![0, 0x38],
        vec![(-4_i8) as u8; 32],
        vec![0, 0x40],
        vec![3; 32],
    ]
    .concat();
    let weight = Matrix::new(WeightType::Q8_0, 64, bytes, CpuKernel::Scalar).unwrap();
    let mut row = [0.0; 64];
    weight.read_row(0, &mut row);
    assert_eq!(&row[..32], &[-2.0; 32]);
    assert_eq!(&row[32..], &[6.0; 32]);
    let mut y = [0.0];
    weight.project(&[1.0; 64], &mut y);
    assert_eq!(y, [128.0]);
}

#[test]
fn avx2_matches_scalar_q8_projections_with_signed_bytes_and_block_scales() {
    if !CpuKernel::Avx2.is_available() {
        return;
    }
    let mut state = 0x197b_f736_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    let mut bytes = Vec::new();
    for block in 0..33 {
        let scale: u16 = [0x3800, 0x2800, 0x3000][block % 3];
        bytes.extend(scale.to_le_bytes());
        bytes.extend((0..32).map(|_| next()));
    }
    let input: Vec<f32> = (0..96).map(|_| f32::from(next() as i8) / 113.0).collect();
    let scalar = Matrix::new(WeightType::Q8_0, 96, bytes.clone(), CpuKernel::Scalar).unwrap();
    let mut a = [0.0; 11];
    scalar.project(&input, &mut a);
    for kernel in [
        CpuKernel::Avx2,
        CpuKernel::VnniPrecise,
        CpuKernel::Avx2Packed,
    ] {
        if !kernel.is_available() {
            continue;
        }
        let vector = Matrix::new(WeightType::Q8_0, 96, bytes.clone(), kernel).unwrap();
        let mut b = [0.0; 11];
        vector.project(&input, &mut b);
        for (a, b) in a.into_iter().zip(b) {
            assert!((a - b).abs() <= 2e-4, "{kernel:?}: {a} vs {b}");
        }
        if kernel == CpuKernel::Avx2Packed {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        if let Some(tile) = kernel.tile_size() {
            let inputs = (0..tile)
                .flat_map(|i| input.iter().map(move |x| *x * (i + 1) as f32 / tile as f32))
                .collect::<Vec<_>>();
            let mut outputs = vec![0.0; tile * b.len()];
            vector.project_tile(&inputs, &mut outputs);
            for (x, expected) in inputs.chunks_exact(96).zip(outputs.chunks_exact(11)) {
                vector.project(x, &mut b);
                for (&a, &b) in expected.iter().zip(&b) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            if kernel == CpuKernel::Avx2Packed {
                for (x, actual) in inputs.chunks_exact(96).zip(outputs.chunks_exact(11)) {
                    scalar.project(x, &mut b);
                    for (&a, &b) in actual.iter().zip(&b) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn avx2_batch_parses_and_uses_the_same_availability_as_avx2() {
    let batch = "avx2-batch".parse::<CpuKernel>().unwrap();
    assert_eq!(batch, CpuKernel::Avx2Batch);
    assert_eq!(batch.is_available(), CpuKernel::Avx2.is_available());
}

#[test]
fn avx2_tiles_match_avx2_singles_bit_for_bit() {
    if !CpuKernel::Avx2Batch.is_available() {
        return;
    }
    const COLUMNS: usize = 3 * Q8_VALUES;
    const ROWS: usize = 5;
    let mut state = 0xc07e_e1f1_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    let scales = [0x2e66_u16, 0x3800, 0x0400, 0xc100, 0x0001];
    let mut bytes = Vec::new();
    for block in 0..ROWS * (COLUMNS / Q8_VALUES) {
        bytes.extend(scales[block % scales.len()].to_le_bytes());
        bytes.extend((0..Q8_VALUES).map(|_| next()));
    }
    let avx2 = Matrix::new(WeightType::Q8_0, COLUMNS, bytes.clone(), CpuKernel::Avx2).unwrap();
    for kernel in [CpuKernel::Avx2Batch, CpuKernel::Avx2Wide] {
        let size = kernel.tile_size().unwrap();
        let input: Vec<f32> = (0..=size * COLUMNS)
            .map(|_| f32::from(next() as i8) / 113.0)
            .collect();
        let input = &input[1..];
        let batch = Matrix::new(WeightType::Q8_0, COLUMNS, bytes.clone(), kernel).unwrap();
        let mut output = vec![f32::NAN; size * ROWS + 1];
        let output = &mut output[1..];
        batch.project_tile(input, output);
        for (token, input) in input.chunks_exact(COLUMNS).enumerate() {
            let mut expected = [0.0; ROWS];
            let mut single = [0.0; ROWS];
            avx2.project(input, &mut expected);
            batch.project(input, &mut single);
            let actual: [f32; ROWS] = output[token * ROWS..(token + 1) * ROWS].try_into().unwrap();
            let bits = expected.map(f32::to_bits);
            assert_eq!(
                actual.map(f32::to_bits),
                bits,
                "{kernel:?} tile token {token}"
            );
            assert_eq!(
                single.map(f32::to_bits),
                bits,
                "{kernel:?} single token {token}"
            );
        }
    }
}

#[test]
fn f32_tile_projects_in_token_major_order() {
    let bytes: Vec<u8> = [2.0_f32, -1.0, 0.5, 0.0, 3.0, -2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let input = [
        1.0, 2.0, 4.0, 0.0, -1.0, 2.0, -2.0, 1.0, 0.0, 7.0, -3.0, 6.0,
    ];
    for kernel in [CpuKernel::Scalar, CpuKernel::Avx2Batch] {
        if kernel.is_available() {
            let matrix = Matrix::new(WeightType::F32, 3, bytes.clone(), kernel).unwrap();
            let mut output = [f32::NAN; PREFILL_TILE * 2];
            matrix.project_tile(&input, &mut output);
            assert_eq!(output, [2.0, -2.0, 2.0, -7.0, -5.0, 3.0, 20.0, -21.0]);
        }
    }
}

#[test]
#[should_panic(expected = "tile input must contain 4 tokens")]
fn project_tile_rejects_trailing_input() {
    let bytes = 1.0_f32.to_le_bytes().to_vec();
    let matrix = Matrix::new(WeightType::F32, 1, bytes, CpuKernel::Scalar).unwrap();
    matrix.project_tile(&[1.0; PREFILL_TILE + 1], &mut [0.0; PREFILL_TILE]);
}

#[test]
fn softmax_is_stable_under_a_constant_shift() {
    let mut scores = [1000.0, 1000.0, 1000.0 + 2.0_f32.ln()];
    softmax(&mut scores);
    for (actual, expected) in scores.into_iter().zip([0.25, 0.25, 0.5]) {
        assert!((actual - expected).abs() < 1e-5);
    }
}

#[test]
fn packed_kernels_roundtrip_rows_and_preserve_large_scale_arithmetic() {
    for kernel in [CpuKernel::VnniPrecise, CpuKernel::Avx2Packed] {
        if !kernel.is_available() {
            continue;
        }
        const COLUMNS: usize = 96;
        const ROWS: usize = 11; // A partial output row group.
        let mut state = 0x1937_ac81_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let mut bytes = Vec::new();
        for block in 0..ROWS * (COLUMNS / Q8_VALUES) {
            let factor: u16 = [0x3800, 0x2800, 0x3000, 0xc100, 0x0001][block % 5];
            bytes.extend(factor.to_le_bytes());
            bytes.extend((0..Q8_VALUES).map(|_| next()));
        }
        let scalar =
            Matrix::new(WeightType::Q8_0, COLUMNS, bytes.clone(), CpuKernel::Scalar).unwrap();
        let packed = Matrix::new(WeightType::Q8_0, COLUMNS, bytes, kernel).unwrap();
        for row in 0..ROWS {
            let mut a = [0.0; COLUMNS];
            let mut b = [0.0; COLUMNS];
            scalar.read_row(row, &mut a);
            packed.read_row(row, &mut b);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        let tile = kernel.tile_size().unwrap();
        let input: Vec<_> = (0..=tile * COLUMNS)
            .map(|_| f32::from(next() as i8) / 113.0)
            .collect();
        let input = &input[1..];
        let mut output = vec![f32::NAN; tile * ROWS + 1];
        let output = &mut output[1..];
        packed.project_tile(input, output);
        for (token, input) in input.chunks_exact(COLUMNS).enumerate() {
            let mut a = [0.0; ROWS];
            let mut b = [0.0; ROWS];
            scalar.project(input, &mut a);
            packed.project(input, &mut b);
            for ((a, b), c) in a
                .into_iter()
                .zip(b)
                .zip(&output[token * ROWS..(token + 1) * ROWS])
            {
                assert_eq!(b.to_bits(), c.to_bits());
                assert!((a - b).abs() <= 2e-4, "{a} vs {b}");
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        // Tiny exponents use the original block arithmetic, rather than disappearing.
        let mut a = [0.0; ROWS];
        let mut b = [0.0; ROWS];
        let tiny = [f32::from_bits(1); COLUMNS];
        scalar.project(&tiny, &mut a);
        packed.project(&tiny, &mut b);
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        packed.project(&[f32::NAN; COLUMNS], &mut b);
        assert!(b.into_iter().all(f32::is_nan));
    }
}
