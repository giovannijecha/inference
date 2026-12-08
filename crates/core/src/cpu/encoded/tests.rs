use crate::cpu::{CpuKernel, Matrix, WeightType};

fn check(kind: WeightType, block: &[u8], expected: &[f32]) {
    let rows = [block, block].concat();
    let matrix = Matrix::new(kind, expected.len(), rows, CpuKernel::Scalar).unwrap();
    let mut decoded = vec![0.0; expected.len()];
    matrix.read_row(1, &mut decoded);
    assert_eq!(decoded, expected);
    let x: Vec<_> = (0..expected.len()).map(|i| (i % 7) as f32 - 3.0).collect();
    let mut y = [0.0; 2];
    matrix.project(&x, &mut y);
    let dot = expected.iter().zip(x).fold(0.0, |sum, (w, v)| sum + w * v);
    assert_eq!(y, [dot; 2]);
}

#[test]
fn q5_high_bits_select_individual_signed_coefficients() {
    let mut b = [0x51; 22];
    b[..2].copy_from_slice(&0x3800_u16.to_le_bytes()); // scale 1/2
    b[2..6].copy_from_slice(&0x8001_8001_u32.to_le_bytes());
    let mut expected = [-7.5; 32];
    expected[16..].fill(-5.5);
    for i in [0, 15, 16, 31] {
        expected[i] += 8.0;
    }
    check(WeightType::Q5_0, &b, &expected);
}

#[test]
fn q4k_packed_six_bit_scales_and_affine_minima() {
    let mut b = [0; 144];
    b[..4].copy_from_slice(&[0x00, 0x40, 0x00, 0x38]); // scale 2, min unit 1/2
    b[4..16].copy_from_slice(&[
        0x41, 0x82, 0xc3, 0xc4, 0x85, 0x46, 7, 0xc8, 0x11, 0x22, 0x33, 0xfc,
    ]);
    for (fields, code) in b[16..].chunks_exact_mut(32).zip([0x32, 0x54, 0x76, 0x98]) {
        fields.fill(code);
        fields[31] = 0xff;
    }
    let mut expected = Vec::new();
    for (g, (slope, min)) in [1, 2, 3, 4, 17, 34, 51, 60]
        .into_iter()
        .zip([5, 6, 7, 8, 33, 18, 3, 63])
        .enumerate()
    {
        for i in 0..32 {
            let q = if i == 31 { 15 } else { g as i32 + 2 };
            expected.push((2 * slope * q) as f32 - 0.5 * min as f32);
        }
    }
    check(WeightType::Q4K, &b, &expected);
}

#[test]
fn q6k_four_high_bit_planes_and_signed_subgroup_scales() {
    let mut b = [0; 210];
    b[..64].fill(0x21);
    b[64..128].fill(0x87);
    b[128..192].fill(0xe4);
    for (i, scale) in b[192..208].iter_mut().enumerate() {
        *scale = (i as i8 - 7) as u8;
    }
    b[208..].copy_from_slice(&0xb800_u16.to_le_bytes()); // scale -1/2
    let mut expected = Vec::new();
    for (g, q) in [-31, -15, 2, 18, -25, -9, 8, 24].into_iter().enumerate() {
        for i in 0..32 {
            expected.push(-0.5 * (g as i32 * 2 + i / 16 - 7) as f32 * q as f32);
        }
    }
    check(WeightType::Q6K, &b, &expected);
}

#[test]
fn bfloat_values_and_invalid_encodings() {
    check(WeightType::Bf16, &[0xa0, 0x3f, 0x80, 0xbf], &[1.25, -1.0]);
    for (kind, offset) in [
        (WeightType::Q5_0, 0),
        (WeightType::Q4K, 2),
        (WeightType::Q6K, 208),
    ] {
        let (width, size) = kind.block();
        let mut b = vec![0; size];
        b[offset..offset + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        assert!(Matrix::new(kind, width, b, CpuKernel::Scalar).is_err());
        assert!(Matrix::new(kind, width - 1, vec![0; size], CpuKernel::Scalar).is_err());
    }
    assert!(Matrix::new(WeightType::Bf16, 1, vec![0x80, 0x7f], CpuKernel::Scalar).is_err());
    assert!(Matrix::new(WeightType::Bf16, 0, Vec::new(), CpuKernel::Scalar).is_err());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn packed_quantized_products_match_every_scalar_lane_and_tail() {
    use crate::{CpuConfig, cpu::Cpu, ops::Ops};
    if !CpuKernel::Avx2Packed.is_available() {
        return;
    }
    let threads = std::thread::available_parallelism().unwrap().get().min(2);
    let device = Cpu::configured(CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads,
        affinity: None,
    })
    .unwrap();
    let _guard = device.enter().unwrap();
    for kind in [
        WeightType::Bf16,
        WeightType::Q5_0,
        WeightType::Q4K,
        WeightType::Q6K,
    ] {
        let (width, bytes) = kind.block();
        let blocks = if kind == WeightType::Bf16 { 57 } else { 2 };
        let columns = width * blocks;
        let rows = 97;
        let mut raw = vec![0; rows * bytes * blocks];
        let mut n = 799_u32;
        for (i, block) in raw.chunks_exact_mut(bytes).enumerate() {
            for byte in block.iter_mut() {
                n = n.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (n >> 24) as u8;
            }
            let d = if kind == WeightType::Q6K { 208 } else { 0 };
            let scale = [0x3800_u16, 0xbc04, 0x321f, 0x3381][i % 4];
            block[d..d + 2].copy_from_slice(&scale.to_le_bytes());
            if kind == WeightType::Q4K {
                block[2..4].copy_from_slice(&0x2643_u16.to_le_bytes());
            }
        }
        let scalar = Matrix::new(kind, columns, raw.clone(), CpuKernel::Scalar).unwrap();
        let packed = device.matrix(kind, columns, rows, raw).unwrap();
        for row in [0, 7, 8, 63, 96] {
            let mut a = vec![0.0; columns];
            let mut b = a.clone();
            scalar.read_row(row, &mut a);
            packed.read_row(row, &mut b);
            assert_eq!(a, b);
        }
        // Fifteen tokens exercise the eight-, four-, two- and one-token tails.
        let count = 15;
        let input: Vec<_> = (0..columns * count)
            .map(|i| ((i * 193 % 751) as f32 - 200.0) / 81.0)
            .collect();
        let mut expected = vec![0.0; rows * count];
        for (x, y) in input
            .chunks_exact(columns)
            .zip(expected.chunks_exact_mut(rows))
        {
            scalar.project(x, y);
        }
        let mut result = vec![0.0; rows * count];
        packed.project_checked(&input, &mut result, count).unwrap();
        assert!(
            expected
                .iter()
                .zip(result)
                .all(|(&x, y)| x.to_bits() == y.to_bits()),
            "{kind:?}"
        );
    }
}
