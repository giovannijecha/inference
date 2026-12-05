//! Device verification of lossless scale dictionaries and raw fallback.

use super::{close, download, gpu};
use crate::{
    CpuKernel,
    cpu::Matrix as CpuMatrix,
    ops::{Batch, Ops, WeightType},
};

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn high_scale_codes_and_raw_fallback_preserve_original_rows() {
    let d = gpu();
    let _guard = d.enter().unwrap();
    let columns = 32;
    for rows in [837, 1025] {
        let bytes: Vec<_> = (0..rows)
            .flat_map(|row| {
                (0x1800_u16 + row as u16).to_le_bytes().into_iter().chain(
                    (0..columns)
                        .map(move |column| (if column % 3 == 0 { 7_i8 } else { -3_i8 }) as u8),
                )
            })
            .collect();
        let plane = super::super::scale_plane::encode_scales(&bytes, columns, rows).unwrap();
        assert_eq!(
            u32::from_le_bytes(plane[..4].try_into().unwrap()),
            u32::from(rows < 1024)
        );
        let oracle =
            CpuMatrix::new(WeightType::Q8_0, columns, bytes.clone(), CpuKernel::Scalar).unwrap();
        let matrix = d.matrix(WeightType::Q8_0, columns, rows, bytes).unwrap();
        let ids: Vec<_> = (0..rows as u32).collect();
        let mut output = d.scratch(rows * columns).unwrap();
        // The operation's sequence control is just a list of valid row IDs.
        // Use bounded chunks so the test also covers the device ID capacity.
        let mut expected = vec![0.0; rows * columns];
        for (row, values) in expected.chunks_exact_mut(columns).enumerate() {
            oracle.read_row(row, values);
        }
        for tokens in ids.chunks(512) {
            let mut control = d.ids(tokens.len()).unwrap();
            d.prepare_batch(
                Batch {
                    start: 0,
                    count: tokens.len(),
                },
                tokens,
                &mut control,
            )
            .unwrap();
            d.embedding(&matrix, columns, tokens, &control, &mut output)
                .unwrap();
            let begin = tokens[0] as usize * columns;
            close(
                &download(&output, tokens.len() * columns),
                &expected[begin..begin + tokens.len() * columns],
                0.0,
            );
        }
        let source = vec![0.25; columns];
        let input = d.vector(source.clone()).unwrap();
        let mut actual = d.scratch(rows).unwrap();
        let mut expected = vec![0.0; rows];
        oracle.project(&source, &mut expected);
        d.project(&matrix, &input, &mut actual, 1).unwrap();
        close(&download(&actual, rows), &expected, 1e-6);
    }
}
