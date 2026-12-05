//! Long Q16 K reductions, including uneven block splits.
use super::{close, download, encoded, quantized::scalar, values};
use crate::{
    CudaCompute,
    cuda::Cuda,
    ops::{Ops, WeightType},
};

#[test]
#[ignore = "requires a compute capability 12.0 CUDA device"]
fn long_q16_reductions_preserve_declared_block_arithmetic() {
    let d = Cuda::open(0, CudaCompute::Q16).unwrap();
    let _guard = d.enter().unwrap();
    let rows = 32;
    for columns in [4096, 4128] {
        let bytes = encoded(WeightType::Q8_0, columns, rows);
        let matrix = d
            .matrix(WeightType::Q8_0, columns, rows, bytes.clone())
            .unwrap();
        for count in [1, 64] {
            let mut source: Vec<_> = values(columns * count, count)
                .into_iter()
                .map(|v| v * 0.0625)
                .collect();
            source[32..64].fill(1e-35);
            let input = d.projection_input(columns, count).unwrap();
            input.upload_f32(&source).unwrap();
            let mut output = d.scratch(count * rows).unwrap();
            d.project(&matrix, &input, &mut output, count).unwrap();
            close(
                &download(&output, count * rows),
                &scalar(&bytes, &source, columns, rows),
                5e-4,
            );
        }
    }
}
