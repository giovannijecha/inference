//! Stage only the current batch's exact half-scale planes for hot MMA loops.

use super::{
    Cuda, Matrix,
    buffer::Buffer,
    dispatch::{dim, grid, launch},
};
use crate::{Error, Result};

impl Cuda {
    pub(super) fn with_raw_scales<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        consume: impl FnOnce([u64; N]) -> Result<()>,
    ) -> Result<()> {
        let padded = matrices.map(|m| m.rows.next_multiple_of(16));
        let counts = std::array::from_fn::<_, N, _>(|i| padded[i] * (matrices[i].columns / 32));
        let bytes: usize = (0..N)
            .filter(|&i| matrices[i].compressed_scales)
            .map(|i| counts[i] * 2)
            .sum();
        // Only batched projections use this scratch. Keep the lock through
        // all consuming launches on the ordered default stream.
        let mut scratch = self
            .scale_scratch
            .lock()
            .map_err(|_| Error::device("CUDA scale staging lock"))?;
        if bytes > 0 && scratch.as_ref().is_none_or(|b| b.len() * 4 < bytes) {
            drop(scratch.take());
            *scratch = Some(Box::new(Buffer::new(&self.context, bytes, false)?));
        }
        let mut pointers = [0_u64; N];
        let mut offset = 0;
        for (i, matrix) in matrices.into_iter().enumerate() {
            pointers[i] = if matrix.compressed_scales {
                let dst = scratch.as_ref().expect("scale staging").pointer() + offset as u64;
                launch!(self, UnpackQ8Scales, grid(counts[i], 256), 256;
                    matrix.data.pointer(), dst, dim(matrix.columns), dim(matrix.rows))?;
                offset += counts[i] * 2;
                dst
            } else {
                matrix.data.pointer() + (padded[i] * matrix.columns + 16) as u64
            };
        }
        consume(pointers)
    }
}
