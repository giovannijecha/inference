//! Shared device storage and pointer marshaling for independent decode lanes.

use super::lanes::BatchOutput;
use crate::{
    Result,
    cuda::{Cuda, attention::paged::MAX_PAGED_DECODE_SPLITS, device::buffer::Buffer},
    ops::Heads,
};

pub(crate) const MAX_PAGED_BATCH: usize = 16;

pub(crate) struct DecodeBuffers {
    pub seq_ids: Buffer,
    pub positions: Buffer,
    pub seq_lens: Buffer,
    pub partials: Buffer,
    pub output: BatchOutput,
}

impl DecodeBuffers {
    /// Allocates architecture storage between lane controls and decode scratch.
    /// This keeps the device allocation order stable for both recipes.
    pub fn new_with<T>(
        cuda: &Cuda,
        max_batch: usize,
        heads: Heads,
        vocab: usize,
        extension: impl FnOnce() -> Result<T>,
    ) -> Result<(Self, T)> {
        let seq_ids = cuda.allocate(max_batch, false)?;
        let positions = cuda.allocate(max_batch, false)?;
        let seq_lens = cuda.allocate(max_batch, false)?;
        let extension = extension()?;
        let partials = cuda.allocate(
            max_batch * heads.query * MAX_PAGED_DECODE_SPLITS * (heads.width + 2),
            false,
        )?;
        let output = BatchOutput::new(cuda, max_batch, vocab)?;
        Ok((
            Self {
                seq_ids,
                positions,
                seq_lens,
                partials,
                output,
            },
            extension,
        ))
    }
}

/// Upload column-major pointer rows with the same padded lane stride as the kernels.
pub(crate) fn upload_pointer_columns(
    target: &Buffer,
    columns: usize,
    stride: usize,
    lanes: usize,
    mut pointer: impl FnMut(usize, usize) -> u64,
) -> Result<()> {
    let mut bytes = vec![0u8; columns * stride * 8];
    for column in 0..columns {
        for lane in 0..lanes {
            let offset = (column * stride + lane) * 8;
            bytes[offset..offset + 8].copy_from_slice(&pointer(column, lane).to_ne_bytes());
        }
    }
    target.upload_bytes_at(0, &bytes)
}
