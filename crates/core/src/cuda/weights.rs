//! Batched, contiguous CUDA weight storage during model loading.

use std::sync::{Arc, OnceLock};

use super::{Cuda, Matrix, buffer::Buffer, dispatch::launch};
use crate::{Error, Result, ops::WeightType};

const WEIGHT_BATCH_BYTES: usize = 128 << 20;
const MATRIX_ALIGNMENT: usize = 256;

#[cfg(test)]
static Q4_PANELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A matrix owns its arena view after the enclosing weight batch is flushed.
pub(super) struct MatrixStorage(Arc<OnceLock<Buffer>>);

impl MatrixStorage {
    pub(super) fn pointer(&self) -> u64 {
        self.0
            .get()
            .expect("CUDA weights must be finalized before inference")
            .pointer()
    }
}

struct PendingMatrix {
    encoded: Vec<u8>,
    packed_bytes: usize,
    offset: usize,
    kind: WeightType,
    #[cfg(test)]
    q4_panels: bool,
    columns: u32,
    rows: u32,
    destination: Arc<OnceLock<Buffer>>,
}

#[derive(Default)]
pub(super) struct WeightBatch {
    matrices: Vec<PendingMatrix>,
    bytes: usize,
}

impl WeightBatch {
    fn next_offset_and_end(&self, packed_bytes: usize) -> Result<(usize, usize)> {
        let offset = self
            .bytes
            .checked_add(MATRIX_ALIGNMENT - 1)
            .map(|bytes| bytes & !(MATRIX_ALIGNMENT - 1))
            .ok_or_else(|| Error::invalid("CUDA weight arena offset overflow"))?;
        let end = offset
            .checked_add(packed_bytes)
            .ok_or_else(|| Error::invalid("CUDA weight arena size overflow"))?;
        Ok((offset, end))
    }

    fn push(&mut self, mut matrix: PendingMatrix) -> Result<()> {
        let (offset, end) = self.next_offset_and_end(matrix.packed_bytes)?;
        self.matrices
            .try_reserve(1)
            .map_err(|_| Error::invalid("could not reserve CUDA weight batch"))?;
        matrix.offset = offset;
        self.matrices.push(matrix);
        self.bytes = end;
        Ok(())
    }
}

impl Cuda {
    #[cfg(test)]
    pub(crate) fn set_q4_panel_probe(enabled: bool) {
        Q4_PANELS.store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn begin_weight_batch(&self) -> Result<()> {
        let mut pending = self
            .pending_weights
            .lock()
            .map_err(|_| Error::device("CUDA weight batch lock"))?;
        if pending.is_some() {
            return Err(Error::invalid("CUDA weight batch already active"));
        }
        *pending = Some(Box::default());
        Ok(())
    }

    pub(super) fn finish_weight_batch(&self) -> Result<()> {
        let batch = self
            .pending_weights
            .lock()
            .map_err(|_| Error::device("CUDA weight batch lock"))?
            .take()
            .ok_or_else(|| Error::invalid("CUDA weight batch is not active"))?;
        self.flush_weight_batch(*batch)
    }

    pub(super) fn load_matrix(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        encoded: Vec<u8>,
    ) -> Result<Matrix> {
        if columns == 0 || rows == 0 {
            return Err(Error::invalid("CUDA matrix dimensions must be positive"));
        }
        let row_bytes = kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("CUDA matrix width"))?;
        if row_bytes.checked_mul(rows) != Some(encoded.len()) {
            return Err(Error::invalid("CUDA matrix byte count"));
        }
        if !matches!(kind, WeightType::F32 | WeightType::Q8_0) {
            kind.validate(&encoded)?;
        }
        let columns_u32 = u32::try_from(columns)
            .map_err(|_| Error::invalid("CUDA matrix columns exceed device range"))?;
        let rows_u32 = u32::try_from(rows)
            .map_err(|_| Error::invalid("CUDA matrix rows exceed device range"))?;
        let elements = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::invalid("CUDA matrix element count overflow"))?;
        u32::try_from(elements)
            .map_err(|_| Error::invalid("CUDA matrix indices exceed device range"))?;
        #[cfg(test)]
        let q4_panels = kind == WeightType::Q4K
            && rows.is_multiple_of(16)
            && Q4_PANELS.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let q4_panels = false;
        let packed_bytes = if q4_panels {
            (rows / 16)
                .checked_mul(columns / 256)
                .and_then(|n| n.checked_mul(2368))
                .ok_or_else(|| Error::invalid("CUDA Q4 panel size overflow"))?
        } else if kind == WeightType::Q8_0 {
            let padded = rows
                .div_ceil(16)
                .checked_mul(16)
                .ok_or_else(|| Error::invalid("CUDA packed row count overflow"))?;
            let packed = padded
                .checked_mul(row_bytes)
                .ok_or_else(|| Error::invalid("CUDA packed matrix size overflow"))?;
            u32::try_from(packed)
                .map_err(|_| Error::invalid("CUDA packed matrix exceeds device range"))?;
            packed
        } else {
            encoded
                .len()
                .checked_add(3)
                .map(|bytes| bytes & !3)
                .ok_or_else(|| Error::invalid("CUDA matrix size overflow"))?
        };
        if packed_bytes == 0 || !packed_bytes.is_multiple_of(4) {
            return Err(Error::invalid("CUDA packed matrix alignment"));
        }
        let destination = Arc::new(OnceLock::new());
        let matrix = Matrix {
            data: MatrixStorage(Arc::clone(&destination)),
            #[cfg(test)]
            q4_panels,
            kind,
            columns,
            rows,
        };
        let pending_matrix = PendingMatrix {
            encoded,
            packed_bytes,
            offset: 0,
            kind,
            columns: columns_u32,
            #[cfg(test)]
            q4_panels,
            rows: rows_u32,
            destination,
        };
        let mut pending = self
            .pending_weights
            .lock()
            .map_err(|_| Error::device("CUDA weight batch lock"))?;
        if let Some(batch) = pending.as_mut() {
            let next_end = batch.next_offset_and_end(pending_matrix.packed_bytes)?.1;
            if !batch.matrices.is_empty()
                && (pending_matrix.packed_bytes >= WEIGHT_BATCH_BYTES
                    || next_end > WEIGHT_BATCH_BYTES)
            {
                let full = std::mem::take(batch.as_mut());
                self.flush_weight_batch(full)?;
            }
            batch.push(pending_matrix)?;
            if batch.bytes >= WEIGHT_BATCH_BYTES {
                let full = std::mem::take(batch.as_mut());
                self.flush_weight_batch(full)?;
            }
        } else {
            drop(pending);
            let mut single = WeightBatch::default();
            single.push(pending_matrix)?;
            self.flush_weight_batch(single)?;
        }
        Ok(matrix)
    }

    fn flush_weight_batch(&self, batch: WeightBatch) -> Result<()> {
        if batch.matrices.is_empty() {
            return Ok(());
        }
        let _current = self.context.enter()?;
        // All matrix views retain this single allocation after the local
        // arena handle drops. No destination is published before its upload.
        let arena = Buffer::new(&self.context, batch.bytes, false)?;
        for matrix in batch.matrices {
            let view = arena.view(matrix.offset / 4, matrix.packed_bytes / 4)?;
            #[cfg(test)]
            if matrix.q4_panels {
                let raw = Buffer::new(&self.context, matrix.encoded.len(), false)?;
                raw.upload_bytes(&matrix.encoded)?;
                let panels = (matrix.rows / 16) * (matrix.columns / 256);
                launch!(self, PackQ4Tiles, [panels,1,1],256;
                    raw.pointer(), view.pointer(), matrix.columns)?;
                self.context.synchronize()?;
                matrix
                    .destination
                    .set(view)
                    .map_err(|_| Error::invalid("CUDA matrix storage initialized twice"))?;
                continue;
            }
            if matrix.kind == WeightType::Q8_0 {
                let raw = Buffer::new(&self.context, matrix.encoded.len(), false)?;
                raw.upload_bytes(&matrix.encoded)?;
                let blocks = matrix.columns / 32;
                let row_groups = matrix.rows.div_ceil(16);
                let tiles = row_groups
                    .checked_mul(blocks)
                    .ok_or_else(|| Error::invalid("CUDA Q8 tile count overflow"))?;
                let grid = [tiles.div_ceil(8).min(65_535), 1, 1];
                launch!(self, PackQ8, grid, 256;
                    raw.pointer(), view.pointer(), matrix.columns, matrix.rows)?;
                self.context.synchronize()?;
            } else {
                view.upload_bytes(&matrix.encoded)?;
            }
            matrix
                .destination
                .set(view)
                .map_err(|_| Error::invalid("CUDA matrix storage initialized twice"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_arena_offsets_align_without_rounding_each_matrix() {
        let batch = WeightBatch {
            matrices: Vec::new(),
            bytes: 257,
        };
        assert_eq!(batch.next_offset_and_end(100).unwrap(), (512, 612));
        let batch = WeightBatch {
            matrices: Vec::new(),
            bytes: 512,
        };
        assert_eq!(batch.next_offset_and_end(100).unwrap(), (512, 612));
        let full = WeightBatch {
            matrices: Vec::new(),
            bytes: usize::MAX,
        };
        assert!(full.next_offset_and_end(4).is_err());
    }
}
