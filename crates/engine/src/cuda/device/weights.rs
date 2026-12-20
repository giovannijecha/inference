//! Batched, contiguous CUDA weight loading with double-buffered pinned host
//! staging, async PCIe H2D transfers, and overlapped GPU tile repacking.

use std::{
    ffi::c_void,
    ptr,
    sync::{Arc, OnceLock},
};

pub(in crate::cuda) use super::staging::WeightBatch;
use super::{
    buffer::Buffer,
    dispatch::launch,
    staging::{PendingMatrix, STAGING_BYTES, WEIGHT_BATCH_BYTES},
};
use crate::{
    Error, Result,
    cuda::{Cuda, Matrix},
    ops::WeightType,
};

/// A matrix owns its arena view after the enclosing weight batch is flushed.
#[derive(Clone)]
pub(in crate::cuda) struct MatrixStorage(Arc<OnceLock<Buffer>>);

impl MatrixStorage {
    pub(in crate::cuda) fn pointer(&self) -> u64 {
        self.0
            .get()
            .expect("CUDA weights must be finalized before inference")
            .pointer()
    }
}

struct MatrixPlan {
    packed_bytes: usize,
    q4_panels: bool,
    q6_panels: bool,
    columns_u32: u32,
    rows_u32: u32,
}

impl Cuda {
    pub(in crate::cuda) fn begin_weight_batch(&self) -> Result<()> {
        let mut pending = self
            .pending_weights
            .lock()
            .map_err(|_| Error::device("CUDA weight batch lock"))?;
        if pending.is_some() {
            return Err(Error::invalid("CUDA weight batch already active"));
        }
        *pending = Some(Box::new(WeightBatch::new(&self.context)?));
        Ok(())
    }

    pub(in crate::cuda) fn finish_weight_batch(&self) -> Result<()> {
        let mut batch = self
            .pending_weights
            .lock()
            .map_err(|_| Error::device("CUDA weight batch lock"))?
            .take()
            .ok_or_else(|| Error::invalid("CUDA weight batch is not active"))?;
        let _current = self.context.enter()?;
        self.flush_current_slot(&mut batch)?;
        // SAFETY: context is current; wait for all async uploads and repacks.
        self.context.api.check(
            unsafe { (self.context.api.stream_sync)(batch.stream) },
            "synchronize CUDA weight uploads",
        )?;
        Ok(())
    }

    fn plan_matrix(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        encoded: &[u8],
    ) -> Result<MatrixPlan> {
        if columns == 0 || rows == 0 {
            return Err(Error::invalid("CUDA matrix dimensions must be positive"));
        }
        let row_bytes = kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("CUDA matrix width"))?;
        if row_bytes.checked_mul(rows) != Some(encoded.len()) {
            return Err(Error::invalid("CUDA matrix byte count"));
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
        let q4_panels = kind == WeightType::Q4K
            && rows.is_multiple_of(16)
            && columns.is_multiple_of(256)
            && self.compute == crate::CudaCompute::Balanced;
        let q6_panels = kind == WeightType::Q6K
            && rows < 65_536
            && rows.is_multiple_of(16)
            && columns.is_multiple_of(256)
            && self.compute == crate::CudaCompute::Balanced;
        let packed_bytes = if q4_panels {
            (rows / 16)
                .checked_mul(columns / 256)
                .and_then(|n| n.checked_mul(2368))
                .ok_or_else(|| Error::invalid("CUDA Q4 panel size overflow"))?
        } else if q6_panels {
            (rows / 16)
                .checked_mul(columns / 32)
                .and_then(|n| n.checked_mul(576))
                .ok_or_else(|| Error::invalid("CUDA Q6 panel size overflow"))?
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
        Ok(MatrixPlan {
            packed_bytes,
            q4_panels,
            q6_panels,
            columns_u32,
            rows_u32,
        })
    }

    pub(in crate::cuda) fn load_matrix_slice(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        encoded: &[u8],
    ) -> Result<Matrix> {
        let plan = self.plan_matrix(kind, columns, rows, encoded)?;
        let destination = Arc::new(OnceLock::new());
        let matrix = Matrix {
            data: MatrixStorage(Arc::clone(&destination)),
            q4_panels: plan.q4_panels,
            q6_panels: plan.q6_panels,
            kind,
            columns,
            rows,
        };
        let validate_kind = (!matches!(kind, WeightType::F32 | WeightType::Q8_0)).then_some(kind);
        let mut pending = self
            .pending_weights
            .lock()
            .map_err(|_| Error::device("CUDA weight batch lock"))?;
        if let Some(batch) = pending.as_mut() {
            let _current = self.context.enter()?;
            if encoded.len() > STAGING_BYTES {
                self.flush_current_slot(batch)?;
                self.upload_large_matrix(batch, kind, &plan, encoded, validate_kind, destination)?;
                return Ok(matrix);
            }
            let src_off = WeightBatch::next_src_offset(batch.src_used);
            let (_, dst_end) =
                WeightBatch::next_dst_offset_and_end(batch.dst_bytes, plan.packed_bytes)?;
            if !batch.matrices.is_empty()
                && (src_off + encoded.len() > STAGING_BYTES || dst_end > WEIGHT_BATCH_BYTES)
            {
                self.flush_current_slot(batch)?;
            }
            let (dst_offset, new_dst_end) =
                WeightBatch::next_dst_offset_and_end(batch.dst_bytes, plan.packed_bytes)?;
            let src_offset = batch.copy_into_current(encoded, validate_kind)?;
            batch.dst_bytes = new_dst_end;
            batch.matrices.push(PendingMatrix {
                src_offset,
                src_bytes: encoded.len(),
                packed_bytes: plan.packed_bytes,
                dst_offset,
                kind,
                q4_panels: plan.q4_panels,
                q6_panels: plan.q6_panels,
                columns: plan.columns_u32,
                rows: plan.rows_u32,
                destination,
            });
            return Ok(matrix);
        }
        drop(pending);
        if let Some(vk) = validate_kind {
            vk.validate(encoded)?;
        }
        self.upload_single_sync(kind, &plan, encoded, destination)?;
        Ok(matrix)
    }

    fn upload_large_matrix(
        &self,
        batch: &mut WeightBatch,
        kind: WeightType,
        plan: &MatrixPlan,
        encoded: &[u8],
        validate_kind: Option<WeightType>,
        destination: Arc<OnceLock<Buffer>>,
    ) -> Result<()> {
        let arena = Buffer::new(&self.context, plan.packed_bytes, false)?;
        let needs_repack = plan.q4_panels || plan.q6_panels || kind == WeightType::Q8_0;
        if needs_repack {
            let raw = Buffer::new(&self.context, encoded.len(), false)?;
            batch.stream_chunks(raw.pointer(), encoded, validate_kind)?;
            self.launch_repack(
                batch.stream,
                raw.pointer(),
                arena.pointer(),
                kind,
                plan.q4_panels,
                plan.q6_panels,
                plan.columns_u32,
                plan.rows_u32,
            )?;
            self.context.api.check(
                unsafe { (self.context.api.stream_sync)(batch.stream) },
                "sync large CUDA matrix repack",
            )?;
        } else {
            batch.stream_chunks(arena.pointer(), encoded, validate_kind)?;
        }
        destination
            .set(arena)
            .map_err(|_| Error::invalid("CUDA matrix storage initialized twice"))?;
        Ok(())
    }

    fn flush_current_slot(&self, batch: &mut WeightBatch) -> Result<()> {
        if batch.matrices.is_empty() {
            return Ok(());
        }
        let arena = Buffer::new(&self.context, batch.dst_bytes, false)?;
        let matrices = std::mem::take(&mut batch.matrices);
        let src_used = batch.src_used;
        let stream = batch.stream;
        let needs_repack = matrices
            .iter()
            .any(|m| m.q4_panels || m.q6_panels || m.kind == WeightType::Q8_0);
        let host_ptr = batch.slots[batch.cur].host_ptr;
        let raw_base = if needs_repack {
            let raw = batch.slots[batch.cur].ensure_raw_gpu(src_used)?;
            // SAFETY: host_ptr[..src_used] is pinned and stays immutable until event wait.
            self.context.api.check(
                unsafe {
                    (self.context.api.upload_async)(
                        raw.pointer(),
                        host_ptr.cast(),
                        src_used,
                        stream,
                    )
                },
                "async upload CUDA raw weight batch",
            )?;
            raw.pointer()
        } else {
            0
        };
        for m in matrices {
            let view = arena.view(m.dst_offset / 4, m.packed_bytes / 4)?;
            let repack = m.q4_panels || m.q6_panels || m.kind == WeightType::Q8_0;
            if repack {
                self.launch_repack(
                    stream,
                    raw_base + m.src_offset as u64,
                    view.pointer(),
                    m.kind,
                    m.q4_panels,
                    m.q6_panels,
                    m.columns,
                    m.rows,
                )?;
            } else {
                // SAFETY: pinned source slice lives until slot event completes.
                self.context.api.check(
                    unsafe {
                        (self.context.api.upload_async)(
                            view.pointer(),
                            host_ptr.add(m.src_offset).cast(),
                            m.src_bytes,
                            stream,
                        )
                    },
                    "async upload CUDA matrix",
                )?;
            }
            m.destination
                .set(view)
                .map_err(|_| Error::invalid("CUDA matrix storage initialized twice"))?;
        }
        batch.record_and_advance()
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_repack(
        &self,
        stream: *mut c_void,
        raw_ptr: u64,
        dst_ptr: u64,
        kind: WeightType,
        q4_panels: bool,
        q6_panels: bool,
        columns: u32,
        rows: u32,
    ) -> Result<()> {
        self.context.on_stream(stream as usize, || {
            if q4_panels {
                let panels = (rows / 16) * (columns / 256);
                launch!(self, PackQ4Tiles, [panels, 1, 1], 256; raw_ptr, dst_ptr, columns)
            } else if q6_panels {
                let panels = (rows / 16) * (columns / 32);
                launch!(self, PackQ6Tiles, [panels, 1, 1], 32; raw_ptr, dst_ptr, columns)
            } else if kind == WeightType::Q8_0 {
                let blocks = columns / 32;
                let row_groups = rows.div_ceil(16);
                let tiles = row_groups
                    .checked_mul(blocks)
                    .ok_or_else(|| Error::invalid("CUDA Q8 tile count overflow"))?;
                let grid = [tiles.div_ceil(8).min(65_535), 1, 1];
                launch!(self, PackQ8, grid, 256; raw_ptr, dst_ptr, columns, rows)
            } else {
                Ok(())
            }
        })
    }

    fn upload_single_sync(
        &self,
        kind: WeightType,
        plan: &MatrixPlan,
        encoded: &[u8],
        destination: Arc<OnceLock<Buffer>>,
    ) -> Result<()> {
        let _current = self.context.enter()?;
        let arena = Buffer::new(&self.context, plan.packed_bytes, false)?;
        let needs_repack = plan.q4_panels || plan.q6_panels || kind == WeightType::Q8_0;
        if needs_repack {
            let raw = Buffer::new(&self.context, encoded.len(), false)?;
            raw.upload_bytes(encoded)?;
            self.launch_repack(
                ptr::null_mut(),
                raw.pointer(),
                arena.pointer(),
                kind,
                plan.q4_panels,
                plan.q6_panels,
                plan.columns_u32,
                plan.rows_u32,
            )?;
            self.context.synchronize()?;
        } else {
            arena.upload_bytes(encoded)?;
        }
        destination
            .set(arena)
            .map_err(|_| Error::invalid("CUDA matrix storage initialized twice"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_arena_offsets_align_without_rounding_each_matrix() {
        assert_eq!(
            WeightBatch::next_dst_offset_and_end(257, 100).unwrap(),
            (512, 612)
        );
        assert_eq!(
            WeightBatch::next_dst_offset_and_end(512, 100).unwrap(),
            (512, 612)
        );
        assert!(WeightBatch::next_dst_offset_and_end(usize::MAX, 4).is_err());
    }
}
