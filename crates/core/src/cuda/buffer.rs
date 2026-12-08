//! Owned native device storage. No host dereference of GPU pointers.

use std::{mem::size_of_val, sync::Arc};

use super::context::Context;
use crate::{Error, Result};

struct Allocation {
    context: Arc<Context>,
    pointer: u64,
    bytes: usize,
}

pub(crate) struct Buffer {
    owner: Arc<Allocation>,
    offset: usize,
    bytes: usize,
    // Opt-in vector encoding is bound to this workspace's captured schedule.
    quant_encoding: Option<Arc<Allocation>>,
    batch_quant_encoding: bool,
    producer_encoded: bool,
}

impl Buffer {
    /// Requires a current context. Bytes are uninitialized unless zeroed.
    pub(super) fn new(context: &Arc<Context>, bytes: usize, zero: bool) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::invalid("empty CUDA allocation"));
        }
        let mut pointer = 0;
        // SAFETY: a live current CUDA context and valid pointer output.
        context.api.check(
            unsafe { (context.api.alloc)(&mut pointer, bytes) },
            "allocate CUDA memory",
        )?;
        let buffer = Self {
            owner: Arc::new(Allocation {
                context: Arc::clone(context),
                pointer,
                bytes,
            }),
            offset: 0,
            bytes,
            quant_encoding: None,
            batch_quant_encoding: false,
            producer_encoded: false,
        };
        context.account_allocation(bytes);
        if zero {
            buffer.clear()?;
        }
        Ok(buffer)
    }

    pub(super) fn pointer(&self) -> u64 {
        self.owner.pointer + self.offset as u64
    }

    pub(super) fn len(&self) -> usize {
        self.bytes / 4
    }

    /// A bounded F32 view of an arena. The device schedule must keep
    /// overlapping views in disjoint phases; no host references are exposed.
    pub(crate) fn view(&self, offset: usize, len: usize) -> Result<Self> {
        if !offset.is_multiple_of(4) || len == 0 || offset > self.len() || len > self.len() - offset
        {
            return Err(Error::invalid("CUDA scratch view outside aligned arena"));
        }
        Ok(Self {
            owner: Arc::clone(&self.owner),
            offset: self.offset + offset * 4,
            bytes: len * 4,
            quant_encoding: self.quant_encoding.clone(),
            batch_quant_encoding: self.batch_quant_encoding,
            // Shared storage is not a valid encoding of this view until
            // explicitly produced or prepared for its next projection.
            producer_encoded: false,
        })
    }

    pub(super) fn with_quant_encoding(mut self, width: usize, planes: usize) -> Result<Self> {
        if planes == 0 {
            return Ok(self);
        }
        let bytes = width
            .div_ceil(32)
            .checked_mul(32 * planes + 8)
            .ok_or_else(|| Error::invalid("CUDA quantized vector capacity overflow"))?;
        self.quant_encoding = Some(Self::new(&self.owner.context, bytes, false)?.owner);
        Ok(self)
    }

    pub(super) fn quant_encoding(&self, width: usize, planes: usize) -> Option<[u64; 3]> {
        let allocation = self.quant_encoding.as_ref()?;
        let blocks = width / 32;
        if !width.is_multiple_of(32) || blocks.checked_mul(32 * planes + 8)? > allocation.bytes {
            return None;
        }
        let digits = allocation.pointer;
        let scales = digits + (width * planes) as u64;
        Some([digits, scales, scales + (blocks * 4) as u64])
    }

    pub(super) fn with_quant_batch_encoding(
        mut self,
        width: usize,
        count: usize,
        planes: usize,
    ) -> Result<Self> {
        if planes == 0 {
            return Ok(self);
        }
        if count == 1 || !width.is_multiple_of(32) {
            return self.with_quant_encoding(width, planes);
        }
        let tokens = count.next_multiple_of(8);
        let bytes = (width / 32)
            .checked_mul(tokens)
            .and_then(|groups| groups.checked_mul(32 * planes + 8))
            .and_then(|bytes| bytes.checked_add(tokens.checked_mul(4)?))
            .ok_or_else(|| Error::invalid("CUDA quantized batch capacity overflow"))?;
        self.quant_encoding = Some(Self::new(&self.owner.context, bytes, false)?.owner);
        self.batch_quant_encoding = true;
        Ok(self)
    }

    pub(super) fn quant_batch_encoding(
        &self,
        width: usize,
        count: usize,
        planes: usize,
    ) -> Option<[u64; 3]> {
        if count < 8 || !count.is_multiple_of(8) {
            return None;
        }
        self.quant_batch_storage(width, count, planes)
    }

    /// Storage for a batch, including explicitly encoded padded tails.
    pub(super) fn quant_batch_storage(
        &self,
        width: usize,
        count: usize,
        planes: usize,
    ) -> Option<[u64; 3]> {
        if !self.batch_quant_encoding || count < 2 || !width.is_multiple_of(32) || planes == 0 {
            return None;
        }
        let allocation = self.quant_encoding.as_ref()?;
        let padded = count.checked_add(7)? / 8 * 8;
        let groups = (width / 32).checked_mul(padded)?;
        let bytes = groups
            .checked_mul(32 * planes + 8)?
            .checked_add(padded.checked_mul(4)?)?;
        if bytes > allocation.bytes {
            return None;
        }
        let digits = allocation.pointer;
        let scales = digits + (groups * 32 * planes) as u64;
        Some([digits, scales, scales + (groups * 4) as u64])
    }

    // This buffer has a known producer which also encodes eligible vectors
    // or complete token panels before the next projection consumes them.
    pub(super) fn for_encoded_producer(mut self) -> Self {
        self.producer_encoded = self.quant_encoding.is_some();
        self
    }

    pub(super) fn producer_encoded(&self) -> bool {
        self.producer_encoded
    }

    pub(super) fn set_producer_encoded(&mut self, ready: bool) {
        self.producer_encoded = ready && self.quant_encoding.is_some();
    }

    pub(super) fn clear(&self) -> Result<()> {
        // SAFETY: this is an owned allocation of exactly self.bytes bytes.
        self.owner.context.api.check(
            unsafe { (self.owner.context.api.zero)(self.pointer(), 0, self.bytes) },
            "zero CUDA memory",
        )
    }

    pub(super) fn upload_bytes(&self, source: &[u8]) -> Result<()> {
        self.upload(source.as_ptr().cast(), source.len())
    }

    pub(super) fn upload_f32(&self, source: &[f32]) -> Result<()> {
        self.upload(source.as_ptr().cast(), size_of_val(source))
    }

    pub(super) fn upload_ids(&self, source: &[u32]) -> Result<()> {
        self.upload(source.as_ptr().cast(), size_of_val(source))
    }

    fn upload(&self, pointer: *const std::ffi::c_void, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            return Err(Error::invalid("CUDA upload exceeds allocation"));
        }
        // SAFETY: only typed live slices call this function; the synchronous
        // copy completes before their host lifetime ends.
        self.owner.context.api.check(
            unsafe { (self.owner.context.api.upload)(self.pointer(), pointer, bytes) },
            "upload CUDA buffer",
        )?;
        #[cfg(feature = "cuda-timing")]
        crate::cuda_timing::upload(bytes);
        Ok(())
    }

    pub(super) fn download_f32(&self, destination: &mut [f32]) -> Result<()> {
        self.download(destination.as_mut_ptr().cast(), size_of_val(destination))
    }

    pub(super) fn download_ids(&self, destination: &mut [u32]) -> Result<()> {
        self.download(destination.as_mut_ptr().cast(), size_of_val(destination))
    }

    fn download(&self, destination: *mut std::ffi::c_void, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            return Err(Error::invalid("CUDA download exceeds allocation"));
        }
        // SAFETY: CUDA writes within a live mutable slice and synchronizes
        // prior launches before the host observes its contents.
        self.owner.context.api.check(
            unsafe { (self.owner.context.api.download)(destination, self.pointer(), bytes) },
            "download CUDA logits",
        )?;
        #[cfg(feature = "cuda-timing")]
        crate::cuda_timing::download(bytes);
        Ok(())
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            // SAFETY: owned pointer; free waits for pending uses of it.
            let status = unsafe { (self.context.api.free)(self.pointer) };
            if status == 0 {
                self.context.account_free(self.bytes);
            }
        }
    }
}
