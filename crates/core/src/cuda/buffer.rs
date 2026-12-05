//! Owned native device storage. No host dereference of GPU pointers.

use std::{mem::size_of_val, sync::Arc};

use super::context::Context;
use crate::{Error, Result};

pub(crate) struct Buffer {
    context: Arc<Context>,
    pointer: u64,
    bytes: usize,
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
            context: Arc::clone(context),
            pointer,
            bytes,
        };
        context.account_allocation(bytes);
        if zero {
            buffer.clear()?;
        }
        Ok(buffer)
    }

    pub(super) fn pointer(&self) -> u64 {
        self.pointer
    }

    pub(super) fn len(&self) -> usize {
        self.bytes / 4
    }

    pub(super) fn clear(&self) -> Result<()> {
        // SAFETY: this is an owned allocation of exactly self.bytes bytes.
        self.context.api.check(
            unsafe { (self.context.api.zero)(self.pointer, 0, self.bytes) },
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
        self.context.api.check(
            unsafe { (self.context.api.upload)(self.pointer, pointer, bytes) },
            "upload CUDA buffer",
        )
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
        self.context.api.check(
            unsafe { (self.context.api.download)(destination, self.pointer, bytes) },
            "download CUDA logits",
        )
    }
}

impl Drop for Buffer {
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
