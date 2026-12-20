//! Owned native device storage. No host dereference of GPU pointers.

use std::{mem::size_of_val, sync::Arc};

use super::{
    accounting::{Credit, finalize_buffer_init_retaining},
    context::Context,
};
use crate::{Error, Result};

struct Allocation {
    context: Arc<Context>,
    pointer: u64,
    bytes: usize,
    consumed: bool,
}

pub(crate) struct Buffer {
    owner: Arc<Allocation>,
    offset: usize,
    bytes: usize,
    balanced_norm_target: bool,
}

#[cfg(test)]
std::thread_local! {
    static FAIL_ALLOC_COUNTDOWN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn fail_alloc_after_for_test(countdown: Option<usize>) {
    FAIL_ALLOC_COUNTDOWN.set(countdown);
}

#[cfg(test)]
fn check_injected_alloc_failure() -> Result<()> {
    if let Some(n) = FAIL_ALLOC_COUNTDOWN.get() {
        if n == 0 {
            FAIL_ALLOC_COUNTDOWN.set(None);
            return Err(Error::device("injected CUDA driver allocation failure"));
        }
        FAIL_ALLOC_COUNTDOWN.set(Some(n - 1));
    }
    Ok(())
}

impl Allocation {
    fn free_device(&self) -> bool {
        if let Ok(_guard) = self.context.enter() {
            // SAFETY: owned pointer; free waits for pending uses of it.
            let status = unsafe { (self.context.api.free)(self.pointer) };
            return status == 0;
        }
        false
    }
}

impl Buffer {
    /// Requires a current context. Reserves budget before `cuMemAlloc`.
    pub(in crate::cuda) fn new(context: &Arc<Context>, bytes: usize, zero: bool) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::invalid("empty CUDA allocation"));
        }
        let credit = context.reserve(bytes)?;
        Self::new_with_credit(context, bytes, zero, credit)
    }

    /// Allocates using an already-reserved `Credit`, returning `Some(credit)` on
    /// confirmed failure so callers can preserve promised headroom without an
    /// uncharged gap. Foreign credits are dropped on their original owner.
    pub(in crate::cuda) fn try_new_with_credit(
        context: &Arc<Context>,
        bytes: usize,
        zero: bool,
        credit: Credit,
    ) -> std::result::Result<Self, (Error, Option<Credit>)> {
        if !credit.belongs_to(context.accounting()) {
            return Err((
                Error::invalid("CUDA credit belongs to a different context"),
                None,
            ));
        }
        if bytes == 0 || credit.bytes() != bytes {
            return Err((
                Error::invalid("CUDA allocation credit mismatch"),
                Some(credit),
            ));
        }
        #[cfg(test)]
        if let Err(err) = check_injected_alloc_failure() {
            return Err((err, Some(credit)));
        }
        let mut pointer = 0;
        // SAFETY: a live current CUDA context and valid pointer output.
        if let Err(err) = context.api.check(
            unsafe { (context.api.alloc)(&mut pointer, bytes) },
            "allocate CUDA memory",
        ) {
            return Err((err, Some(credit)));
        }
        finalize_buffer_init_retaining(
            credit,
            zero,
            || {
                // SAFETY: newly allocated device buffer of `bytes` in current context.
                context.api.check(
                    unsafe { (context.api.zero)(pointer, 0, bytes) },
                    "zero CUDA memory",
                )
            },
            || {
                // SAFETY: freeing freshly allocated pointer after zero-init failure.
                unsafe { (context.api.free)(pointer) == 0 }
            },
        )?;
        Ok(Self {
            owner: Arc::new(Allocation {
                context: Arc::clone(context),
                pointer,
                bytes,
                consumed: false,
            }),
            offset: 0,
            bytes,
            balanced_norm_target: false,
        })
    }

    /// Allocates using an already-reserved `Credit`, committing only after both
    /// `cuMemAlloc` and optional zero-initialization succeed.
    pub(in crate::cuda) fn new_with_credit(
        context: &Arc<Context>,
        bytes: usize,
        zero: bool,
        credit: Credit,
    ) -> Result<Self> {
        Self::try_new_with_credit(context, bytes, zero, credit).map_err(|(err, _)| err)
    }

    /// Frees a solely-owned allocation and atomically converts its bytes into a
    /// `Credit` without releasing headroom to competing threads. Disarms `Drop`
    /// before freeing so `alloc.context: Arc<Context>` still drops normally.
    pub(crate) fn into_credit(self) -> Option<Credit> {
        let mut alloc = Arc::try_unwrap(self.owner).ok()?;
        consume_allocation(
            &mut alloc,
            |a| a.consumed = true,
            Allocation::free_device,
            |a| a.context.reclaim_allocated_to_credit(a.bytes),
        )
    }

    pub(crate) fn pointer(&self) -> u64 {
        self.owner.pointer + self.offset as u64
    }

    pub(in crate::cuda) fn len(&self) -> usize {
        self.bytes / 4
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    #[cfg(test)]
    pub(crate) fn owner_id(&self) -> usize {
        Arc::as_ptr(&self.owner) as usize
    }

    /// A bounded byte sub-view of this buffer (zero-copy, exact byte length).
    pub(crate) fn slice_bytes_aligned(
        &self,
        byte_off: usize,
        bytes: usize,
        align: usize,
    ) -> Result<Self> {
        if bytes == 0
            || align == 0
            || !align.is_power_of_two()
            || !byte_off.is_multiple_of(align)
            || !self.pointer().is_multiple_of(align as u64)
        {
            return Err(Error::invalid("CUDA buffer byte slice unaligned or empty"));
        }
        let end = byte_off
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("CUDA buffer byte slice overflow"))?;
        if end > self.bytes {
            return Err(Error::invalid("CUDA buffer byte slice out of bounds"));
        }
        let abs_off = self
            .offset
            .checked_add(byte_off)
            .ok_or_else(|| Error::invalid("CUDA buffer byte offset overflow"))?;
        let abs_off_u64 = u64::try_from(abs_off)
            .map_err(|_| Error::invalid("CUDA buffer byte offset exceeds u64"))?;
        if self.owner.pointer.checked_add(abs_off_u64).is_none() {
            return Err(Error::invalid("CUDA buffer device pointer overflow"));
        }
        Ok(Self {
            owner: Arc::clone(&self.owner),
            offset: abs_off,
            bytes,
            balanced_norm_target: false,
        })
    }

    /// A bounded F32/u32 sub-view of this buffer (zero-copy).
    pub(crate) fn slice_words(&self, offset: usize, len: usize) -> Result<Self> {
        if len == 0 || offset > self.len() || len > self.len() - offset {
            return Err(Error::invalid("CUDA buffer slice out of bounds"));
        }
        Ok(Self {
            owner: Arc::clone(&self.owner),
            offset: self.offset + offset * 4,
            bytes: len * 4,
            balanced_norm_target: false,
        })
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
            balanced_norm_target: false,
        })
    }

    pub(in crate::cuda) fn for_balanced_norm(mut self, enabled: bool) -> Self {
        self.balanced_norm_target = enabled;
        self
    }

    pub(in crate::cuda) fn balanced_norm_target(&self) -> bool {
        self.balanced_norm_target
    }

    pub(crate) fn clear(&self) -> Result<()> {
        // SAFETY: this is an owned allocation of exactly self.bytes bytes.
        self.owner.context.api.check(
            unsafe { (self.owner.context.api.zero)(self.pointer(), 0, self.bytes) },
            "zero CUDA memory",
        )
    }

    pub(crate) fn copy_from(&self, src: &Self) -> Result<()> {
        if src.bytes != self.bytes {
            return Err(Error::invalid("CUDA D2D copy size mismatch"));
        }
        self.copy_range_from(0, src, 0, self.bytes)
    }

    pub(crate) fn copy_range_from(
        &self,
        dst_byte_off: usize,
        src: &Self,
        src_byte_off: usize,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst_byte_off
            .checked_add(bytes)
            .is_none_or(|e| e > self.bytes)
            || src_byte_off
                .checked_add(bytes)
                .is_none_or(|e| e > src.bytes)
        {
            return Err(Error::invalid("CUDA D2D copy range out of bounds"));
        }
        // SAFETY: both sub-ranges lie strictly within live device allocations, and
        // `context.stream()` routes into the active CUDA Graph capture stream when capturing.
        self.owner.context.api.check(
            unsafe {
                (self.owner.context.api.copy_dto_d_async)(
                    self.pointer() + dst_byte_off as u64,
                    src.pointer() + src_byte_off as u64,
                    bytes,
                    self.owner.context.stream(),
                )
            },
            "copy CUDA buffer range",
        )
    }

    pub(crate) fn upload_bytes(&self, source: &[u8]) -> Result<()> {
        self.upload(source.as_ptr().cast(), source.len())
    }

    pub(crate) fn upload_bytes_at(&self, byte_off: usize, source: &[u8]) -> Result<()> {
        if source.is_empty() {
            return Ok(());
        }
        if byte_off
            .checked_add(source.len())
            .is_none_or(|e| e > self.bytes)
        {
            return Err(Error::invalid("CUDA offset upload exceeds allocation"));
        }
        // SAFETY: source is a live slice and `[byte_off..byte_off+len]` lies within `self`.
        self.owner.context.api.check(
            unsafe {
                (self.owner.context.api.upload)(
                    self.pointer() + byte_off as u64,
                    source.as_ptr().cast(),
                    source.len(),
                )
            },
            "upload CUDA buffer range",
        )?;
        #[cfg(feature = "cuda-timing")]
        crate::cuda_timing::upload(source.len());
        Ok(())
    }

    pub(crate) fn download_bytes_at(&self, byte_off: usize, destination: &mut [u8]) -> Result<()> {
        if destination.is_empty() {
            return Ok(());
        }
        if byte_off
            .checked_add(destination.len())
            .is_none_or(|e| e > self.bytes)
        {
            return Err(Error::invalid("CUDA offset download exceeds allocation"));
        }
        // SAFETY: destination is a live mutable slice and range lies within `self`.
        self.owner.context.api.check(
            unsafe {
                (self.owner.context.api.download)(
                    destination.as_mut_ptr().cast(),
                    self.pointer() + byte_off as u64,
                    destination.len(),
                )
            },
            "download CUDA buffer range",
        )?;
        #[cfg(feature = "cuda-timing")]
        crate::cuda_timing::download(destination.len());
        Ok(())
    }

    /// Streams the first `total_bytes` of this GPU buffer to `writer` using `bounce`.
    pub(crate) fn stream_to_writer(
        &self,
        total_bytes: usize,
        writer: &mut crate::runtime::kv::disk_cache_io::BulkExtentWriter<'_>,
        bounce: &mut [u8],
    ) -> Result<()> {
        if total_bytes > self.bytes || bounce.is_empty() {
            return Err(Error::invalid("CUDA stream_to_writer out of bounds"));
        }
        let mut off = 0usize;
        while off < total_bytes {
            let take = (total_bytes - off).min(bounce.len());
            self.download_bytes_at(off, &mut bounce[..take])?;
            writer.write_bytes(&bounce[..take])?;
            off += take;
        }
        Ok(())
    }

    /// Streams `prefix_bytes` from a verified SSD cache slice into byte offset 0 of `self`.
    pub(crate) fn stream_from_reader(
        &self,
        slice: &crate::runtime::kv::disk_cache_format::KvSliceEntry,
        prefix_bytes: u64,
        reader: &mut crate::runtime::kv::disk_cache_io::VerifiedExtentReader<'_>,
    ) -> Result<bool> {
        if prefix_bytes as usize > self.bytes {
            return Ok(false);
        }
        let mut off = 0usize;
        reader.read_slice_verified(slice, prefix_bytes, |chunk| {
            self.upload_bytes_at(off, chunk)?;
            off += chunk.len();
            Ok(())
        })
    }

    pub(crate) fn upload_f32(&self, source: &[f32]) -> Result<()> {
        self.upload(source.as_ptr().cast(), size_of_val(source))
    }

    pub(crate) fn upload_ids(&self, source: &[u32]) -> Result<()> {
        self.upload(source.as_ptr().cast(), size_of_val(source))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn upload_ptrs(&self, source: &[u64]) -> Result<()> {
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

    pub(in crate::cuda) fn download_f32(&self, destination: &mut [f32]) -> Result<()> {
        self.download(destination.as_mut_ptr().cast(), size_of_val(destination))
    }

    pub(crate) fn download_ids(&self, destination: &mut [u32]) -> Result<()> {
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
        if !self.consumed && self.free_device() {
            self.context.account_free(self.bytes);
        }
    }
}

fn consume_allocation<T, C>(
    item: &mut T,
    disarm: impl FnOnce(&mut T),
    free_op: impl FnOnce(&T) -> bool,
    reclaim_op: impl FnOnce(&T) -> C,
) -> Option<C> {
    disarm(item);
    if free_op(item) {
        Some(reclaim_op(item))
    } else {
        None
    }
}

#[cfg(test)]
#[path = "buffer_tests.rs"]
mod tests;
