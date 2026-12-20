//! Double-buffered pinned host staging ring and dedicated CUDA upload stream.

use std::{
    cell::UnsafeCell,
    ffi::c_void,
    ptr,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

use super::{buffer::Buffer, context::Context};
use crate::{Error, Result, ops::WeightType};

pub(super) const WEIGHT_BATCH_BYTES: usize = 128 << 20;
pub(super) const STAGING_BYTES: usize = 32 << 20;
const PARALLEL_COPY_MIN_BYTES: usize = 256 << 10;
const MAX_COPY_THREADS: usize = 8;
const MATRIX_ALIGNMENT: usize = 256;
const SRC_ALIGNMENT: usize = 16;
const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DISABLE_TIMING: u32 = 2;

pub(super) struct PendingMatrix {
    pub(super) src_offset: usize,
    pub(super) src_bytes: usize,
    pub(super) packed_bytes: usize,
    pub(super) dst_offset: usize,
    pub(super) kind: WeightType,
    pub(super) q4_panels: bool,
    pub(super) q6_panels: bool,
    pub(super) columns: u32,
    pub(super) rows: u32,
    pub(super) destination: Arc<OnceLock<Buffer>>,
}

pub(super) struct PinnedSlot {
    context: Arc<Context>,
    pub(super) host_ptr: *mut u8,
    cap: usize,
    raw_gpu: Option<Buffer>,
    ready: *mut c_void,
    in_flight: bool,
}

// SAFETY: PinnedSlot is only accessed while holding `Cuda::pending_weights`.
unsafe impl Send for PinnedSlot {}

impl PinnedSlot {
    fn new(context: &Arc<Context>, cap: usize) -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: current context is active; driver allocates page-locked host memory.
        context.api.check(
            unsafe { (context.api.host_alloc)(&mut ptr, cap, 0) },
            "allocate CUDA pinned staging",
        )?;
        let mut ready: *mut c_void = ptr::null_mut();
        // SAFETY: current context is active; creates timing-disabled sync event.
        if let Err(err) = context.api.check(
            unsafe { (context.api.event_create)(&mut ready, CU_EVENT_DISABLE_TIMING) },
            "create CUDA staging event",
        ) {
            unsafe { (context.api.host_free)(ptr) };
            return Err(err);
        }
        Ok(Self {
            context: Arc::clone(context),
            host_ptr: ptr.cast(),
            cap,
            raw_gpu: None,
            ready,
            in_flight: false,
        })
    }

    pub(super) fn wait(&mut self) -> Result<()> {
        if self.in_flight {
            // SAFETY: event was recorded on our upload stream.
            self.context.api.check(
                unsafe { (self.context.api.event_wait)(self.ready) },
                "wait CUDA staging event",
            )?;
            self.in_flight = false;
        }
        Ok(())
    }

    pub(super) fn ensure_raw_gpu(&mut self, bytes: usize) -> Result<&Buffer> {
        let need = bytes.max(STAGING_BYTES);
        let realloc = self
            .raw_gpu
            .as_ref()
            .is_none_or(|buf| buf.len() * 4 < bytes);
        if realloc {
            self.raw_gpu = Some(Buffer::new(&self.context, need, false)?);
        }
        Ok(self.raw_gpu.as_ref().expect("raw staging buffer"))
    }
}

impl Drop for PinnedSlot {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            if self.in_flight {
                unsafe { (self.context.api.event_wait)(self.ready) };
            }
            self.raw_gpu = None;
            unsafe {
                (self.context.api.event_destroy)(self.ready);
                (self.context.api.host_free)(self.host_ptr.cast());
            }
        }
    }
}

pub(in crate::cuda) struct WeightBatch {
    context: Arc<Context>,
    pub(super) stream: *mut c_void,
    pub(super) slots: [PinnedSlot; 2],
    pub(super) cur: usize,
    pub(super) matrices: Vec<PendingMatrix>,
    pub(super) src_used: usize,
    pub(super) dst_bytes: usize,
    copier: CopyPool,
}

// SAFETY: WeightBatch is only accessed while holding `Cuda::pending_weights`.
unsafe impl Send for WeightBatch {}

impl WeightBatch {
    pub(super) fn new(context: &Arc<Context>) -> Result<Self> {
        let _guard = context.enter()?;
        let mut stream: *mut c_void = ptr::null_mut();
        // SAFETY: current context is active; creates non-blocking upload stream.
        context.api.check(
            unsafe { (context.api.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "create CUDA upload stream",
        )?;
        let s0 = match PinnedSlot::new(context, STAGING_BYTES) {
            Ok(s) => s,
            Err(e) => {
                unsafe { (context.api.stream_destroy)(stream) };
                return Err(e);
            }
        };
        let s1 = match PinnedSlot::new(context, STAGING_BYTES) {
            Ok(s) => s,
            Err(e) => {
                drop(s0);
                unsafe { (context.api.stream_destroy)(stream) };
                return Err(e);
            }
        };
        Ok(Self {
            context: Arc::clone(context),
            stream,
            slots: [s0, s1],
            cur: 0,
            matrices: Vec::new(),
            src_used: 0,
            dst_bytes: 0,
            copier: CopyPool::new(),
        })
    }

    pub(super) fn next_dst_offset_and_end(
        current: usize,
        packed_bytes: usize,
    ) -> Result<(usize, usize)> {
        let offset = current
            .checked_add(MATRIX_ALIGNMENT - 1)
            .map(|bytes| bytes & !(MATRIX_ALIGNMENT - 1))
            .ok_or_else(|| Error::invalid("CUDA weight arena offset overflow"))?;
        let end = offset
            .checked_add(packed_bytes)
            .ok_or_else(|| Error::invalid("CUDA weight arena size overflow"))?;
        Ok((offset, end))
    }

    pub(super) fn next_src_offset(current: usize) -> usize {
        (current + (SRC_ALIGNMENT - 1)) & !(SRC_ALIGNMENT - 1)
    }

    pub(super) fn copy_into_current(
        &mut self,
        bytes: &[u8],
        validate_kind: Option<WeightType>,
    ) -> Result<usize> {
        let off = Self::next_src_offset(self.src_used);
        debug_assert!(off + bytes.len() <= self.slots[self.cur].cap);
        let dst = unsafe { self.slots[self.cur].host_ptr.add(off) };
        // SAFETY: `off + bytes.len() <= slot.cap` and slot is not in flight.
        unsafe {
            self.copier.validate_and_copy(bytes, dst, validate_kind)?;
        }
        self.src_used = off + bytes.len();
        Ok(off)
    }

    pub(super) fn record_and_advance(&mut self) -> Result<()> {
        let slot = &mut self.slots[self.cur];
        // SAFETY: event and stream belong to the active context.
        self.context.api.check(
            unsafe { (self.context.api.event_record)(slot.ready, self.stream) },
            "record CUDA staging event",
        )?;
        slot.in_flight = true;
        self.cur ^= 1;
        self.src_used = 0;
        self.dst_bytes = 0;
        self.slots[self.cur].wait()
    }

    pub(super) fn stream_chunks(
        &mut self,
        dst_ptr: u64,
        bytes: &[u8],
        validate_kind: Option<WeightType>,
    ) -> Result<()> {
        let (_, blk) = validate_kind.map_or((1, 1), WeightType::block);
        let max_chunk = (STAGING_BYTES / blk) * blk;
        let mut offset = 0;
        while offset < bytes.len() {
            let chunk_len = (bytes.len() - offset).min(max_chunk);
            self.slots[self.cur].wait()?;
            let host_ptr = self.slots[self.cur].host_ptr;
            // SAFETY: chunk_len <= STAGING_BYTES == slot.cap; slot is idle.
            unsafe {
                self.copier.validate_and_copy(
                    &bytes[offset..offset + chunk_len],
                    host_ptr,
                    validate_kind,
                )?;
                self.context.api.check(
                    (self.context.api.upload_async)(
                        dst_ptr + offset as u64,
                        host_ptr.cast(),
                        chunk_len,
                        self.stream,
                    ),
                    "async upload CUDA weight chunk",
                )?;
            }
            self.record_and_advance()?;
            offset += chunk_len;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct CopyWork {
    src: usize,
    dst: usize,
    len: usize,
    chunk: usize,
    validate: Option<WeightType>,
}

struct CopyShared {
    work: UnsafeCell<CopyWork>,
    generation: AtomicUsize,
    done: AtomicUsize,
    failed: AtomicBool,
    stop: AtomicBool,
}

// SAFETY: `work` is written only while all workers are idle before `generation`
// Release store, and read-only by workers after `generation` Acquire load.
unsafe impl Sync for CopyShared {}

struct CopyPool {
    shared: Arc<CopyShared>,
    workers: Vec<JoinHandle<()>>,
}

impl CopyPool {
    fn new() -> Self {
        let threads = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, MAX_COPY_THREADS);
        let worker_count = threads - 1;
        let shared = Arc::new(CopyShared {
            work: UnsafeCell::new(CopyWork::default()),
            generation: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(worker_count);
        for id in 1..=worker_count {
            let s = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    let mut spins = 0u32;
                    let g = loop {
                        let cur = s.generation.load(Ordering::Acquire);
                        if cur != seen {
                            break cur;
                        }
                        spins += 1;
                        if spins < 256 {
                            std::hint::spin_loop();
                        } else {
                            thread::yield_now();
                        }
                    };
                    if s.stop.load(Ordering::Acquire) {
                        return;
                    }
                    // SAFETY: published before `generation` Release store.
                    let w = unsafe { *s.work.get() };
                    run_copy_slice(w, id, &s.failed);
                    seen = g;
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, workers }
    }

    unsafe fn validate_and_copy(
        &self,
        src: &[u8],
        dst: *mut u8,
        validate_kind: Option<WeightType>,
    ) -> Result<()> {
        let worker_count = self.workers.len();
        if worker_count == 0 || src.len() < PARALLEL_COPY_MIN_BYTES {
            if let Some(kind) = validate_kind {
                kind.validate(src)?;
            }
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
            return Ok(());
        }
        let (_, blk) = validate_kind.map_or((1, 1), WeightType::block);
        // Ensure every parallel copy slice begins and ends on an exact weight-block boundary.
        let align = if blk <= 1 { 64 } else { blk };
        let chunk = src.len().div_ceil(worker_count + 1).next_multiple_of(align);
        let w = CopyWork {
            src: src.as_ptr() as usize,
            dst: dst as usize,
            len: src.len(),
            chunk,
            validate: validate_kind,
        };
        // SAFETY: all workers are idle until `generation` increments.
        unsafe { *self.shared.work.get() = w };
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.failed.store(false, Ordering::Relaxed);
        self.shared.generation.fetch_add(1, Ordering::Release);
        run_copy_slice(w, 0, &self.shared.failed);
        while self.shared.done.load(Ordering::Acquire) < worker_count {
            std::hint::spin_loop();
        }
        if self.shared.failed.load(Ordering::Acquire) {
            let kind = validate_kind.expect("failed only when validating");
            return Err(Error::invalid(format!("invalid {kind:?} weight block")));
        }
        Ok(())
    }
}

impl Drop for CopyPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.generation.fetch_add(1, Ordering::Release);
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn run_copy_slice(w: CopyWork, id: usize, failed: &AtomicBool) {
    let start = id.saturating_mul(w.chunk);
    if start >= w.len {
        return;
    }
    let end = (start + w.chunk).min(w.len);
    let len = end - start;
    // SAFETY: disjoint range within live `src` and `dst` buffers.
    unsafe {
        let part = std::slice::from_raw_parts((w.src + start) as *const u8, len);
        if let Some(kind) = w.validate
            && kind.validate(part).is_err()
        {
            failed.store(true, Ordering::Release);
            return;
        }
        ptr::copy_nonoverlapping(part.as_ptr(), (w.dst + start) as *mut u8, len);
    }
}

impl Drop for WeightBatch {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            unsafe {
                (self.context.api.stream_sync)(self.stream);
            }
            for slot in &mut self.slots {
                slot.in_flight = false;
                slot.raw_gpu = None;
            }
            unsafe {
                (self.context.api.stream_destroy)(self.stream);
            }
        }
    }
}
