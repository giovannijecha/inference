//! Dedicated non-blocking CUDA transfer stream, events, and multi-slot pinned
//! host staging ring for overlapped asynchronous expert H2D/D2H transfers.

use std::{ffi::c_void, ptr, sync::Arc};

use crate::{Error, Result, cuda::device::context::Context};

const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DISABLE_TIMING: u32 = 2;

/// Number of pinned H2D staging slots in the transfer ring.
pub(super) const H2D_RING_SLOTS: usize = 16;

pub(in crate::cuda) struct PinnedBuffer {
    context: Arc<Context>,
    ptr: *mut u8,
    cap: usize,
}

// SAFETY: `PinnedBuffer` is owned exclusively inside its parent cache/staging struct.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    pub(in crate::cuda) fn new(context: &Arc<Context>, cap: usize) -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: current context is active; allocates page-locked host memory.
        context.api.check(
            unsafe { (context.api.host_alloc)(&mut raw, cap, 0) },
            "allocate CUDA pinned expert staging",
        )?;
        Ok(Self {
            context: Arc::clone(context),
            ptr: raw.cast(),
            cap,
        })
    }

    pub(in crate::cuda) fn as_slice(&self, offset: usize, len: usize) -> &[u8] {
        debug_assert!(offset + len <= self.cap);
        // SAFETY: `self.ptr` is valid for `self.cap` bytes; caller synchronized slot event.
        unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len) }
    }

    pub(in crate::cuda) fn as_mut_slice(&mut self, offset: usize, len: usize) -> &mut [u8] {
        debug_assert!(offset + len <= self.cap);
        // SAFETY: exclusive `&mut self`, `offset + len <= self.cap`, caller synchronized slot event.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(offset), len) }
    }

    pub(in crate::cuda) fn ptr_at(&self, offset: usize) -> *const c_void {
        debug_assert!(offset < self.cap);
        // SAFETY: `offset < self.cap`.
        unsafe { self.ptr.add(offset).cast() }
    }

    pub(in crate::cuda) fn mut_ptr_at(&mut self, offset: usize) -> *mut c_void {
        debug_assert!(offset < self.cap);
        // SAFETY: exclusive `&mut self` and `offset < self.cap`.
        unsafe { self.ptr.add(offset).cast() }
    }
}

/// Host-RAM expert storage: CUDA page-locked (pinned) when available for zero-copy
/// PCIe DMA, falling back cleanly to pageable `Vec<u8>` if pinning fails.
pub(super) enum HostRamPool {
    Empty,
    Pinned(PinnedBuffer),
    Pageable(Vec<u8>),
}

impl HostRamPool {
    pub(super) fn allocate(context: &Arc<Context>, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self::Empty);
        }
        if let Ok(pinned) = PinnedBuffer::new(context, bytes) {
            return Ok(Self::Pinned(pinned));
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(bytes)
            .map_err(|_| Error::invalid("could not allocate disjoint host RAM expert pool"))?;
        buf.resize(bytes, 0_u8);
        Ok(Self::Pageable(buf))
    }

    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    pub(super) fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned(_))
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Pinned(p) => p.as_slice(0, p.cap),
            Self::Pageable(v) => v.as_slice(),
        }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Empty => &mut [],
            Self::Pinned(p) => {
                let cap = p.cap;
                p.as_mut_slice(0, cap)
            }
            Self::Pageable(v) => v.as_mut_slice(),
        }
    }

    pub(super) fn pinned_ptr_at(&self, offset: usize) -> Option<*const c_void> {
        match self {
            Self::Pinned(p) => Some(p.ptr_at(offset)),
            _ => None,
        }
    }

    pub(super) fn pinned_mut_ptr_at(&mut self, offset: usize) -> Option<*mut c_void> {
        match self {
            Self::Pinned(p) => Some(p.mut_ptr_at(offset)),
            _ => None,
        }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            // SAFETY: allocated by `cuMemHostAlloc` on this context.
            unsafe { (self.context.api.host_free)(self.ptr.cast()) };
        }
    }
}

pub(super) struct TransferEngine {
    context: Arc<Context>,
    stream: *mut c_void,
    compute_done: *mut c_void,
    transfer_done: *mut c_void,
    slot_stride: usize,
    h2d: PinnedBuffer,
    slot_events: [*mut c_void; H2D_RING_SLOTS],
    slot_armed: [bool; H2D_RING_SLOTS],
    ring_cursor: usize,
    slab_transfer_done: [*mut c_void; 2],
    slab_compute_done: [*mut c_void; 2],
    d2h: Option<PinnedBuffer>,
}

// SAFETY: `TransferEngine` is owned exclusively by `DisjointExpertCache` (no shared mutation).
unsafe impl Send for TransferEngine {}

fn create_event(context: &Context, label: &str) -> Result<*mut c_void> {
    let mut ev: *mut c_void = ptr::null_mut();
    context.api.check(
        unsafe { (context.api.event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) },
        label,
    )?;
    Ok(ev)
}

impl TransferEngine {
    pub(super) fn new(
        context: &Arc<Context>,
        max_slot_bytes: usize,
        need_d2h: bool,
    ) -> Result<Self> {
        let slot_stride = max_slot_bytes.max(4096).next_multiple_of(256);
        let mut stream: *mut c_void = ptr::null_mut();
        // SAFETY: active CUDA context; creates non-blocking transfer stream and sync events.
        context.api.check(
            unsafe { (context.api.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "create expert transfer stream",
        )?;

        let mut created_events: Vec<*mut c_void> = Vec::with_capacity(H2D_RING_SLOTS + 6);
        let mut make_ev = |label: &str| -> Result<*mut c_void> {
            match create_event(context, label) {
                Ok(ev) => {
                    created_events.push(ev);
                    Ok(ev)
                }
                Err(e) => {
                    for &old in &created_events {
                        unsafe { (context.api.event_destroy)(old) };
                    }
                    unsafe { (context.api.stream_destroy)(stream) };
                    Err(e)
                }
            }
        };

        let compute_done = make_ev("create expert compute event")?;
        let transfer_done = make_ev("create expert transfer event")?;
        let mut slot_events = [ptr::null_mut(); H2D_RING_SLOTS];
        for ev in &mut slot_events {
            *ev = make_ev("create expert ring slot event")?;
        }
        let slab_transfer_done = [
            make_ev("create slab 0 transfer event")?,
            make_ev("create slab 1 transfer event")?,
        ];
        let slab_compute_done = [
            make_ev("create slab 0 compute event")?,
            make_ev("create slab 1 compute event")?,
        ];

        let cleanup_all = |events: &[*mut c_void]| {
            for &ev in events {
                unsafe { (context.api.event_destroy)(ev) };
            }
            unsafe { (context.api.stream_destroy)(stream) };
        };

        let h2d = match PinnedBuffer::new(context, slot_stride * H2D_RING_SLOTS) {
            Ok(b) => b,
            Err(e) => {
                cleanup_all(&created_events);
                return Err(e);
            }
        };
        let d2h = if need_d2h {
            match PinnedBuffer::new(context, slot_stride) {
                Ok(b) => Some(b),
                Err(e) => {
                    drop(h2d);
                    cleanup_all(&created_events);
                    return Err(e);
                }
            }
        } else {
            None
        };

        Ok(Self {
            context: Arc::clone(context),
            stream,
            compute_done,
            transfer_done,
            slot_stride,
            h2d,
            slot_events,
            slot_armed: [false; H2D_RING_SLOTS],
            ring_cursor: 0,
            slab_transfer_done,
            slab_compute_done,
            d2h,
        })
    }

    /// Acquires the next pinned H2D ring slot, waiting only if that slot's prior
    /// asynchronous DMA has not yet completed.
    pub(super) fn acquire_h2d_slot(&mut self, bytes: usize) -> Result<(usize, &mut [u8])> {
        let slot = self.ring_cursor % H2D_RING_SLOTS;
        self.ring_cursor = self.ring_cursor.wrapping_add(1);
        if self.slot_armed[slot] {
            self.context.api.check(
                unsafe { (self.context.api.event_wait)(self.slot_events[slot]) },
                "wait on pinned H2D ring slot event",
            )?;
            self.slot_armed[slot] = false;
        }
        let off = slot * self.slot_stride;
        Ok((slot, self.h2d.as_mut_slice(off, bytes)))
    }

    /// Acquires `count` (`<= H2D_RING_SLOTS`) disjoint pinned H2D ring slices at once
    /// so multiple CPU threads can fill them in parallel before async DMA submission.
    pub(super) fn acquire_h2d_batch(
        &mut self,
        count: usize,
        bytes: usize,
    ) -> Result<([usize; H2D_RING_SLOTS], Vec<&mut [u8]>)> {
        debug_assert!(count <= H2D_RING_SLOTS && bytes <= self.slot_stride);
        let mut slots = [0_usize; H2D_RING_SLOTS];
        for slot_out in slots.iter_mut().take(count) {
            let slot = self.ring_cursor % H2D_RING_SLOTS;
            self.ring_cursor = self.ring_cursor.wrapping_add(1);
            if self.slot_armed[slot] {
                self.context.api.check(
                    unsafe { (self.context.api.event_wait)(self.slot_events[slot]) },
                    "wait on pinned H2D ring slot event",
                )?;
                self.slot_armed[slot] = false;
            }
            *slot_out = slot;
        }
        let base_ptr = self.h2d.ptr;
        let stride = self.slot_stride;
        let mut slices = Vec::with_capacity(count);
        for &slot in slots.iter().take(count) {
            // SAFETY: all `count <= H2D_RING_SLOTS` ring slots are distinct because
            // `ring_cursor` advances monotonically mod `H2D_RING_SLOTS`, each slot's
            // prior DMA event has completed, and `self` is borrowed exclusively.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(base_ptr.add(slot * stride), bytes) };
            slices.push(slice);
        }
        Ok((slots, slices))
    }

    /// Submits a zero-copy async H2D copy directly from a pinned host pointer.
    pub(super) fn submit_h2d_direct(
        &self,
        src_pinned: *const c_void,
        dst_gpu: u64,
        bytes: usize,
    ) -> Result<()> {
        unsafe {
            self.context.api.check(
                (self.context.api.upload_async)(dst_gpu, src_pinned, bytes, self.stream),
                "direct pinned async H2D expert transfer",
            )
        }
    }

    /// Submits a zero-copy async D2H copy directly into a pinned host pointer.
    pub(super) fn submit_d2h_direct(
        &self,
        dst_pinned: *mut c_void,
        src_gpu: u64,
        bytes: usize,
    ) -> Result<()> {
        unsafe {
            self.context.api.check(
                (self.context.api.download_async)(dst_pinned, src_gpu, bytes, self.stream),
                "direct pinned async D2H expert transfer",
            )
        }
    }

    /// Submits an async H2D copy from ring `slot` to `dst_gpu` and arms its completion event.
    pub(super) fn submit_h2d_slot(
        &mut self,
        slot: usize,
        dst_gpu: u64,
        bytes: usize,
    ) -> Result<()> {
        let src = self.h2d.ptr_at(slot * self.slot_stride);
        unsafe {
            self.context.api.check(
                (self.context.api.upload_async)(dst_gpu, src, bytes, self.stream),
                "async H2D expert transfer",
            )?;
            self.context.api.check(
                (self.context.api.event_record)(self.slot_events[slot], self.stream),
                "record H2D ring slot event",
            )?;
        }
        self.slot_armed[slot] = true;
        Ok(())
    }

    pub(super) fn wait_compute_before_transfer(&self) -> Result<()> {
        unsafe {
            self.context.api.check(
                (self.context.api.event_record)(self.compute_done, ptr::null_mut()),
                "record compute event before expert swap",
            )?;
            self.context.api.check(
                (self.context.api.stream_wait_event)(self.stream, self.compute_done, 0),
                "transfer stream wait on compute",
            )
        }
    }

    pub(super) fn wait_transfer_on_compute(&self) -> Result<()> {
        unsafe {
            self.context.api.check(
                (self.context.api.event_record)(self.transfer_done, self.stream),
                "record expert transfer event",
            )?;
            self.context.api.check(
                (self.context.api.stream_wait_event)(ptr::null_mut(), self.transfer_done, 0),
                "compute stream wait on expert transfer",
            )
        }
    }

    pub(super) fn transfer_wait_slab_compute(&self, slab: usize) -> Result<()> {
        self.context.api.check(
            unsafe {
                (self.context.api.stream_wait_event)(self.stream, self.slab_compute_done[slab], 0)
            },
            "transfer stream wait on slab compute",
        )
    }

    pub(super) fn record_slab_transfer_done(&self, slab: usize) -> Result<()> {
        self.context.api.check(
            unsafe { (self.context.api.event_record)(self.slab_transfer_done[slab], self.stream) },
            "record slab transfer done",
        )
    }

    pub(super) fn compute_wait_slab_transfer(&self, slab: usize) -> Result<()> {
        self.context.api.check(
            unsafe {
                (self.context.api.stream_wait_event)(
                    ptr::null_mut(),
                    self.slab_transfer_done[slab],
                    0,
                )
            },
            "compute stream wait on slab transfer",
        )
    }

    pub(super) fn record_slab_compute_done(&self, slab: usize) -> Result<()> {
        self.context.api.check(
            unsafe {
                (self.context.api.event_record)(self.slab_compute_done[slab], ptr::null_mut())
            },
            "record slab compute done",
        )
    }

    pub(super) fn wait_slab_compute_host(&self, slab: usize) -> Result<()> {
        self.context.api.check(
            unsafe { (self.context.api.event_wait)(self.slab_compute_done[slab]) },
            "host wait on slab compute done",
        )
    }

    pub(super) fn sync_transfer(&mut self) -> Result<()> {
        self.context.api.check(
            unsafe { (self.context.api.stream_sync)(self.stream) },
            "sync expert transfer stream",
        )?;
        self.slot_armed.fill(false);
        Ok(())
    }

    pub(super) fn copy_d2h_async(&self, src_gpu: u64, bytes: usize) -> Result<()> {
        let d2h = self
            .d2h
            .as_ref()
            .expect("D2H staging buffer required for disjoint RAM swap");
        debug_assert!(bytes <= d2h.cap);
        self.context.api.check(
            unsafe {
                (self.context.api.download_async)(d2h.ptr.cast(), src_gpu, bytes, self.stream)
            },
            "async D2H expert eviction",
        )
    }

    pub(super) fn d2h_slice(&self, bytes: usize) -> &[u8] {
        self.d2h
            .as_ref()
            .expect("D2H staging buffer required for disjoint RAM swap")
            .as_slice(0, bytes)
    }
}

impl Drop for TransferEngine {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            unsafe {
                (self.context.api.stream_sync)(self.stream);
                for &ev in &self.slab_compute_done {
                    (self.context.api.event_destroy)(ev);
                }
                for &ev in &self.slab_transfer_done {
                    (self.context.api.event_destroy)(ev);
                }
                for &ev in &self.slot_events {
                    (self.context.api.event_destroy)(ev);
                }
                (self.context.api.event_destroy)(self.transfer_done);
                (self.context.api.event_destroy)(self.compute_done);
                (self.context.api.stream_destroy)(self.stream);
            }
        }
    }
}
