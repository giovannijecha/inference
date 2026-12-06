//! Temporary current-thread affinity, restored after each caller-side dispatch.

use crate::{Error, Result};

#[cfg(windows)]
mod native {
    use std::ffi::c_void;

    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
    }

    pub(super) type Saved = usize;

    pub(super) fn set(cpu: usize) -> Option<Saved> {
        let shift = u32::try_from(cpu).ok()?;
        let mask = 1_usize.checked_shl(shift)?;
        // SAFETY: pseudo-handle names the current thread; zero means failure.
        let previous = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
        (previous != 0).then_some(previous)
    }

    pub(super) fn restore(saved: Saved) {
        // SAFETY: saved is a mask returned for this same thread by the OS.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), saved) };
    }
}

#[cfg(target_os = "linux")]
mod native {
    const BYTES: usize = 128;
    pub(super) type Saved = [u8; BYTES];

    unsafe extern "C" {
        fn pthread_self() -> usize;
        fn pthread_getaffinity_np(thread: usize, size: usize, mask: *mut u8) -> i32;
        fn pthread_setaffinity_np(thread: usize, size: usize, mask: *const u8) -> i32;
    }

    pub(super) fn set(cpu: usize) -> Option<Saved> {
        if cpu >= BYTES * 8 {
            return None;
        }
        let mut previous = [0_u8; BYTES];
        let thread = unsafe { pthread_self() };
        if unsafe { pthread_getaffinity_np(thread, BYTES, previous.as_mut_ptr()) } != 0 {
            return None;
        }
        let mut selected = [0_u8; BYTES];
        selected[cpu / 8] = 1 << (cpu % 8);
        (unsafe { pthread_setaffinity_np(thread, BYTES, selected.as_ptr()) } == 0)
            .then_some(previous)
    }

    pub(super) fn restore(saved: Saved) {
        // SAFETY: saved came from the same thread's original OS affinity mask.
        unsafe { pthread_setaffinity_np(pthread_self(), BYTES, saved.as_ptr()) };
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod native {
    pub(super) type Saved = ();
    pub(super) fn set(_cpu: usize) -> Option<Saved> {
        None
    }
    pub(super) fn restore(_saved: Saved) {}
}

pub(super) struct Guard(Option<native::Saved>);

impl Guard {
    pub(super) fn pin(cpu: Option<usize>) -> Result<Self> {
        let saved = cpu
            .map(|cpu| {
                native::set(cpu).ok_or_else(|| {
                    Error::invalid(format!("CPU affinity {cpu} is unavailable to this thread"))
                })
            })
            .transpose()?;
        Ok(Self(saved))
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(saved) = self.0.take() {
            native::restore(saved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Guard;

    #[test]
    fn oversized_logical_cpu_index_is_rejected() {
        assert!(Guard::pin(Some(usize::MAX)).is_err());
    }
}
