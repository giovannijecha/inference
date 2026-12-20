//! Zero-lock atomic generation spin-barrier with idle condvar parking.

use super::Command;
use std::{
    cell::UnsafeCell,
    sync::{
        Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

pub(super) struct SharedPool {
    command: UnsafeCell<Command>,
    generation: AtomicU64,
    done: AtomicUsize,
    any_failed: AtomicBool,
    parked: AtomicUsize,
    park_mu: Mutex<u64>,
    park_cv: Condvar,
    worker_count: usize,
}

// SAFETY: `command` is written only by the single owner holding `Team::dispatch`
// when all workers are quiescent (`done == worker_count`), published via a
// Release store on `generation`, and read only after an Acquire load.
unsafe impl Sync for SharedPool {}

impl SharedPool {
    pub(super) fn new(worker_count: usize) -> Self {
        Self {
            command: UnsafeCell::new(Command::Stop),
            generation: AtomicU64::new(0),
            done: AtomicUsize::new(worker_count),
            any_failed: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
            worker_count,
        }
    }

    pub(super) fn publish(&self, cmd: Command) {
        self.done.store(0, Ordering::Relaxed);
        self.any_failed.store(false, Ordering::Relaxed);
        // SAFETY: caller holds `Team::dispatch` and all workers finished prior gen.
        unsafe { *self.command.get() = cmd };
        let next = self.generation.fetch_add(1, Ordering::Release) + 1;
        if self.parked.load(Ordering::SeqCst) > 0
            && let Ok(mut guard) = self.park_mu.lock()
        {
            *guard = next;
            self.park_cv.notify_all();
        }
    }

    pub(super) fn wait_workers(&self) -> bool {
        while self.done.load(Ordering::Acquire) < self.worker_count {
            std::hint::spin_loop();
        }
        self.any_failed.load(Ordering::Acquire)
    }

    pub(super) fn await_next(&self, seen: &mut u64) -> Option<Command> {
        let mut spins = 0u32;
        let mut epoch = self.generation.load(Ordering::Acquire);
        while epoch == *seen {
            if spins < 16_384 {
                std::hint::spin_loop();
                spins += 1;
                epoch = self.generation.load(Ordering::Acquire);
            } else {
                self.parked.fetch_add(1, Ordering::SeqCst);
                let Ok(mut guard) = self.park_mu.lock() else {
                    self.parked.fetch_sub(1, Ordering::SeqCst);
                    return None;
                };
                epoch = self.generation.load(Ordering::Acquire);
                while epoch == *seen {
                    let Ok(next_guard) = self.park_cv.wait(guard) else {
                        self.parked.fetch_sub(1, Ordering::SeqCst);
                        return None;
                    };
                    guard = next_guard;
                    epoch = self.generation.load(Ordering::Acquire);
                }
                drop(guard);
                self.parked.fetch_sub(1, Ordering::SeqCst);
            }
        }
        *seen = epoch;
        // SAFETY: published before Release store on `generation`.
        Some(unsafe { *self.command.get() })
    }

    pub(super) fn mark_done(&self, failed: bool) {
        if failed {
            self.any_failed.store(true, Ordering::Release);
        }
        self.done.fetch_add(1, Ordering::Release);
    }
}
