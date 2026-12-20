//! Zero-lock atomic generation spin-park worker pool for `CpuMoePool`.

use std::{
    cell::UnsafeCell,
    sync::{
        Condvar, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

pub(super) struct WavePool<J: Copy> {
    job: UnsafeCell<J>,
    generation: AtomicU64,
    pub(super) cursor: AtomicUsize,
    pub(super) done: AtomicUsize,
    parked: AtomicUsize,
    park_mu: Mutex<u64>,
    park_cv: Condvar,
    worker_count: usize,
}

// SAFETY: `job` is written solely by the single owner when all workers are quiescent
// (`done == worker_count`), published via Release on `generation`, and read after Acquire.
unsafe impl<J: Copy + Send> Sync for WavePool<J> {}

impl<J: Copy> WavePool<J> {
    pub(super) fn new(worker_count: usize, initial: J) -> Self {
        Self {
            job: UnsafeCell::new(initial),
            generation: AtomicU64::new(0),
            cursor: AtomicUsize::new(0),
            done: AtomicUsize::new(worker_count),
            parked: AtomicUsize::new(0),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
            worker_count,
        }
    }

    pub(super) fn dispatch(&self, job: J, run: impl Fn(&J, &AtomicUsize)) {
        self.cursor.store(0, Ordering::Relaxed);
        self.done.store(0, Ordering::Relaxed);
        // SAFETY: caller owns `&mut CpuMoePool` and prior wave completed.
        unsafe { *self.job.get() = job };
        let next = self.generation.fetch_add(1, Ordering::Release) + 1;
        if self.parked.load(Ordering::SeqCst) > 0
            && let Ok(mut g) = self.park_mu.lock()
        {
            *g = next;
            self.park_cv.notify_all();
        }
        run(&job, &self.cursor);
        while self.done.load(Ordering::Acquire) < self.worker_count {
            std::hint::spin_loop();
        }
    }

    pub(super) fn stop(&self, stop_job: J) {
        // SAFETY: all workers are quiescent between dispatches.
        unsafe { *self.job.get() = stop_job };
        let next = self.generation.fetch_add(1, Ordering::Release) + 1;
        if let Ok(mut g) = self.park_mu.lock() {
            *g = next;
            self.park_cv.notify_all();
        }
    }

    pub(super) fn await_job(&self, seen: &mut u64) -> Option<J> {
        let mut spins = 0_u32;
        let mut epoch = self.generation.load(Ordering::Acquire);
        while epoch == *seen {
            if spins < 8_192 {
                std::hint::spin_loop();
                spins += 1;
                epoch = self.generation.load(Ordering::Acquire);
            } else {
                self.parked.fetch_add(1, Ordering::SeqCst);
                let Ok(mut g) = self.park_mu.lock() else {
                    self.parked.fetch_sub(1, Ordering::SeqCst);
                    return None;
                };
                epoch = self.generation.load(Ordering::Acquire);
                while epoch == *seen {
                    let Ok(ng) = self.park_cv.wait(g) else {
                        self.parked.fetch_sub(1, Ordering::SeqCst);
                        return None;
                    };
                    g = ng;
                    epoch = self.generation.load(Ordering::Acquire);
                }
                drop(g);
                self.parked.fetch_sub(1, Ordering::SeqCst);
            }
        }
        *seen = epoch;
        // SAFETY: published before Release store on `generation`.
        Some(unsafe { *self.job.get() })
    }
}
