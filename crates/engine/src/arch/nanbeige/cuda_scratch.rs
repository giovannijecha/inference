//! Shared reusable activation scratch and promised-credit lease lifecycle for CUDA `nanbeige`.

pub(crate) use super::cuda_scratch_alloc::CudaScratch;
pub(super) use super::cuda_scratch_alloc::logits_buffer_bytes;

use super::weights::Network;
use crate::{
    Error, Result,
    cuda::{Cuda, device::accounting::Credit},
};

pub(super) const INITIAL_SCRATCH_CAP: usize = 64;

/// Coordinates reusable `CudaScratch` storage with an explicit pre-reserved
/// `Credit` for unmaterialized initial scratch so concurrent workspace/pool
/// allocations cannot spend bytes promised to future scratch.
///
/// Invariant: `promise` is `Some` only when `idle.is_none() && live == 0`.
#[derive(Default)]
pub(super) struct ScratchState {
    pub(super) idle: Option<CudaScratch>,
    pub(super) promise: Option<Credit>,
    pub(super) active: usize,
    pub(super) live: usize,
}

impl Network<Cuda> {
    pub(super) fn unmaterialized_scratch_bytes(&self) -> Result<usize> {
        let guard = self
            .shared_scratch
            .lock()
            .map_err(|_| Error::invalid("nanbeige scratch lock"))?;
        if guard.idle.is_some() || guard.live > 0 {
            Ok(0)
        } else {
            Ok(CudaScratch::required_bytes(
                &self.config,
                INITIAL_SCRATCH_CAP,
            ))
        }
    }

    pub(super) fn unreserved_scratch_bytes(&self) -> Result<usize> {
        let guard = self
            .shared_scratch
            .lock()
            .map_err(|_| Error::invalid("nanbeige scratch lock"))?;
        if guard.idle.is_some() || guard.live > 0 || guard.promise.is_some() || guard.active > 0 {
            Ok(0)
        } else {
            Ok(CudaScratch::required_bytes(
                &self.config,
                INITIAL_SCRATCH_CAP,
            ))
        }
    }

    fn finish_scratch_lease(
        &self,
        live_counted: bool,
        healthy: Option<CudaScratch>,
        discard: Option<CudaScratch>,
        mut retained_credit: Option<Credit>,
    ) {
        if let Some(scratch) = healthy {
            let (evicted_idle, evicted_promise) = if let Ok(mut guard) = self.shared_scratch.lock()
            {
                guard.active = guard.active.saturating_sub(1);
                if live_counted {
                    guard.live = guard.live.saturating_sub(1);
                }
                if guard.idle.as_ref().is_none_or(|cur| cur.cap <= scratch.cap) {
                    (guard.idle.replace(scratch), guard.promise.take())
                } else {
                    (Some(scratch), None)
                }
            } else {
                (Some(scratch), None)
            };
            // Drop replaced device buffers and credits strictly outside `shared_scratch`.
            drop(evicted_idle);
            drop(evicted_promise);
            return;
        }

        // Convert any discarded live scratch atomically into `Credit` outside the lock
        // so promised minimum headroom never enters an uncharged window.
        if let Some(bad) = discard {
            retained_credit = bad.into_credit();
        }
        let min_bytes = CudaScratch::required_bytes(&self.config, INITIAL_SCRATCH_CAP);
        let min_promise = retained_credit.and_then(|mut c| {
            if c.bytes() >= min_bytes {
                c.split(min_bytes).ok()
            } else {
                None
            }
        });
        #[cfg(test)]
        test_hooks::on_lease_drop_before_restore();

        let unused_promise = if let Ok(mut guard) = self.shared_scratch.lock() {
            guard.active = guard.active.saturating_sub(1);
            if live_counted {
                guard.live = guard.live.saturating_sub(1);
            }
            if guard.idle.is_none() && guard.live == 0 && guard.promise.is_none() {
                guard.promise = min_promise;
                None
            } else {
                min_promise
            }
        } else {
            min_promise
        };
        drop(unused_promise);
    }

    pub(super) fn with_scratch<R>(
        &self,
        need: usize,
        run: impl FnOnce(&mut CudaScratch) -> Result<R>,
    ) -> Result<R> {
        let target_cap = need
            .next_power_of_two()
            .clamp(INITIAL_SCRATCH_CAP, 1024)
            .max(need);
        let target_bytes = CudaScratch::required_bytes(&self.config, target_cap);

        enum Acquire {
            Reuse(CudaScratch),
            Grow(CudaScratch),
            FromPromise(Credit),
            Fresh,
        }

        let (plan, live_counted) = {
            let mut guard = self
                .shared_scratch
                .lock()
                .map_err(|_| Error::invalid("nanbeige scratch lock"))?;
            guard.active += 1;
            if let Some(s) = guard.idle.take() {
                guard.live += 1;
                if s.cap >= need {
                    (Acquire::Reuse(s), true)
                } else {
                    (Acquire::Grow(s), true)
                }
            } else if let Some(promise) = guard.promise.take() {
                (Acquire::FromPromise(promise), false)
            } else {
                (Acquire::Fresh, false)
            }
        };

        struct ActiveGuard<'a> {
            net: &'a Network<Cuda>,
            live_counted: bool,
            healthy: Option<CudaScratch>,
            discard: Option<CudaScratch>,
            retained_credit: Option<Credit>,
        }
        impl Drop for ActiveGuard<'_> {
            fn drop(&mut self) {
                self.net.finish_scratch_lease(
                    self.live_counted,
                    self.healthy.take(),
                    self.discard.take(),
                    self.retained_credit.take(),
                );
            }
        }
        let mut lease = ActiveGuard {
            net: self,
            live_counted,
            healthy: None,
            discard: None,
            retained_credit: None,
        };

        let scratch = match plan {
            Acquire::Reuse(s) => s,
            Acquire::Grow(old) => {
                let old_bytes = CudaScratch::required_bytes(&self.config, old.cap);
                let delta = target_bytes.saturating_sub(old_bytes);
                if let Err(err) = self.ensure_driver_headroom(
                    target_bytes,
                    old_bytes,
                    "nanbeige activation scratch",
                ) {
                    lease.healthy = Some(old);
                    return Err(err);
                }
                let delta_credit = match self.device.reserve(delta) {
                    Ok(c) => c,
                    Err(err) => {
                        lease.healthy = Some(old);
                        return Err(err);
                    }
                };
                // Atomically transfer `old`'s live bytes into `Credit` without
                // releasing them to competitors, then merge with `delta_credit`.
                let mut total_credit = old
                    .into_credit()
                    .ok_or_else(|| Error::device("failed to reclaim CUDA scratch allocation"))?;
                if let Err(err) = total_credit.merge(delta_credit) {
                    lease.retained_credit = Some(total_credit);
                    return Err(err);
                }
                match CudaScratch::allocate_with_credit_retaining(
                    &self.device,
                    &self.config,
                    target_cap,
                    total_credit,
                ) {
                    Ok(s) => s,
                    Err((err, reclaimed)) => {
                        lease.retained_credit = reclaimed;
                        return Err(err);
                    }
                }
            }
            Acquire::FromPromise(mut promise) => {
                if let Err(err) =
                    self.ensure_driver_headroom(target_bytes, 0, "nanbeige activation scratch")
                {
                    lease.retained_credit = Some(promise);
                    return Err(err);
                }
                #[cfg(test)]
                test_hooks::on_from_promise_before_reserve();
                if target_bytes > promise.bytes() {
                    let delta = target_bytes - promise.bytes();
                    match self.device.reserve(delta) {
                        Ok(extra) => {
                            if let Err(err) = promise.merge(extra) {
                                lease.retained_credit = Some(promise);
                                return Err(err);
                            }
                        }
                        Err(err) => {
                            lease.retained_credit = Some(promise);
                            return Err(err);
                        }
                    }
                }
                let s = match CudaScratch::allocate_with_credit_retaining(
                    &self.device,
                    &self.config,
                    target_cap,
                    promise,
                ) {
                    Ok(s) => s,
                    Err((err, reclaimed)) => {
                        lease.retained_credit = reclaimed;
                        return Err(err);
                    }
                };
                self.register_live_scratch(&mut lease.live_counted);
                s
            }
            Acquire::Fresh => {
                self.ensure_driver_headroom(target_bytes, 0, "nanbeige activation scratch")?;
                let credit = self.device.reserve(target_bytes)?;
                let s = match CudaScratch::allocate_with_credit_retaining(
                    &self.device,
                    &self.config,
                    target_cap,
                    credit,
                ) {
                    Ok(s) => s,
                    Err((err, reclaimed)) => {
                        lease.retained_credit = reclaimed;
                        return Err(err);
                    }
                };
                self.register_live_scratch(&mut lease.live_counted);
                s
            }
        };

        lease.discard = Some(scratch);
        let result = run(lease.discard.as_mut().expect("active scratch"))?;
        lease.healthy = lease.discard.take();
        Ok(result)
    }

    fn register_live_scratch(&self, live_counted: &mut bool) {
        let stale_promise = if let Ok(mut guard) = self.shared_scratch.lock() {
            guard.live += 1;
            *live_counted = true;
            guard.promise.take()
        } else {
            None
        };
        drop(stale_promise);
    }
}

#[cfg(test)]
pub(super) mod test_hooks {
    use std::sync::{Arc, Mutex};

    type Hook = Arc<dyn Fn() + Send + Sync>;

    static FROM_PROMISE_BEFORE_RESERVE: Mutex<Option<Hook>> = Mutex::new(None);
    static LEASE_DROP_BEFORE_RESTORE: Mutex<Option<Hook>> = Mutex::new(None);

    pub(in super::super) fn set_from_promise_before_reserve(hook: Option<Hook>) {
        *FROM_PROMISE_BEFORE_RESERVE.lock().unwrap() = hook;
    }

    pub(in super::super) fn set_lease_drop_before_restore(hook: Option<Hook>) {
        *LEASE_DROP_BEFORE_RESTORE.lock().unwrap() = hook;
    }

    pub(super) fn on_from_promise_before_reserve() {
        let hook = FROM_PROMISE_BEFORE_RESERVE.lock().unwrap().clone();
        if let Some(h) = hook {
            h();
        }
    }

    pub(super) fn on_lease_drop_before_restore() {
        let hook = LEASE_DROP_BEFORE_RESTORE.lock().unwrap().clone();
        if let Some(h) = hook {
            h();
        }
    }
}
