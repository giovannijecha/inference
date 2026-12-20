//! Intrusive CUDA event profiling, only in the explicit timing build.

use std::{ffi::c_void, time::Instant};

use super::driver::Driver;
use crate::{Result, cuda_timing};

#[derive(Default)]
pub(in crate::cuda) struct Profile {
    events: Option<(usize, usize)>,
}

impl Profile {
    pub(in crate::cuda) fn begin(&mut self, api: &Driver) -> Result<Instant> {
        let events = if let Some(events) = self.events {
            events
        } else {
            let mut start = std::ptr::null_mut();
            let mut end = std::ptr::null_mut();
            // SAFETY: current context; event handles are released with it.
            unsafe {
                api.check((api.event_create)(&mut start, 0), "create timing event")?;
                api.check((api.event_create)(&mut end, 0), "create timing event")?;
            }
            self.events = Some((start as usize, end as usize));
            (start as usize, end as usize)
        };
        let start = Instant::now();
        // SAFETY: owned event on the current context's default stream.
        api.check(
            unsafe { (api.event_record)(events.0 as *mut c_void, std::ptr::null_mut()) },
            "record kernel start",
        )?;
        Ok(start)
    }

    pub(in crate::cuda) fn finish(
        &self,
        api: &Driver,
        name: &'static str,
        start: Instant,
    ) -> Result<()> {
        let (before, after) = self.events.expect("timing started");
        let mut milliseconds = 0.0;
        // SAFETY: same context and stream as the kernel, with live events
        // and an initialized output slot. Waiting completes the interval.
        unsafe {
            api.check(
                (api.event_record)(after as *mut c_void, std::ptr::null_mut()),
                "record kernel end",
            )?;
            api.check(
                (api.event_wait)(after as *mut c_void),
                "wait for timing event",
            )?;
            api.check(
                (api.event_elapsed)(
                    &mut milliseconds,
                    before as *mut c_void,
                    after as *mut c_void,
                ),
                "measure CUDA interval",
            )?;
        }
        cuda_timing::record(
            name,
            f64::from(milliseconds),
            start.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(())
    }
}
