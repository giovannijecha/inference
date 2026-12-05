//! Intrusive per-kernel timing; never use this build for performance claims.

use std::{cell::RefCell, collections::BTreeMap};

#[derive(Clone, Copy, Debug)]
pub struct KernelTiming {
    pub name: &'static str,
    pub calls: u64,
    pub device_ms: f64,
    pub wall_ms: f64,
}

thread_local! {
    static STATS: RefCell<BTreeMap<&'static str, KernelTiming>> = const {
        RefCell::new(BTreeMap::new())
    };
}

pub(crate) fn record(name: &'static str, device_ms: f64, wall_ms: f64) {
    STATS.with_borrow_mut(|stats| {
        let value = stats.entry(name).or_insert(KernelTiming {
            name,
            calls: 0,
            device_ms: 0.0,
            wall_ms: 0.0,
        });
        value.calls += 1;
        value.device_ms += device_ms;
        value.wall_ms += wall_ms;
    });
}

/// Drain the calling thread's accumulated synchronized kernel intervals.
pub fn take() -> Vec<KernelTiming> {
    STATS.with_borrow_mut(|stats| std::mem::take(stats).into_values().collect())
}
