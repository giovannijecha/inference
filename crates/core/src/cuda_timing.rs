//! Intrusive per-kernel timing; never use this build for performance claims.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
};

#[derive(Clone, Copy, Debug)]
pub struct KernelTiming {
    pub name: &'static str,
    pub calls: u64,
    pub device_ms: f64,
    pub wall_ms: f64,
}

/// Successful explicit host/device copies issued by the calling thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transfers {
    pub upload_calls: u64,
    pub upload_bytes: u64,
    pub download_calls: u64,
    pub download_bytes: u64,
}

thread_local! {
    static STATS: RefCell<BTreeMap<&'static str, KernelTiming>> = const {
        RefCell::new(BTreeMap::new())
    };
    static TRANSFERS: Cell<Transfers> = Cell::default();
}

pub(crate) fn upload(bytes: usize) {
    TRANSFERS.with(|t| {
        let mut v = t.get();
        v.upload_calls += 1;
        v.upload_bytes += bytes as u64;
        t.set(v);
    });
}

pub(crate) fn download(bytes: usize) {
    TRANSFERS.with(|t| {
        let mut v = t.get();
        v.download_calls += 1;
        v.download_bytes += bytes as u64;
        t.set(v);
    });
}

/// Drain byte and call counts independently of the synchronized kernel times.
pub fn take_transfers() -> Transfers {
    TRANSFERS.with(Cell::take)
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
