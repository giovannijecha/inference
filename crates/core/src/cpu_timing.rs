//! Opt-in wall-time buckets for the synchronous CPU projection path.

use std::{
    cell::Cell,
    time::{Duration, Instant},
};

/// Time in `Matrix::project` on the calling thread, with no overlapping spans.
#[derive(Clone, Copy, Default)]
pub struct Projections {
    pub q8: Duration,
    pub f32: Duration,
    pub calls: u64,
    /// A subset of Q8 time, not an additional phase.
    pub activation_preparation: Duration,
    /// CPU attention computation outside projection spans.
    pub attention: Duration,
}

thread_local! {
    static TOTAL: Cell<Projections> = const { Cell::new(Projections {
        q8: Duration::ZERO, f32: Duration::ZERO, calls: 0,
        activation_preparation: Duration::ZERO,
        attention: Duration::ZERO,
    }) };
}

/// Returns and clears the timing buckets on this thread.
pub fn take_projections() -> Projections {
    TOTAL.with(Cell::take)
}

pub(crate) fn record_activation_preparation(elapsed: Duration) {
    TOTAL.with(|cell| {
        let mut stats = cell.get();
        stats.activation_preparation += elapsed;
        cell.set(stats);
    });
}

pub(crate) fn record_attention(elapsed: Duration) {
    TOTAL.with(|cell| {
        let mut stats = cell.get();
        stats.attention += elapsed;
        cell.set(stats);
    });
}

pub(crate) struct ProjectionTimer {
    started: Instant,
    q8: bool,
}

impl ProjectionTimer {
    pub(crate) fn start(q8: bool) -> Self {
        Self {
            started: Instant::now(),
            q8,
        }
    }
}

impl Drop for ProjectionTimer {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed();
        TOTAL.with(|cell| {
            let mut stats = cell.get();
            stats.calls += 1;
            if self.q8 {
                stats.q8 += elapsed;
            } else {
                stats.f32 += elapsed;
            }
            cell.set(stats);
        });
    }
}
