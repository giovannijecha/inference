//! Budget a paged global pool plus fixed sliding rings against live CUDA memory.
use crate::{Error, Result};

pub(crate) const DRIVER_HEADROOM: usize = 1024 << 20;
// Remaining lazy allocations include batch logits, split reductions, graph
// resources, per-lane convolution state and allocator granularity.
const LATE_ALLOCATIONS: usize = 128 << 20;

pub(crate) fn available(free: usize, cap: Option<usize>) -> usize {
    free.saturating_sub(DRIVER_HEADROOM + LATE_ALLOCATIONS)
        .min(cap.unwrap_or(usize::MAX))
}

pub(crate) struct WindowPlan {
    pub lanes: usize,
    pub global_blocks: usize,
}

/// Reserve a ring and a complete global context for every admitted lane.
/// Prefix sharing may reduce actual usage, but is never required for admission.
pub(crate) fn plan(
    usable: usize,
    ring_bytes: usize,
    block_bytes: usize,
    context_blocks: usize,
    requested: usize,
    limit: usize,
) -> Result<WindowPlan> {
    let context_bytes = context_blocks.saturating_mul(block_bytes);
    let per_lane = ring_bytes.saturating_add(context_bytes);
    let lanes = (usable / per_lane.max(1)).clamp(requested, limit);
    let available = usable.saturating_sub(lanes.saturating_mul(ring_bytes));
    let global_blocks =
        (available / block_bytes.max(1)).min(context_blocks.saturating_mul(lanes.max(2)));
    if global_blocks < context_blocks.saturating_mul(lanes) {
        return Err(Error::unsupported(
            "insufficient VRAM for window rings, global KV and driver reserve",
        ));
    }
    Ok(WindowPlan {
        lanes,
        global_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_memory_bounds_spare_rings_and_global_blocks() {
        let mib = 1 << 20;
        assert_eq!(available(1024 * mib, None), 0);
        assert_eq!(available(2048 * mib, None), 896 * mib);
        assert_eq!(available(2048 * mib, Some(500 * mib)), 500 * mib);
        assert!(plan(55, 10, 2, 8, 4, 16).is_err());
        assert!(plan(56, 10, 2, 8, 4, 16).is_err());
        assert!(plan(103, 10, 2, 8, 4, 16).is_err());
        let exact = plan(104, 10, 2, 8, 4, 16).unwrap();
        assert_eq!((exact.lanes, exact.global_blocks), (4, 32));
        let spare = plan(130, 10, 2, 8, 4, 16).unwrap();
        assert_eq!((spare.lanes, spare.global_blocks), (5, 40));
    }
}
