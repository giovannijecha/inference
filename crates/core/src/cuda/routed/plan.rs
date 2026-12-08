//! Stable grouped route lists; experiments share their validation and layout.

use super::*;
use crate::cuda::context::Kernel;
#[cfg(test)]
use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(test)]
static PARALLEL: AtomicU8 = AtomicU8::new(0);

pub(super) fn parallel_for(count: usize) -> bool {
    #[cfg(test)]
    match PARALLEL.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    count >= 32
}

impl Cuda {
    #[cfg(test)]
    pub(crate) fn set_parallel_route_plan(active: bool) {
        PARALLEL.store(if active { 2 } else { 1 }, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn reset_parallel_route_plan() {
        PARALLEL.store(0, Ordering::Relaxed);
    }

    pub(super) fn plan_routes(
        &self,
        router: &Buffer,
        plan: &Buffer,
        outputs: [&Buffer; 2],
        shape: (usize, usize, usize),
        octets: bool,
    ) -> Result<()> {
        let (count, rows, groups) = shape;
        let [first, second] = outputs;
        #[cfg(test)]
        let (kernel, threads) = match (parallel_for(count), octets) {
            (false, false) => (Kernel::RoutedGroupPlan, 64),
            (false, true) => (Kernel::RoutedOctetPlan, 64),
            (true, false) => (Kernel::RoutedParallelGroupPlan, 512),
            (true, true) => (Kernel::RoutedParallelOctetPlan, 512),
        };
        #[cfg(not(test))]
        let (kernel, threads) = {
            require(!octets)?;
            if parallel_for(count) {
                (Kernel::RoutedParallelGroupPlan, 512)
            } else {
                (Kernel::RoutedGroupPlan, 64)
            }
        };
        launch!(self, (kernel), [1,1,1],threads;
            router.pointer(), plan.pointer(), first.pointer(), second.pointer(),
            dim(count), dim(rows), dim(groups))
    }
}
