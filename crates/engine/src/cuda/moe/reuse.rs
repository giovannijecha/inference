//! Preserve the resident single-route arithmetic while amortizing weight reads.
#![cfg_attr(not(test), allow(dead_code))]

use super::*;

#[cfg(test)]
use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(test)]
static REUSE: AtomicU8 = AtomicU8::new(0);

pub(super) fn selected(count: usize, kind: u32) -> bool {
    if count < 8 || !matches!(kind, 5 | 8) {
        return false;
    }
    #[cfg(test)]
    if REUSE.load(Ordering::Relaxed) == 1 {
        return false;
    }
    true
}

impl Cuda {
    #[cfg(test)]
    pub(crate) fn set_routed_reuse_probe(active: bool) {
        REUSE.store(if active { 2 } else { 1 }, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn reset_routed_reuse_probe() {
        REUSE.store(0, Ordering::Relaxed);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_reused(
        &self,
        table: &ExpertTable,
        router: &Buffer,
        input: &Buffer,
        outputs: [&Buffer; 2],
        plan: &Buffer,
        shape: (usize, usize, usize),
        down: bool,
    ) -> Result<()> {
        let (columns, rows, count) = shape;
        let [first, second] = outputs;
        let kind = if down { table.down } else { table.gate };
        let routes = count * 8;
        let max_groups = crate::ops::routed_plan_groups(count, 8, 64);
        require(
            matches!(kind, 5 | 8)
                && plan.len() >= crate::ops::routed_plan_words(count, 8, 64)
                && router.len() >= count * 64
                && input.len() >= columns * if down { routes } else { count }
                && first.len() >= routes * rows
                && second.len() >= routes * rows,
        )?;
        self.plan_routes(
            router,
            plan,
            [first, second],
            (count, rows, max_groups),
            false,
        )?;
        let (block, threads) = if kind == 8 { (16, 256) } else { (4, 128) };
        let tiles = rows.div_ceil(block) * if down { 1 } else { 2 };
        launch!(self, RoutedProjectReuse, [dim(tiles),dim(max_groups),1],threads;
            table.addresses.pointer(), input.pointer(), first.pointer(), second.pointer(),
            plan.pointer(), dim(columns), dim(rows), dim(count), dim(max_groups), kind, u32::from(down))
    }
}
