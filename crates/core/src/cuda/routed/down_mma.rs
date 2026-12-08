//! Gather the down-projection's routed activation rows without dropping bits.

use super::*;
use std::sync::atomic::AtomicUsize;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static DISPATCHES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn selected(count: usize, kind: u32) -> bool {
    count >= 8 && matches!(kind, 5 | 8) && ACTIVE.load(Ordering::Relaxed)
}

impl Cuda {
    pub(crate) fn set_routed_down_mma_probe(active: bool) -> usize {
        ACTIVE.store(active, Ordering::Relaxed);
        DISPATCHES.swap(0, Ordering::Relaxed)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_down_mma(
        &self,
        table: &ExpertTable,
        router: &Buffer,
        input: &Buffer,
        output: &Buffer,
        plan: &Buffer,
        shape: (usize, usize, usize),
        plan_ready: bool,
    ) -> Result<()> {
        let (columns, rows, count) = shape;
        let routes = count * 8;
        let groups = routes.min((routes + 7 * 64).div_ceil(8));
        require(
            count > 0
                && matches!(table.down, 5 | 8)
                && columns.is_multiple_of(32)
                && rows.is_multiple_of(16)
                && plan.len() > routes + groups * 3
                && router.len() >= count * 64
                && input.len() >= routes * columns
                && output.len() >= routes * rows,
        )?;
        if plan_ready {
            launch!(self, RoutedInvalidateRows, [dim(routes).div_ceil(8),1,1],256;
                router.pointer(), output.pointer(), dim(count), dim(rows))?;
        } else {
            self.plan_routes(router, plan, [output, output], (count, rows, groups), true)?;
        }
        self.with_packing(input, columns, routes, |p| {
            launch!(self, RoutedDownMma, [dim(rows.div_ceil(64)),dim(groups),1],128;
                table.addresses.pointer(), input.pointer(), p.digits.pointer(), p.scales.pointer(),
                p.flags.pointer(), p.residuals.pointer(), output.pointer(), plan.pointer(),
                dim(columns), dim(rows), dim(count), dim(groups), table.down)
        })?;
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
