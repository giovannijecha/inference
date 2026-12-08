//! Prefill experiment reusing the original token's five F32 activation planes for every expert.

use super::*;
use crate::cuda::projections::Q4_PANEL_ENCODING;
use std::sync::atomic::AtomicUsize;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static DISPATCHES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn selected(count: usize, encoding: u32) -> bool {
    count >= 16 && matches!(encoding, 4 | Q4_PANEL_ENCODING) && ACTIVE.load(Ordering::Relaxed)
}

impl Cuda {
    pub(crate) fn set_routed_affine_probe(active: bool) -> usize {
        ACTIVE.store(active, Ordering::Relaxed);
        DISPATCHES.swap(0, Ordering::Relaxed)
    }

    pub(super) fn q4_routed_affine(
        &self,
        table: &ExpertTable,
        router: &Buffer,
        input: &Buffer,
        outputs: [&Buffer; 2],
        plan: &Buffer,
        shape: (usize, usize, usize),
    ) -> Result<()> {
        let (columns, rows, count) = shape;
        let [gate, up] = outputs;
        let routes = count * 8;
        // Every expert contributes at most seven unused places in its final octet.
        let groups = routes.min((routes + 7 * 64).div_ceil(8));
        require(
            matches!(table.gate, 4 | Q4_PANEL_ENCODING)
                && columns.is_multiple_of(256)
                && rows.is_multiple_of(16)
                && plan.len() > routes + groups * 3
                && router.len() >= count * 64
                && input.len() >= columns * count
                && gate.len() >= routes * rows
                && up.len() >= routes * rows,
        )?;
        self.plan_routes(router, plan, [gate, up], (count, rows, groups), true)?;
        self.with_packing(input, columns, count, |p| {
            let blocks = count * (columns / 32);
            let sums = p.q4_sums.pointer();
            launch!(self, Q4BlockSums, grid(blocks,128),128;
                input.pointer(), sums, dim(blocks))?;
            launch!(self, Q4RoutedMma, [dim(rows.div_ceil(64)*2),dim(groups),1],128;
                table.addresses.pointer(), input.pointer(), sums, p.digits.pointer(), p.scales.pointer(),
                p.flags.pointer(), gate.pointer(), up.pointer(), plan.pointer(),
                dim(columns), dim(rows), dim(count), dim(groups), u32::from(table.gate == Q4_PANEL_ENCODING),
                p.residuals.pointer(), crate::cuda::projections::q4_affine::masked_residuals())
        })?;
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
