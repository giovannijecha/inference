//! Device-resident expert dispatch. Only selected expert rows are evaluated.

#[cfg(test)]
mod affine;
#[cfg(test)]
mod down_mma;
mod plan;
mod reuse;

use super::{
    Cuda, Matrix,
    buffer::Buffer,
    dispatch::{dim, grid, launch, require},
    projections::encoded_kind,
};
use crate::{
    Result,
    ops::{Ops, WeightType},
};
use std::sync::OnceLock;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(test)]
static GROUPED_ROUTES: AtomicBool = AtomicBool::new(false);

pub(crate) struct ExpertTable {
    addresses: Buffer,
    gate: u32,
    down: u32,
}

fn kind(matrix: &Matrix) -> Result<u32> {
    match matrix.kind {
        WeightType::Q8_0 => Ok(8),
        _ => encoded_kind(matrix),
    }
}

impl Cuda {
    #[cfg(test)]
    pub(crate) fn set_grouped_routes(enabled: bool) {
        GROUPED_ROUTES.store(enabled, Ordering::Relaxed);
    }

    fn expert_table<'a>(
        &self,
        table: &'a OnceLock<ExpertTable>,
        matrices: [&[Matrix]; 3],
    ) -> Result<&'a ExpertTable> {
        if let Some(value) = table.get() {
            return Ok(value);
        }
        let [gate, up, down] = matrices;
        require(matrices.iter().all(|role| role.len() == 64) && gate[0].kind == up[0].kind)?;
        let mut bytes = Vec::with_capacity(3 * 64 * 8);
        for role in matrices {
            for m in role {
                require(
                    m.kind == role[0].kind
                        && m.rows == role[0].rows
                        && m.columns == role[0].columns,
                )?;
                bytes.extend_from_slice(&m.data.pointer().to_ne_bytes());
            }
        }
        let addresses = self.allocate(bytes.len() / 4, false)?;
        addresses.upload_bytes(&bytes)?;
        let entry = ExpertTable {
            addresses,
            gate: kind(&gate[0])?,
            down: kind(&down[0])?,
        };
        // Concurrent first evaluations can create the same small immutable
        // table. The losing allocation drops after the successful upload.
        let _ = table.set(entry);
        Ok(table.get().expect("published expert matrix addresses"))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn routed_ffn(
        &self,
        cache: &OnceLock<ExpertTable>,
        matrices: [&[Matrix]; 3],
        input: &Buffer,
        output: &mut Buffer,
        router: &mut Buffer,
        gates: &mut Buffer,
        up: &mut Buffer,
        projected: &mut Buffer,
        group_plan: &Buffer,
        count: usize,
    ) -> Result<()> {
        let width = matrices[0][0].columns;
        let inner = matrices[0][0].rows;
        let routes = count * 8;
        require(
            count > 0
                && router.len() >= count * 64
                && input.len() >= count * width
                && output.len() >= count * width
                && gates.len() >= routes * inner
                && up.len() >= routes * inner
                && projected.len() >= routes * width
                && matrices[2][0].columns == inner
                && matrices[2][0].rows == width,
        )?;
        let table = self.expert_table(cache, matrices)?;
        #[cfg(test)]
        if !crate::mellum::route_trace::frozen_enabled() {
            self.select_mellum_routes(router, count)?;
        }
        #[cfg(not(test))]
        self.select_mellum_routes(router, count)?;
        let project = |columns: usize,
                       rows: usize,
                       encoding: u32,
                       down: bool,
                       x: &Buffer,
                       y: &Buffer,
                       second: &Buffer| {
            let (block, threads) = if encoding == 8 { (16, 256) } else { (4, 128) };
            let groups = rows.div_ceil(block) * if down { 1 } else { 2 };
            #[cfg(test)]
            {
                let (mode, roles) = super::projections::encoded_test_selection();
                let selected = if encoding == 8 {
                    roles & 32 != 0
                } else {
                    roles & 16 != 0
                };
                if mode >= 2 && selected {
                    if mode == 5 {
                        let max_groups = crate::mellum::group_plan_groups(count);
                        require(group_plan.len() >= crate::mellum::group_plan_words(count))?;
                        self.plan_routes(
                            router,
                            group_plan,
                            [y, second],
                            (count, rows, max_groups),
                            false,
                        )?;
                        let groups = rows.div_ceil(128) * if down { 1 } else { 2 };
                        return launch!(self, RoutedProjectOrderedRows4, [dim(groups),dim(max_groups),1],128;
                            table.addresses.pointer(),x.pointer(),y.pointer(),second.pointer(),group_plan.pointer(),
                            dim(columns),dim(rows),encoding,u32::from(down),dim(count),dim(max_groups));
                    }
                    let (kernel, groups) =
                        if mode == 4 && encoding != 8 && columns.is_multiple_of(32) {
                            (
                                super::context::Kernel::RoutedProjectOrderedWarp,
                                rows.div_ceil(4),
                            )
                        } else if mode == 3 || mode == 4 {
                            (
                                super::context::Kernel::RoutedProjectRowSerial,
                                rows.div_ceil(128),
                            )
                        } else {
                            (
                                super::context::Kernel::RoutedProjectSerial,
                                rows.div_ceil(if encoding == 8 { 128 } else { 4 }),
                            )
                        };
                    let groups = groups * if down { 1 } else { 2 };
                    return launch!(self, (kernel), [dim(groups),dim(routes),1], 128;
                        table.addresses.pointer(), router.pointer(), x.pointer(), y.pointer(), second.pointer(),
                        dim(columns), dim(rows), encoding, u32::from(down));
                }
            }
            if reuse::selected(count, encoding) {
                return self.project_reused(
                    table,
                    router,
                    x,
                    [y, second],
                    group_plan,
                    (columns, rows, count),
                    down,
                );
            }
            launch!(self, RoutedProject, [dim(groups),dim(routes),1], threads;
                table.addresses.pointer(), router.pointer(), x.pointer(), y.pointer(), second.pointer(),
                dim(columns), dim(rows), encoding, u32::from(down))
        };
        #[cfg(test)]
        let mut octets_ready = false;
        #[cfg(test)]
        if affine::selected(count, table.gate) {
            self.q4_routed_affine(
                table,
                router,
                input,
                [gates, up],
                group_plan,
                (width, inner, count),
            )?;
            octets_ready = true;
        } else if GROUPED_ROUTES.load(Ordering::Relaxed) && count >= 16 && table.gate == 4 {
            let max_groups = crate::mellum::group_plan_groups(count);
            require(group_plan.len() >= crate::mellum::group_plan_words(count))?;
            self.plan_routes(
                router,
                group_plan,
                [gates, up],
                (count, inner, max_groups),
                false,
            )?;
            launch!(self, RoutedProjectGrouped, [dim(inner).div_ceil(4)*2,dim(max_groups),1], 128;
                table.addresses.pointer(), input.pointer(), gates.pointer(), up.pointer(),
                group_plan.pointer(), dim(width), dim(inner), dim(count), dim(max_groups))?;
        } else {
            project(width, inner, table.gate, false, input, gates, up)?;
        }
        #[cfg(not(test))]
        project(width, inner, table.gate, false, input, gates, up)?;
        self.swiglu(gates, up, routes * inner)?;
        #[cfg(test)]
        if down_mma::selected(count, table.down) {
            self.routed_down_mma(
                table,
                router,
                gates,
                projected,
                group_plan,
                (inner, width, count),
                octets_ready && plan::parallel_for(count),
            )?;
        } else {
            project(inner, width, table.down, true, gates, projected, projected)?;
        }
        #[cfg(not(test))]
        project(inner, width, table.down, true, gates, projected, projected)?;
        launch!(self, RoutedReduce, grid(width*count,256), 256; projected.pointer(), router.pointer(),
            output.pointer(), dim(width), dim(count))
    }
}

#[cfg(test)]
mod tests;
