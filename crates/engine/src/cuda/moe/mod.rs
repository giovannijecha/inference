//! Device-resident expert dispatch. Only selected expert rows are evaluated.

pub(crate) mod cache;
mod cpu_exec;
mod cpu_pool;
mod dispatch_batch;
mod load_ram;
mod plan;
mod reuse;
mod route_scratch;
pub(crate) mod routed_generic;
#[cfg(test)]
pub(crate) mod situ_kernels;
#[cfg(not(test))]
mod situ_kernels;
pub(crate) mod situ_moe;
pub(crate) mod stream;
mod stream_slab;
pub(in crate::cuda) mod transfer;

use crate::{
    Error, Result,
    cuda::{
        Cuda, Matrix,
        device::{
            buffer::Buffer,
            dispatch::{dim, grid, launch, require},
        },
        projection::encoded_kind,
    },
    ops::{Ops, WeightType},
};
use std::sync::OnceLock;

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct ExpertTable {
    addresses: Buffer,
    gate: u32,
    down: u32,
}

#[cfg_attr(not(test), allow(dead_code))]
fn kind(matrix: &Matrix) -> Result<u32> {
    match matrix.kind {
        WeightType::Q8_0 => Ok(8),
        _ => encoded_kind(matrix),
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl Cuda {
    #[cfg(test)]
    pub(crate) fn set_warp_route_probe(&self, active: bool) {
        self.warp_routes
            .store(active, std::sync::atomic::Ordering::Relaxed);
    }

    pub(in crate::cuda) fn select_moe_routes(&self, router: &Buffer, count: usize) -> Result<()> {
        require(count > 0 && router.len() >= count * 64)?;
        if self.compute == crate::CudaCompute::Balanced {
            return launch!(self, MoeRoutesWarp, [dim(count), 1, 1], 32; router.pointer());
        }
        #[cfg(test)]
        if self.warp_routes.load(std::sync::atomic::Ordering::Relaxed) {
            return launch!(self, MoeRoutesWarp, [dim(count), 1, 1], 32; router.pointer());
        }
        launch!(self, MoeRoutes, [dim(count), 1, 1], 32; router.pointer())
    }

    pub(crate) fn moe_routes(&self, scores: &mut Buffer) -> Result<[(usize, f32); 8]> {
        require(scores.len() >= 64)?;
        self.select_moe_routes(scores, 1)?;
        let mut compact = [0.0_f32; 16];
        scores.download_f32(&mut compact)?;
        if compact[0] < 0.0 {
            return Err(Error::invalid("invalid MoE router scores"));
        }
        let mut selected = [(0, 0.0); 8];
        for i in 0..8 {
            let id = compact[i] as usize;
            let weight = compact[8 + i];
            if id >= 64 || compact[i] != id as f32 || !weight.is_finite() || weight < 0.0 {
                return Err(Error::device("invalid MoE CUDA route"));
            }
            selected[i] = (id, weight);
        }
        Ok(selected)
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
        self.select_moe_routes(router, count)?;
        if self.compute == crate::CudaCompute::Balanced
            && count <= 2
            && table.gate == 1
            && table.down == 1
            && width.is_multiple_of(8)
            && inner.is_multiple_of(8)
        {
            launch!(self, DecodeRoutedBf16SwiGlu, [dim(inner.div_ceil(4)), dim(routes), 1], 128;
                table.addresses.pointer(), router.pointer(), input.pointer(), gates.pointer(),
                dim(width), dim(inner))?;
            launch!(self, DecodeRoutedBf16Down, [dim(width.div_ceil(4)), dim(routes), 1], 128;
                table.addresses.pointer(), router.pointer(), gates.pointer(), projected.pointer(),
                dim(inner), dim(width))?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && count >= 3
            && table.gate == 1
            && table.down == 1
            && width.is_multiple_of(16)
            && inner.is_multiple_of(16)
        {
            let groups = routes.min((routes + 63 * 64).div_ceil(64));
            require(group_plan.len() > routes + groups * 3)?;
            launch!(self, RoutedParallel64Plan, [1, 1, 1], 512;
                router.pointer(), group_plan.pointer(), gates.pointer(), up.pointer(),
                dim(count), dim(inner), dim(groups))?;
            launch!(self, MmRoutedBf16, [dim(inner.div_ceil(64) * 2), dim(groups), 1], 256;
                table.addresses.pointer(), input.pointer(), gates.pointer(), up.pointer(),
                group_plan.pointer(), dim(width), dim(inner), dim(count), dim(groups), 0u32)?;
            self.swiglu(gates, up, routes * inner)?;
            launch!(self, MmRoutedBf16, [dim(width.div_ceil(64)), dim(groups), 1], 256;
                table.addresses.pointer(), gates.pointer(), projected.pointer(), projected.pointer(),
                group_plan.pointer(), dim(inner), dim(width), dim(count), dim(groups), 1u32)?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && count == 1
            && table.gate == 8
            && table.down == 8
            && width.is_multiple_of(32)
            && inner.is_multiple_of(32)
        {
            self.with_q8_1_row_packing(input, width, count, |p| {
                launch!(self, DecodeRoutedQ8_0SwiGluDp4a, [dim(inner.div_ceil(16)), dim(routes), 1], 128;
                    table.addresses.pointer(), router.pointer(),
                    p.digits.pointer(), p.scales.pointer(),
                    gates.pointer(), dim(width), dim(inner))
            })?;
            self.with_q8_1_row_packing(gates, inner, routes, |p| {
                launch!(self, DecodeRoutedQ8_0Dp4a, [dim(width.div_ceil(16)), dim(routes), 1], 128;
                    table.addresses.pointer(), router.pointer(),
                    p.digits.pointer(), p.scales.pointer(),
                    projected.pointer(), dim(inner), dim(width))
            })?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && (2..=4).contains(&count)
            && table.gate == 8
            && table.down == 8
            && width.is_multiple_of(32)
            && inner.is_multiple_of(32)
        {
            let max_groups = routes;
            require(group_plan.len() > routes + max_groups * 3)?;
            launch!(self, RoutedOctetPlan, [1, 1, 1], 64;
                router.pointer(), group_plan.pointer(), gates.pointer(), up.pointer(),
                dim(count), dim(inner), dim(max_groups))?;
            self.with_q8_1_row_packing(input, width, count, |p| {
                launch!(self, DecodeRoutedSmallQ8_0SwiGluDp4a, [dim(inner.div_ceil(16)), dim(max_groups), 1], 128;
                    table.addresses.pointer(), group_plan.pointer(),
                    p.digits.pointer(), p.scales.pointer(),
                    gates.pointer(), dim(width), dim(inner), dim(count), dim(max_groups))
            })?;
            self.with_q8_1_row_packing(gates, inner, routes, |p| {
                launch!(self, DecodeRoutedSmallQ8_0Dp4a, [dim(width.div_ceil(16)), dim(max_groups), 1], 128;
                    table.addresses.pointer(), group_plan.pointer(),
                    p.digits.pointer(), p.scales.pointer(),
                    projected.pointer(), dim(inner), dim(width), dim(count), dim(max_groups))
            })?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && count >= 5
            && table.gate == 8
            && table.down == 8
            && width.is_multiple_of(32)
            && inner.is_multiple_of(32)
        {
            let groups = routes.min((routes + 63 * 64).div_ceil(64));
            require(group_plan.len() > routes + groups * 3)?;
            launch!(self, RoutedParallel64Plan, [1, 1, 1], 512;
                router.pointer(), group_plan.pointer(), gates.pointer(), up.pointer(),
                dim(count), dim(inner), dim(groups))?;
            self.with_q8_1_row_packing(input, width, count, |p| {
                launch!(self, MmqRoutedQ8_0, [dim(inner.div_ceil(128)), dim(groups), 1], 256;
                    table.addresses.pointer(), p.digits.pointer(), p.scales.pointer(),
                    gates.pointer(), group_plan.pointer(),
                    dim(width), dim(inner), dim(count), dim(groups), 0u32)?;
                launch!(self, MmqRoutedQ8_0, [dim(inner.div_ceil(128)), dim(groups), 1], 256;
                    table.addresses.pointer(), p.digits.pointer(), p.scales.pointer(),
                    up.pointer(), group_plan.pointer(),
                    dim(width), dim(inner), dim(count), dim(groups), 1u32)
            })?;
            self.swiglu(gates, up, routes * inner)?;
            self.with_q8_1_row_packing(gates, inner, routes, |p| {
                launch!(self, MmqRoutedQ8_0, [dim(width.div_ceil(128)), dim(groups), 1], 256;
                    table.addresses.pointer(), p.digits.pointer(), p.scales.pointer(),
                    projected.pointer(), group_plan.pointer(),
                    dim(inner), dim(width), dim(count), dim(groups), 2u32)
            })?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && count == 1
            && table.gate == crate::cuda::projection::Q4_PANEL_ENCODING
            && matches!(table.down, 5 | 8)
            && width.is_multiple_of(256)
            && inner.is_multiple_of(32)
            && inner.is_multiple_of(16)
        {
            self.with_q8_1_row_packing(input, width, count, |p| {
                launch!(self, DecodeRoutedQ4KSwiGluDp4a, [dim(inner / 16), dim(routes), 1], 128;
                    table.addresses.pointer(), router.pointer(),
                    p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                    gates.pointer(), dim(width), dim(inner))
            })?;
            self.with_q8_1_row_packing(gates, inner, routes, |p| {
                if table.down == 8 {
                    launch!(self, DecodeRoutedQ8_0Dp4a, [dim(width.div_ceil(16)), dim(routes), 1], 128;
                        table.addresses.pointer(), router.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), dim(inner), dim(width))
                } else {
                    launch!(self, DecodeRoutedQ5_0Dp4a, [dim(width.div_ceil(4)), dim(routes), 1], 128;
                        table.addresses.pointer(), router.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), dim(inner), dim(width))
                }
            })?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && (2..=4).contains(&count)
            && table.gate == crate::cuda::projection::Q4_PANEL_ENCODING
            && matches!(table.down, 5 | 8)
            && width.is_multiple_of(256)
            && inner.is_multiple_of(32)
            && inner.is_multiple_of(16)
        {
            let max_groups = routes;
            require(group_plan.len() > routes + max_groups * 3)?;
            launch!(self, RoutedOctetPlan, [1, 1, 1], 64;
                router.pointer(), group_plan.pointer(), gates.pointer(), up.pointer(),
                dim(count), dim(inner), dim(max_groups))?;
            self.with_q8_1_row_packing(input, width, count, |p| {
                launch!(self, DecodeRoutedSmallQ4KSwiGluDp4a, [dim(inner / 16), dim(max_groups), 1], 128;
                    table.addresses.pointer(), group_plan.pointer(),
                    p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                    gates.pointer(), dim(width), dim(inner), dim(count), dim(max_groups))
            })?;
            self.with_q8_1_row_packing(gates, inner, routes, |p| {
                if table.down == 8 {
                    launch!(self, DecodeRoutedSmallQ8_0Dp4a, [dim(width.div_ceil(16)), dim(max_groups), 1], 128;
                        table.addresses.pointer(), group_plan.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), dim(inner), dim(width), dim(count), dim(max_groups))
                } else {
                    launch!(self, DecodeRoutedSmallQ5_0Dp4a, [dim(width.div_ceil(4)), dim(max_groups), 1], 128;
                        table.addresses.pointer(), group_plan.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), dim(inner), dim(width), dim(count), dim(max_groups))
                }
            })?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && (5..=16).contains(&count)
            && table.gate == crate::cuda::projection::Q4_PANEL_ENCODING
            && matches!(table.down, 5 | 8)
            && width.is_multiple_of(256)
            && inner.is_multiple_of(32)
            && inner.is_multiple_of(16)
        {
            let max_groups = routes.min((routes + 63 * 8).div_ceil(8));
            require(group_plan.len() > routes + max_groups * 3)?;
            if count >= 8 {
                launch!(self, RoutedParallelOctetPlan, [1, 1, 1], 512;
                    router.pointer(), group_plan.pointer(), gates.pointer(), up.pointer(),
                    dim(count), dim(inner), dim(max_groups))?;
            } else {
                launch!(self, RoutedOctetPlan, [1, 1, 1], 64;
                    router.pointer(), group_plan.pointer(), gates.pointer(), up.pointer(),
                    dim(count), dim(inner), dim(max_groups))?;
            }
            self.with_q8_1_row_packing(input, width, count, |p| {
                launch!(self, DecodeRoutedGroupedQ4KSwiGlu, [dim(inner.div_ceil(128)), dim(max_groups), 1], 256;
                    table.addresses.pointer(), group_plan.pointer(),
                    p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                    gates.pointer(), dim(width), dim(inner), dim(count), dim(max_groups))
            })?;
            self.with_q8_1_row_packing(gates, inner, routes, |p| {
                if table.down == 8 {
                    launch!(self, DecodeRoutedGroupedQ8_0, [dim(width.div_ceil(128)), dim(max_groups), 1], 256;
                        table.addresses.pointer(), group_plan.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), dim(inner), dim(width), dim(count), dim(max_groups))
                } else {
                    launch!(self, DecodeRoutedGroupedQ5_0, [dim(width.div_ceil(128)), dim(max_groups), 1], 256;
                        table.addresses.pointer(), group_plan.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), dim(inner), dim(width), dim(count), dim(max_groups))
                }
            })?;
            return launch!(self, RoutedReduce, grid(count * width, 256), 256;
                projected.pointer(), router.pointer(), output.pointer(), dim(width), dim(count));
        }
        if self.compute == crate::CudaCompute::Balanced
            && count >= 17
            && table.gate == crate::cuda::projection::Q4_PANEL_ENCODING
            && matches!(table.down, 5 | 8)
            && width.is_multiple_of(256)
            && inner.is_multiple_of(32)
            && width.is_multiple_of(16)
        {
            let groups = routes.min((routes + 63 * 64).div_ceil(64));
            require(group_plan.len() > routes + groups * 3)?;
            launch!(self, RoutedParallel64Plan, [1, 1, 1], 512;
                router.pointer(), group_plan.pointer(), gates.pointer(), up.pointer(),
                dim(count), dim(inner), dim(groups))?;
            self.with_q8_1_row_packing(input, width, count, |p| {
                launch!(self, MmqRoutedQ4K, [dim(inner.div_ceil(128) * 2), dim(groups), 1], 256;
                    table.addresses.pointer(),
                    p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                    gates.pointer(), up.pointer(), group_plan.pointer(),
                    dim(width), dim(inner), dim(count), dim(groups))
            })?;
            self.swiglu(gates, up, routes * inner)?;
            launch!(self, RoutedInvalidateRows, [dim(routes).div_ceil(8), 1, 1], 256;
                router.pointer(), projected.pointer(), dim(count), dim(width))?;
            self.with_q8_1_row_packing(gates, inner, routes, |p| {
                if table.down == 8 {
                    launch!(self, MmqRoutedQ8_0, [dim(width.div_ceil(128)), dim(groups), 1], 256;
                        table.addresses.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), group_plan.pointer(),
                        dim(inner), dim(width), dim(count), dim(groups), 2u32)
                } else {
                    launch!(self, MmqRoutedQ5_0, [dim(width.div_ceil(128)), dim(groups), 1], 256;
                        table.addresses.pointer(),
                        p.digits.pointer(), p.scales.pointer(),
                        projected.pointer(), group_plan.pointer(),
                        dim(inner), dim(width), dim(count), dim(groups))
                }
            })?;
            return launch!(self, RoutedReduce, grid(width*count,256), 256; projected.pointer(), router.pointer(),
                output.pointer(), dim(width), dim(count));
        }
        let project = |columns: usize,
                       rows: usize,
                       encoding: u32,
                       down: bool,
                       x: &Buffer,
                       y: &Buffer,
                       second: &Buffer| {
            let (block, threads) = if encoding == 8 { (16, 256) } else { (4, 128) };
            let groups = rows.div_ceil(block) * if down { 1 } else { 2 };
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
        project(width, inner, table.gate, false, input, gates, up)?;
        self.swiglu(gates, up, routes * inner)?;
        project(inner, width, table.down, true, gates, projected, projected)?;
        launch!(self, RoutedReduce, grid(width*count,256), 256; projected.pointer(), router.pointer(),
            output.pointer(), dim(width), dim(count))
    }
}

#[cfg(test)]
mod tests;
