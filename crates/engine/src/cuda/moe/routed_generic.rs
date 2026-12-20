//! Generic routed MoE CUDA dispatch supporting arbitrary `num_experts` (<= 256),
//! `top_k` (<= 16), and per-route pointer tables (resident or GPU LRU cache).

#![allow(dead_code)] // Generic routed MoE kernels shared across MoE architectures.

use crate::{
    Error, Result,
    cuda::{
        Cuda,
        device::{
            buffer::Buffer,
            dispatch::{dim, grid, launch, require},
        },
    },
    ops::{Ops, WeightType},
};

pub(super) fn raw_encoding_id(kind: WeightType) -> Result<u32> {
    match kind {
        WeightType::Bf16 => Ok(1),
        WeightType::F16 => Ok(2),
        WeightType::Q4K => Ok(4),
        WeightType::Q5_0 => Ok(5),
        WeightType::Q6K => Ok(6),
        WeightType::Q5K => Ok(7),
        WeightType::Q8_0 => Ok(8),
        WeightType::Iq3Xxs => Ok(18),
        WeightType::Iq4Nl => Ok(20),
        WeightType::Iq3S => Ok(21),
        WeightType::Iq4Xs => Ok(23),
        WeightType::Nvfp4 => Ok(40),
        other => Err(Error::unsupported(format!(
            "unsupported generic routed MoE encoding {other:?}"
        ))),
    }
}

pub(super) fn supports_dp4a_raw(kind: WeightType, columns: usize) -> bool {
    match kind {
        WeightType::Iq3Xxs | WeightType::Iq3S | WeightType::Iq4Xs | WeightType::Q4K => {
            columns.is_multiple_of(256)
        }
        WeightType::Iq4Nl | WeightType::Q8_0 => columns.is_multiple_of(32),
        WeightType::Nvfp4 => columns.is_multiple_of(64),
        _ => false,
    }
}

/// Scratch and pointer-table arguments for generic routed MoE execution.
pub(crate) struct GenericRoutedArgs<'a> {
    pub(crate) gate_kind: WeightType,
    pub(crate) up_kind: WeightType,
    pub(crate) down_kind: WeightType,
    pub(crate) gate_ptrs: &'a Buffer,
    pub(crate) up_ptrs: &'a Buffer,
    pub(crate) down_ptrs: &'a Buffer,
    pub(crate) route_weights: &'a Buffer,
    pub(crate) input: &'a Buffer,
    pub(crate) gates: &'a mut Buffer,
    pub(crate) up: &'a mut Buffer,
    pub(crate) projected: &'a mut Buffer,
    pub(crate) output: &'a mut Buffer,
    pub(crate) width: usize,
    pub(crate) inner: usize,
    pub(crate) count: usize,
    pub(crate) top_k: usize,
}

/// Arguments for evaluating expert-grouped (1..=8 routes/group) balanced `dp4a` MoE.
pub(crate) struct GenericRoutedGroupedArgs<'a> {
    pub(crate) gate_kind: WeightType,
    pub(crate) up_kind: WeightType,
    pub(crate) down_kind: WeightType,
    pub(crate) gate_ptrs_addr: u64,
    pub(crate) up_ptrs_addr: u64,
    pub(crate) down_ptrs_addr: u64,
    pub(crate) group_meta_addr: u64,
    pub(crate) route_map_addr: u64,
    pub(crate) input: &'a Buffer,
    pub(crate) gates: &'a mut Buffer,
    pub(crate) projected: &'a mut Buffer,
    pub(crate) width: usize,
    pub(crate) inner: usize,
    pub(crate) count: usize,
    pub(crate) top_k: usize,
    pub(crate) num_groups: usize,
    pub(crate) batch_routes: usize,
}

/// Arguments for evaluating a subset (or all) of routed experts without final reduction.
pub(crate) struct GenericRoutedSubsetArgs<'a> {
    pub(crate) gate_kind: WeightType,
    pub(crate) up_kind: WeightType,
    pub(crate) down_kind: WeightType,
    pub(crate) gate_ptrs_addr: u64,
    pub(crate) up_ptrs_addr: u64,
    pub(crate) down_ptrs_addr: u64,
    pub(crate) route_map_addr: u64,
    pub(crate) input: &'a Buffer,
    pub(crate) gates: &'a mut Buffer,
    pub(crate) up: &'a mut Buffer,
    pub(crate) projected: &'a mut Buffer,
    pub(crate) width: usize,
    pub(crate) inner: usize,
    pub(crate) count: usize,
    pub(crate) top_k: usize,
    pub(crate) batch_routes: usize,
}

impl Cuda {
    /// Generic F32 softmax + deterministic top-K routing for `num_experts <= 256`, `top_k <= 16`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_topk_routes(
        &self,
        logits: &Buffer,
        route_ids: &mut Buffer,
        route_weights: &mut Buffer,
        count: usize,
        num_experts: usize,
        top_k: usize,
        renorm: bool,
    ) -> Result<()> {
        require(
            count > 0
                && num_experts > 0
                && num_experts <= 256
                && top_k > 0
                && top_k <= 16
                && top_k <= num_experts
                && logits.len() >= count * num_experts
                && route_ids.len() >= count * top_k
                && route_weights.len() >= count * top_k,
        )?;
        launch!(self, MoeTopkRoutes, [dim(count), 1, 1], 256;
            logits.pointer(), route_ids.pointer(), route_weights.pointer(),
            dim(count), dim(num_experts), dim(top_k), u32::from(renorm))
    }

    /// Zero-sync device-side route grouper for FullGpu MoE layers (`routes <= 64`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_full_gpu_routes(
        &self,
        route_ids: &Buffer,
        pool_base: u64,
        slot_bytes: u64,
        up_off: u64,
        down_off: u64,
        routes: usize,
        gate_ptrs_addr: u64,
        up_ptrs_addr: u64,
        down_ptrs_addr: u64,
        group_meta_addr: u64,
        route_map_addr: u64,
    ) -> Result<()> {
        require((1..=64).contains(&routes))?;
        launch!(self, PlanFullGpuRoutes, [1, 1, 1], 32;
            route_ids.pointer(), pool_base, slot_bytes, up_off, down_off,
            dim(routes), gate_ptrs_addr, up_ptrs_addr, down_ptrs_addr,
            group_meta_addr, route_map_addr)
    }

    pub(crate) fn can_use_generic_dp4a(
        &self,
        gate_kind: WeightType,
        up_kind: WeightType,
        down_kind: WeightType,
        width: usize,
        inner: usize,
    ) -> bool {
        self.compute == crate::CudaCompute::Balanced
            && gate_kind == up_kind
            && supports_dp4a_raw(gate_kind, width)
            && supports_dp4a_raw(down_kind, inner)
    }

    pub(crate) fn can_use_generic_tc(
        &self,
        gate_kind: WeightType,
        up_kind: WeightType,
        down_kind: WeightType,
        width: usize,
        inner: usize,
    ) -> bool {
        self.compute == crate::CudaCompute::Balanced
            && supports_dp4a_raw(gate_kind, width)
            && supports_dp4a_raw(up_kind, width)
            && supports_dp4a_raw(down_kind, inner)
    }

    /// Evaluates expert-grouped (1..=64 routes/group) BF16 Tensor-Core SwiGLU + down
    /// over raw GGUF weights (IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q4_K, Q8_0).
    pub(crate) fn routed_expert_ffn_tc(&self, args: GenericRoutedGroupedArgs<'_>) -> Result<()> {
        if args.num_groups == 0 || args.batch_routes == 0 {
            return Ok(());
        }
        let total_routes = args.count * args.top_k;
        require(
            args.count > 0
                && args.top_k > 0
                && args.width > 0
                && args.inner > 0
                && args.batch_routes <= total_routes
                && args.input.len() >= args.count * args.width
                && args.gates.len() >= args.batch_routes * args.inner
                && args.projected.len() >= total_routes * args.width,
        )?;
        let gate_id = raw_encoding_id(args.gate_kind)?;
        let up_id = raw_encoding_id(args.up_kind)?;
        let down_id = raw_encoding_id(args.down_kind)?;
        launch!(self, RoutedExpertTcGateUpSwiGlu,
            [dim(args.inner.div_ceil(32)), dim(args.num_groups), 1], 256;
            args.gate_ptrs_addr, args.up_ptrs_addr, args.group_meta_addr, args.route_map_addr,
            args.input.pointer(), args.gates.pointer(),
            dim(args.width), dim(args.inner), dim(args.top_k), gate_id, up_id)?;
        launch!(self, RoutedExpertTcDown,
            [dim(args.width.div_ceil(64)), dim(args.num_groups), 1], 256;
            args.down_ptrs_addr, args.group_meta_addr, args.route_map_addr,
            args.gates.pointer(), args.projected.pointer(),
            dim(args.inner), dim(args.width), down_id)
    }

    /// Evaluates expert-grouped (1..=8 routes/group) balanced `dp4a` SwiGLU + down,
    /// unpacking each quantized weight block once per group.
    pub(crate) fn routed_expert_ffn_grouped(
        &self,
        args: GenericRoutedGroupedArgs<'_>,
    ) -> Result<()> {
        if args.num_groups == 0 || args.batch_routes == 0 {
            return Ok(());
        }
        let total_routes = args.count * args.top_k;
        require(
            args.count > 0
                && args.top_k > 0
                && args.width > 0
                && args.inner > 0
                && args.batch_routes <= total_routes
                && args.input.len() >= args.count * args.width
                && args.gates.len() >= args.batch_routes * args.inner
                && args.projected.len() >= total_routes * args.width,
        )?;
        let gate_id = raw_encoding_id(args.gate_kind)?;
        let down_id = raw_encoding_id(args.down_kind)?;
        launch!(self, RoutedExpertGroupedGateUpSwiGluDp4a,
            [dim(args.inner.div_ceil(8)), dim(args.num_groups), 1], 128;
            args.gate_ptrs_addr, args.up_ptrs_addr, args.group_meta_addr, args.route_map_addr,
            args.input.pointer(), args.gates.pointer(),
            dim(args.width), dim(args.inner), dim(args.top_k), gate_id)?;
        launch!(self, RoutedExpertGroupedDownDp4a,
            [dim(args.width.div_ceil(16)), dim(args.num_groups), 1], 128;
            args.down_ptrs_addr, args.group_meta_addr, args.route_map_addr,
            args.gates.pointer(), args.projected.pointer(),
            dim(args.inner), dim(args.width), down_id)
    }

    /// Evaluates expert-bucketed (1..=4 routes/group) balanced `dp4a` SwiGLU + down,
    /// reading each quantized expert weight block once across all tokens routed to it
    /// while staying bit-identical to single-route `routed_expert_ffn_subset`.
    pub(crate) fn routed_expert_ffn_dp4a_bucket(
        &self,
        args: GenericRoutedGroupedArgs<'_>,
    ) -> Result<()> {
        if args.num_groups == 0 || args.batch_routes == 0 {
            return Ok(());
        }
        let total_routes = args.count * args.top_k;
        require(
            args.count > 0
                && args.top_k > 0
                && args.width > 0
                && args.inner > 0
                && args.batch_routes <= total_routes
                && args.input.len() >= args.count * args.width
                && args.gates.len() >= args.batch_routes * args.inner
                && args.projected.len() >= total_routes * args.width
                && self.can_use_generic_dp4a(
                    args.gate_kind,
                    args.up_kind,
                    args.down_kind,
                    args.width,
                    args.inner,
                ),
        )?;
        let gate_id = raw_encoding_id(args.gate_kind)?;
        let down_id = raw_encoding_id(args.down_kind)?;
        self.with_q8_1_row_packing(args.input, args.width, args.count, |p| {
            launch!(self, RoutedExpertBucketGateUpSwiGluDp4a,
                [dim(args.inner.div_ceil(4)), dim(args.num_groups), 1], 128;
                args.gate_ptrs_addr, args.up_ptrs_addr,
                args.group_meta_addr, args.route_map_addr,
                p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                args.gates.pointer(), dim(args.width), dim(args.inner),
                dim(args.top_k), gate_id)
        })?;
        self.with_q8_1_row_packing(args.gates, args.inner, args.batch_routes, |p| {
            launch!(self, RoutedExpertBucketDownDp4a,
                [dim(args.width.div_ceil(4)), dim(args.num_groups), 1], 128;
                args.down_ptrs_addr, args.group_meta_addr, args.route_map_addr,
                p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                args.projected.pointer(), dim(args.inner), dim(args.width), down_id)
        })
    }

    /// Evaluates `batch_routes` routed SwiGLU experts (optionally scattered via
    /// `route_map_addr`) into `projected[route * width]` without running final reduction.
    pub(crate) fn routed_expert_ffn_subset(&self, args: GenericRoutedSubsetArgs<'_>) -> Result<()> {
        if args.batch_routes == 0 {
            return Ok(());
        }
        let total_routes = args.count * args.top_k;
        require(
            args.count > 0
                && args.top_k > 0
                && args.width > 0
                && args.inner > 0
                && args.batch_routes <= total_routes
                && args.input.len() >= args.count * args.width
                && args.gates.len() >= args.batch_routes * args.inner
                && args.up.len() >= args.batch_routes * args.inner
                && args.projected.len() >= total_routes * args.width,
        )?;

        let gate_id = raw_encoding_id(args.gate_kind)?;
        let up_id = raw_encoding_id(args.up_kind)?;
        let down_id = raw_encoding_id(args.down_kind)?;

        if self.compute == crate::CudaCompute::Balanced
            && args.gate_kind == args.up_kind
            && supports_dp4a_raw(args.gate_kind, args.width)
            && supports_dp4a_raw(args.down_kind, args.inner)
        {
            self.with_q8_1_row_packing(args.input, args.width, args.count, |p| {
                launch!(self, RoutedExpertGateUpSwiGluDp4a,
                    [dim(args.inner.div_ceil(4)), dim(args.batch_routes), 1], 128;
                    args.gate_ptrs_addr, args.up_ptrs_addr, args.route_map_addr,
                    p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                    args.gates.pointer(), dim(args.width), dim(args.inner),
                    dim(args.top_k), gate_id)
            })?;
            self.with_q8_1_row_packing(args.gates, args.inner, args.batch_routes, |p| {
                launch!(self, RoutedExpertDownDp4a,
                    [dim(args.width.div_ceil(4)), dim(args.batch_routes), 1], 128;
                    args.down_ptrs_addr, args.route_map_addr,
                    p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                    args.projected.pointer(), dim(args.inner), dim(args.width), down_id)
            })
        } else {
            launch!(self, RoutedExpertProjectStrict,
                [dim(args.inner.div_ceil(4)), dim(args.batch_routes), 1], 128;
                args.gate_ptrs_addr, args.route_map_addr,
                args.input.pointer(), args.gates.pointer(),
                dim(args.width), dim(args.inner), dim(args.top_k), gate_id, 0u32)?;
            launch!(self, RoutedExpertProjectStrict,
                [dim(args.inner.div_ceil(4)), dim(args.batch_routes), 1], 128;
                args.up_ptrs_addr, args.route_map_addr,
                args.input.pointer(), args.up.pointer(),
                dim(args.width), dim(args.inner), dim(args.top_k), up_id, 0u32)?;
            self.swiglu(args.gates, args.up, args.batch_routes * args.inner)?;
            launch!(self, RoutedExpertProjectStrict,
                [dim(args.width.div_ceil(4)), dim(args.batch_routes), 1], 128;
                args.down_ptrs_addr, args.route_map_addr,
                args.gates.pointer(), args.projected.pointer(),
                dim(args.inner), dim(args.width), dim(args.top_k), down_id, 1u32)
        }
    }

    /// Weighted reduction of `top_k` routed expert outputs into `output [count, width]`.
    pub(crate) fn routed_expert_reduce(
        &self,
        projected: &Buffer,
        route_weights: &Buffer,
        output: &mut Buffer,
        width: usize,
        count: usize,
        top_k: usize,
    ) -> Result<()> {
        let routes = count * top_k;
        require(
            count > 0
                && top_k > 0
                && width > 0
                && projected.len() >= routes * width
                && route_weights.len() >= routes
                && output.len() >= count * width,
        )?;
        launch!(self, RoutedExpertReduce, grid(count * width, 256), 256;
            projected.pointer(), route_weights.pointer(),
            output.pointer(), dim(width), dim(count), dim(top_k))
    }

    /// Evaluates `count * top_k` routed SwiGLU experts from device pointer tables and
    /// writes the weighted sum into `args.output [count, width]`.
    pub(crate) fn routed_expert_ffn_generic(&self, args: GenericRoutedArgs<'_>) -> Result<()> {
        let routes = args.count * args.top_k;
        require(
            args.gate_ptrs.bytes() >= routes * 8
                && args.up_ptrs.bytes() >= routes * 8
                && args.down_ptrs.bytes() >= routes * 8,
        )?;
        self.routed_expert_ffn_subset(GenericRoutedSubsetArgs {
            gate_kind: args.gate_kind,
            up_kind: args.up_kind,
            down_kind: args.down_kind,
            gate_ptrs_addr: args.gate_ptrs.pointer(),
            up_ptrs_addr: args.up_ptrs.pointer(),
            down_ptrs_addr: args.down_ptrs.pointer(),
            route_map_addr: 0,
            input: args.input,
            gates: args.gates,
            up: args.up,
            projected: args.projected,
            width: args.width,
            inner: args.inner,
            count: args.count,
            top_k: args.top_k,
            batch_routes: routes,
        })?;
        self.routed_expert_reduce(
            args.projected,
            args.route_weights,
            args.output,
            args.width,
            args.count,
            args.top_k,
        )
    }
}
