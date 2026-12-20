//! Low-level CUDA kernel dispatch and pinned scale staging for sigmoid+bias
//! top-K routing and SiTU-activated routed MoE experts.

use super::{
    cache::LayerExpertSpec,
    routed_generic::{
        GenericRoutedGroupedArgs, GenericRoutedSubsetArgs, raw_encoding_id, supports_dp4a_raw,
    },
    transfer::PinnedBuffer,
};
use crate::{
    Result,
    cuda::{
        Cuda,
        device::{
            buffer::Buffer,
            dispatch::{dim, grid, launch, require},
        },
    },
    ops::WeightType,
};

static NEXT_MOE_SCRATCH_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) fn next_moe_scratch_id() -> u64 {
    NEXT_MOE_SCRATCH_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
std::thread_local! {
    static INJECT_INVALID_ROUTE_LAYER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_inject_invalid_route_layer(layer: Option<usize>) {
    INJECT_INVALID_ROUTE_LAYER.set(layer);
}

#[cfg(test)]
pub(super) fn maybe_inject_invalid_route(layer: usize, bad: u32, ids: &Buffer) -> Result<()> {
    if INJECT_INVALID_ROUTE_LAYER.get() == Some(layer) {
        ids.upload_bytes_at(0, &bad.to_ne_bytes())?;
    }
    Ok(())
}

/// Double-buffered pinned host + device F32 scale staging for SiTU routed MoE.
#[derive(Default)]
pub(super) struct ScaleScratch {
    dev: [Option<Buffer>; 2],
    host: [Option<PinnedBuffer>; 2],
    cap: usize,
    pub(super) alloc_id: u64,
    pub(super) tmp_scales: Vec<f32>,
}

impl ScaleScratch {
    pub(super) fn ensure(&mut self, cuda: &Cuda, n: usize) -> Result<()> {
        if self.cap >= n {
            return Ok(());
        }
        let cap = n.next_power_of_two().max(64);
        // Allocate all replacement buffers before mutating `self` (transactional on error).
        let d0 = Buffer::new(&cuda.context, cap * 4, false)?;
        let h0 = PinnedBuffer::new(&cuda.context, cap * 4)?;
        let d1 = Buffer::new(&cuda.context, cap * 4, false)?;
        let h1 = PinnedBuffer::new(&cuda.context, cap * 4)?;
        self.dev = [Some(d0), Some(d1)];
        self.host = [Some(h0), Some(h1)];
        self.cap = cap;
        self.alloc_id = next_moe_scratch_id();
        Ok(())
    }

    pub(super) fn upload_async(&mut self, cuda: &Cuda, slot: usize, scales: &[f32]) -> Result<u64> {
        if scales.is_empty() {
            return Ok(0);
        }
        self.ensure(cuda, scales.len())?;
        let bytes = scales.len() * 4;
        let dst = self.host[slot].as_mut().unwrap().as_mut_slice(0, bytes);
        for (chunk, &val) in dst.chunks_exact_mut(4).zip(scales.iter()) {
            chunk.copy_from_slice(&val.to_ne_bytes());
        }
        let dev_ptr = self.dev[slot].as_ref().unwrap().pointer();
        let src_ptr = self.host[slot].as_ref().unwrap().ptr_at(0);
        cuda.context.api.check(
            unsafe {
                (cuda.context.api.upload_async)(dev_ptr, src_ptr, bytes, std::ptr::null_mut())
            },
            "async upload SiTU route scales",
        )?;
        Ok(dev_ptr)
    }

    pub(super) fn dev_ptr(&self, slot: usize) -> u64 {
        self.dev[slot]
            .as_ref()
            .expect("scale dev initialized")
            .pointer()
    }
}

/// Execution arguments for one layer's sigmoid+bias top-K SiTU MoE pass.
pub(crate) struct SituMoeArgs<'a> {
    pub(crate) layer_idx: usize,
    pub(crate) router_logits: &'a Buffer,
    pub(crate) router_bias: Option<&'a Buffer>,
    pub(crate) gate_up_scales: Option<&'a [f32]>,
    pub(crate) gate_up_scales_dev: Option<&'a Buffer>,
    pub(crate) down_scales_dev: Option<&'a Buffer>,
    pub(crate) input: &'a Buffer,
    pub(crate) output: &'a mut Buffer,
    pub(crate) gates: &'a mut Buffer,
    pub(crate) up: &'a mut Buffer,
    pub(crate) projected: &'a mut Buffer,
    pub(crate) count: usize,
    pub(crate) top_k: usize,
    pub(crate) weights_scale: f32,
    pub(crate) beta1: f32,
    pub(crate) beta2: f32,
    /// Disables the zero-sync device-resident fast path on `Output::State` calls
    /// so host route validation fails explicitly without relying on head logit checks.
    pub(crate) allow_resident_fast: bool,
}

pub(super) fn can_situ_dp4a(cuda: &Cuda, spec: LayerExpertSpec) -> bool {
    cuda.can_use_generic_dp4a(
        spec.gate_kind,
        spec.up_kind,
        spec.down_kind,
        spec.width,
        spec.inner,
    )
}

pub(super) fn can_situ_tc(cuda: &Cuda, spec: LayerExpertSpec) -> bool {
    cuda.can_use_generic_tc(
        spec.gate_kind,
        spec.up_kind,
        spec.down_kind,
        spec.width,
        spec.inner,
    ) && matches!(
        spec.gate_kind,
        WeightType::Nvfp4
            | WeightType::Q8_0
            | WeightType::Q4K
            | WeightType::Iq4Nl
            | WeightType::Iq4Xs
            | WeightType::Iq3S
            | WeightType::Iq3Xxs
    )
}

impl Cuda {
    /// Sigmoid + additive-bias top-K router folding optional per-expert `down_scales`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_sigmoid_bias_topk_routes(
        &self,
        logits: &Buffer,
        bias: Option<&Buffer>,
        down_scales: Option<&Buffer>,
        route_ids: &mut Buffer,
        route_weights: &mut Buffer,
        count: usize,
        num_experts: usize,
        top_k: usize,
        weights_scale: f32,
    ) -> Result<()> {
        require(
            count > 0
                && (1..=256).contains(&num_experts)
                && (1..=16).contains(&top_k)
                && top_k <= num_experts
                && logits.len() >= count * num_experts
                && bias.is_none_or(|b| b.len() >= num_experts)
                && down_scales.is_none_or(|s| s.len() >= num_experts)
                && route_ids.len() >= count * top_k
                && route_weights.len() >= count * top_k
                && weights_scale.is_finite(),
        )?;
        launch!(self, MoeSigmoidBiasTopkRoutes, [dim(count), 1, 1], 256;
            logits.pointer(), bias.map_or(0, Buffer::pointer),
            down_scales.map_or(0, Buffer::pointer),
            route_ids.pointer(), route_weights.pointer(),
            dim(count), dim(num_experts), dim(top_k), weights_scale)
    }

    /// Evaluates `batch_routes` routed SiTU experts (balanced `dp4a` or `strict` F32).
    pub(crate) fn routed_situ_ffn_subset(
        &self,
        args: GenericRoutedSubsetArgs<'_>,
        route_scales_addr: u64,
        beta1: f32,
        beta2: f32,
    ) -> Result<()> {
        if args.batch_routes == 0 {
            return Ok(());
        }
        let gate_id = raw_encoding_id(args.gate_kind)?;
        let up_id = raw_encoding_id(args.up_kind)?;
        let down_id = raw_encoding_id(args.down_kind)?;
        if self.compute == crate::CudaCompute::Balanced
            && args.gate_kind == args.up_kind
            && supports_dp4a_raw(args.gate_kind, args.width)
            && supports_dp4a_raw(args.down_kind, args.inner)
        {
            self.with_q8_1_row_packing(args.input, args.width, args.count, |p| {
                launch!(self, RoutedExpertGateUpSituDp4a,
                    [dim(args.inner.div_ceil(4)), dim(args.batch_routes), 1], 128;
                    args.gate_ptrs_addr, args.up_ptrs_addr, args.route_map_addr,
                    route_scales_addr,
                    p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                    args.gates.pointer(), dim(args.width), dim(args.inner),
                    dim(args.top_k), gate_id, beta1, beta2)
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
            launch!(self, RoutedSituActivate, grid(args.batch_routes * args.inner, 256), 256;
                args.gates.pointer(), args.up.pointer(), route_scales_addr,
                dim(args.batch_routes), dim(args.inner), beta1, beta2)?;
            launch!(self, RoutedExpertProjectStrict,
                [dim(args.width.div_ceil(4)), dim(args.batch_routes), 1], 128;
                args.down_ptrs_addr, args.route_map_addr,
                args.gates.pointer(), args.projected.pointer(),
                dim(args.inner), dim(args.width), dim(args.top_k), down_id, 1u32)
        }
    }

    /// Evaluates expert-bucketed (1..=4 routes/group) balanced `dp4a` SiTU + down.
    pub(crate) fn routed_situ_ffn_dp4a_bucket(
        &self,
        args: GenericRoutedGroupedArgs<'_>,
        group_scales_addr: u64,
        beta1: f32,
        beta2: f32,
    ) -> Result<()> {
        if args.num_groups == 0 || args.batch_routes == 0 {
            return Ok(());
        }
        let gate_id = raw_encoding_id(args.gate_kind)?;
        let down_id = raw_encoding_id(args.down_kind)?;
        self.with_q8_1_row_packing(args.input, args.width, args.count, |p| {
            launch!(self, RoutedExpertBucketGateUpSituDp4a,
                [dim(args.inner.div_ceil(4)), dim(args.num_groups), 1], 128;
                args.gate_ptrs_addr, args.up_ptrs_addr,
                args.group_meta_addr, args.route_map_addr, group_scales_addr,
                p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                args.gates.pointer(), dim(args.width), dim(args.inner),
                dim(args.top_k), gate_id, beta1, beta2)
        })?;
        self.with_q8_1_row_packing(args.gates, args.inner, args.batch_routes, |p| {
            launch!(self, RoutedExpertBucketDownDp4a,
                [dim(args.width.div_ceil(4)), dim(args.num_groups), 1], 128;
                args.down_ptrs_addr, args.group_meta_addr, args.route_map_addr,
                p.digits.pointer(), p.scales.pointer(), p.sums.pointer(),
                args.projected.pointer(), dim(args.inner), dim(args.width), down_id)
        })
    }

    /// Evaluates expert-grouped (1..=64 routes/group) TF32 Tensor-Core SiTU + down.
    pub(crate) fn routed_situ_ffn_tc(
        &self,
        args: GenericRoutedGroupedArgs<'_>,
        group_scales_addr: u64,
        beta1: f32,
        beta2: f32,
    ) -> Result<()> {
        if args.num_groups == 0 || args.batch_routes == 0 {
            return Ok(());
        }
        let gate_id = raw_encoding_id(args.gate_kind)?;
        let up_id = raw_encoding_id(args.up_kind)?;
        let down_id = raw_encoding_id(args.down_kind)?;
        launch!(self, RoutedExpertTcGateUpSitu,
            [dim(args.inner.div_ceil(32)), dim(args.num_groups), 1], 256;
            args.gate_ptrs_addr, args.up_ptrs_addr, args.group_meta_addr,
            args.route_map_addr, group_scales_addr,
            args.input.pointer(), args.gates.pointer(),
            dim(args.width), dim(args.inner), dim(args.top_k),
            gate_id, up_id, beta1, beta2)?;
        launch!(self, RoutedExpertTcDown,
            [dim(args.width.div_ceil(64)), dim(args.num_groups), 1], 256;
            args.down_ptrs_addr, args.group_meta_addr, args.route_map_addr,
            args.gates.pointer(), args.projected.pointer(),
            dim(args.inner), dim(args.width), down_id)
    }

    /// Zero-sync device-side route planner for single-token fully resident MoE layers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_resident_routes(
        &self,
        route_ids: &Buffer,
        route_weights: &mut Buffer,
        pool_base: u64,
        slot_bytes: u64,
        up_off: u64,
        down_off: u64,
        routes: usize,
        num_experts: usize,
        src_scales: Option<&Buffer>,
        gate_ptrs_addr: u64,
        up_ptrs_addr: u64,
        down_ptrs_addr: u64,
        route_map_addr: u64,
        dst_scales_addr: u64,
    ) -> Result<()> {
        require(
            (1..=64).contains(&routes)
                && (1..=256).contains(&num_experts)
                && pool_base != 0
                && slot_bytes > 0
                && up_off < slot_bytes
                && down_off < slot_bytes
                && gate_ptrs_addr != 0
                && up_ptrs_addr != 0
                && down_ptrs_addr != 0
                && route_map_addr != 0
                && route_ids.len() >= routes
                && route_weights.len() >= routes
                && src_scales.is_none_or(|s| s.len() >= num_experts)
                && (src_scales.is_none() || dst_scales_addr != 0),
        )?;
        launch!(self, PlanResidentRoutes, [1, 1, 1], 32;
            route_ids.pointer(), route_weights.pointer(),
            pool_base, slot_bytes, up_off, down_off,
            dim(routes), dim(num_experts),
            src_scales.map_or(0, Buffer::pointer),
            gate_ptrs_addr, up_ptrs_addr, down_ptrs_addr,
            route_map_addr, dst_scales_addr)
    }
}

/// Zero-sync device-side single-token SiTU decode for identity-mapped fully GPU-resident layers.
impl super::cache::DisjointExpertCache {
    pub(crate) fn is_layer_resident_identity(&self, layer_idx: usize) -> bool {
        self.layers
            .get(layer_idx)
            .is_some_and(super::cache::LayerCache::is_fully_resident_identity)
    }

    #[cfg(test)]
    pub(crate) fn invalidate_resident_identity_for_test(&mut self, layer_idx: usize) {
        if let Some(layer) = self.layers.get_mut(layer_idx) {
            layer.resident_identity = false;
        }
    }

    /// Pre-allocates route, metadata, and optional scale buffers before CUDA Graph capture.
    pub(crate) fn prepare_resident_situ_scratch(
        &mut self,
        cuda: &Cuda,
        routes: usize,
        with_gu_scales: bool,
    ) -> Result<()> {
        self.scratch.ensure(cuda, routes)?;
        if with_gu_scales {
            self.situ_scales.ensure(cuda, routes)?;
        }
        Ok(())
    }

    /// Monotonic allocation identities and capacity baked into a captured resident core graph.
    pub(crate) fn resident_situ_scratch_key(
        &self,
        with_gu_scales: bool,
    ) -> Option<(u64, u64, usize)> {
        if self.scratch.alloc_id == 0
            || self.scratch.route_ids.is_none()
            || self.scratch.route_weights.is_none()
            || self.scratch.meta_dev[0].is_none()
        {
            return None;
        }
        let scale_id = if with_gu_scales {
            if self.situ_scales.cap == 0 || self.situ_scales.alloc_id == 0 {
                return None;
            }
            self.situ_scales.alloc_id
        } else {
            0
        };
        Some((self.scratch.alloc_id, scale_id, self.scratch.cap_routes))
    }

    pub(crate) fn resident_stats_snapshot(&self) -> (u64, u64) {
        (self.stats.hits, self.stats.gpu_moe_ns)
    }

    pub(crate) fn restore_resident_stats(&mut self, hits: u64, gpu_moe_ns: u64) {
        self.stats.hits = hits;
        self.stats.gpu_moe_ns = gpu_moe_ns;
    }

    pub(crate) fn record_resident_replay_hits(&mut self, routes: u64) {
        self.stats.hits += routes;
    }
    pub(super) fn try_run_situ_resident_single(
        &mut self,
        cuda: &Cuda,
        args: &mut SituMoeArgs<'_>,
    ) -> Result<bool> {
        let routes = args.count * args.top_k;
        let layer = &self.layers[args.layer_idx];
        if !args.allow_resident_fast
            || args.count != 1
            || routes > 64
            || !layer.is_fully_resident_identity()
            || (args.gate_up_scales.is_some() && args.gate_up_scales_dev.is_none())
        {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let spec = layer.spec;
        let pool_base = layer.gpu_pool.pointer();
        let dst_scales_addr = if args.gate_up_scales_dev.is_some() {
            self.situ_scales.ensure(cuda, routes)?;
            self.situ_scales.dev_ptr(0)
        } else {
            0
        };
        let (rmap_off, _, _) =
            super::route_scratch::RouteScratch::meta_offsets(self.scratch.cap_routes);
        let ptrs_base = self.scratch.meta_dev[0].as_ref().unwrap().pointer();
        let stride = (routes * 8) as u64;
        let (g_addr, u_addr, d_addr) = (ptrs_base, ptrs_base + stride, ptrs_base + 2 * stride);
        let rmap_addr = ptrs_base + rmap_off as u64;
        let r_ids = self.scratch.route_ids.as_ref().unwrap();
        let r_wts = self.scratch.route_weights.as_mut().unwrap();
        cuda.plan_resident_routes(
            r_ids,
            r_wts,
            pool_base,
            spec.slot_bytes() as u64,
            spec.up_offset() as u64,
            spec.down_offset() as u64,
            routes,
            spec.num_experts,
            args.gate_up_scales_dev,
            g_addr,
            u_addr,
            d_addr,
            rmap_addr,
            dst_scales_addr,
        )?;
        cuda.routed_situ_ffn_subset(
            GenericRoutedSubsetArgs {
                gate_kind: spec.gate_kind,
                up_kind: spec.up_kind,
                down_kind: spec.down_kind,
                gate_ptrs_addr: g_addr,
                up_ptrs_addr: u_addr,
                down_ptrs_addr: d_addr,
                route_map_addr: rmap_addr,
                input: args.input,
                gates: args.gates,
                up: args.up,
                projected: args.projected,
                width: spec.width,
                inner: spec.inner,
                count: 1,
                top_k: args.top_k,
                batch_routes: routes,
            },
            dst_scales_addr,
            args.beta1,
            args.beta2,
        )?;
        cuda.routed_expert_reduce(
            args.projected,
            self.scratch.route_weights.as_ref().unwrap(),
            args.output,
            spec.width,
            1,
            args.top_k,
        )?;
        self.stats.gpu_moe_ns += t0.elapsed().as_nanos() as u64;
        self.stats.hits += routes as u64;
        Ok(true)
    }
}
