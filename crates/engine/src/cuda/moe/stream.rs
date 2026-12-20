//! Unified beyond-memory routed MoE execution (`decode` via pipelined GPU LRU
//! cache; `prefill` via expert-bucketed double-buffered H2D streaming slabs).

use super::{
    cache::{DisjointExpertCache, ExpertLoc, LayerExpertSpec},
    dispatch_batch::{dispatch_expert_batch, run_full_gpu_fast},
    routed_generic::{GenericRoutedGroupedArgs, GenericRoutedSubsetArgs},
};
use crate::{
    Error, Result,
    cuda::{Cuda, device::buffer::Buffer},
};

pub(super) use super::route_scratch::RouteScratch;
pub(super) use super::stream_slab::StreamSlabs;

/// Minimum token batch size that triggers expert-bucketed prefill streaming.
const STREAM_PREFILL_MIN_TOKENS: usize = 8;

/// Shared execution arguments for one layer's offloaded routed MoE pass.
pub(crate) struct OffloadMoeArgs<'a> {
    pub(crate) layer_idx: usize,
    pub(crate) router_logits: &'a Buffer,
    pub(crate) input: &'a Buffer,
    pub(crate) output: &'a mut Buffer,
    pub(crate) gates: &'a mut Buffer,
    pub(crate) up: &'a mut Buffer,
    pub(crate) projected: &'a mut Buffer,
    pub(crate) count: usize,
    pub(crate) top_k: usize,
    pub(crate) renorm: bool,
}

impl DisjointExpertCache {
    /// Returns true when `layer_idx` executes entirely on GPU via `run_full_gpu_fast`
    /// (zero host sync, safe to capture inside a CUDA Graph).
    pub(crate) fn is_layer_full_gpu_fast(&self, cuda: &Cuda, layer_idx: usize) -> bool {
        self.layers.get(layer_idx).is_some_and(|l| {
            let s = l.spec;
            l.gpu_slots == s.num_experts
                && cuda.can_use_generic_dp4a(s.gate_kind, s.up_kind, s.down_kind, s.width, s.inner)
        })
    }

    /// Executes routed MoE for `args.count` tokens on `args.layer_idx`:
    /// - Small batches (`count < 8`, decode / MTP verify): pipelined zero-D2H GPU LRU cache.
    /// - Prefill batches (`count >= 8`): expert-bucketed double-buffered H2D streaming
    ///   with grouped 8-token `dp4a` (each cold expert transferred at most once per tile,
    ///   overlapped with GPU compute, zero LRU thrashing).
    pub(crate) fn run_layer_moe(
        &mut self,
        cuda: &Cuda,
        mut args: OffloadMoeArgs<'_>,
    ) -> Result<()> {
        let spec = self.layers[args.layer_idx].spec;
        let routes = args.count * args.top_k;
        self.scratch.ensure(cuda, routes)?;

        let gpu_slots = self.layers[args.layer_idx].gpu_slots;
        let full_gpu_fast = gpu_slots == spec.num_experts
            && routes <= 64
            && cuda.can_use_generic_dp4a(
                spec.gate_kind,
                spec.up_kind,
                spec.down_kind,
                spec.width,
                spec.inner,
            );
        if full_gpu_fast {
            let t0 = std::time::Instant::now();
            let pool_base = self.layers[args.layer_idx].gpu_pool.pointer();
            let res = run_full_gpu_fast(cuda, &mut self.scratch, spec, pool_base, &mut args);
            self.stats.gpu_moe_ns += t0.elapsed().as_nanos() as u64;
            self.stats.hits += routes as u64;
            return res;
        }

        {
            let r_ids = self.scratch.route_ids.as_mut().unwrap();
            let r_wts = self.scratch.route_weights.as_mut().unwrap();
            cuda.moe_topk_routes(
                args.router_logits,
                r_ids,
                r_wts,
                args.count,
                spec.num_experts,
                args.top_k,
                args.renorm,
            )?;
            self.scratch.download_route_ids(cuda, routes)?;
        }
        if gpu_slots == 0
            && !self.layers[args.layer_idx].ram_pool.is_empty()
            && !self.layers[args.layer_idx].ram_pool.is_pinned()
            && args.count <= 4
        {
            let t0 = std::time::Instant::now();
            let pool = self
                .cpu_pool
                .as_mut()
                .ok_or_else(|| Error::device("missing CPU MoE pool for Host-RAM layer"))?;
            let (host_in, host_wts) = pool.buffers(args.count, spec.width, routes);
            args.input.download_f32(host_in)?;
            self.scratch
                .route_weights
                .as_ref()
                .unwrap()
                .download_f32(host_wts)?;
            let out_host = pool.execute_full_ram(
                self.layers[args.layer_idx].ram_pool.as_slice(),
                spec,
                &self.scratch.host_ids,
                args.count,
                args.top_k,
                cuda.is_balanced(),
            );
            args.output.upload_f32(out_host)?;
            self.stats.cpu_moe_ns += t0.elapsed().as_nanos() as u64;
            self.stats.hits += routes as u64;
            return Ok(());
        }
        let use_streaming = gpu_slots < spec.num_experts
            && (gpu_slots == 0 || args.count >= STREAM_PREFILL_MIN_TOKENS || routes > gpu_slots);

        if !use_streaming {
            let t0 = std::time::Instant::now();
            let host_ids = std::mem::take(&mut self.scratch.host_ids);
            let res = self.prepare_layer_routes_overlapped(args.layer_idx, &host_ids);
            self.scratch.host_ids = host_ids;
            let split = res?;
            // Run VRAM-resident HIT routes on `compute_stream` in parallel with async
            // PCIe DMA of cold MISS experts on `copy_stream`. For multi-token speculative
            // verify / small batches (`count >= 2`), bucket routes by unique expert so each
            // quantized weight matrix is read once per expert while staying bit-identical to m=1.
            let use_bucket = args.count >= 2
                && cuda.can_use_generic_dp4a(
                    spec.gate_kind,
                    spec.up_kind,
                    spec.down_kind,
                    spec.width,
                    spec.inner,
                );
            if !split.hit_map.is_empty() {
                self.dispatch_decode_subset(
                    cuda,
                    0,
                    spec,
                    use_bucket,
                    &split.hit_gates,
                    &split.hit_ups,
                    &split.hit_downs,
                    &split.hit_map,
                    &mut args,
                )?;
            }
            if !split.miss_map.is_empty() {
                self.transfer.wait_transfer_on_compute()?;
                self.dispatch_decode_subset(
                    cuda,
                    1,
                    spec,
                    use_bucket,
                    &split.miss_gates,
                    &split.miss_ups,
                    &split.miss_downs,
                    &split.miss_map,
                    &mut args,
                )?;
            }
            let r_wts = self.scratch.route_weights.as_ref().unwrap();
            let res = cuda.routed_expert_reduce(
                args.projected,
                r_wts,
                args.output,
                spec.width,
                args.count,
                args.top_k,
            );
            self.stats.gpu_moe_ns += t0.elapsed().as_nanos() as u64;
            return res;
        }

        let t0 = std::time::Instant::now();
        let res = self.run_layer_prefill_streaming(cuda, args);
        self.stats.prefill_moe_ns += t0.elapsed().as_nanos() as u64;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_decode_subset(
        &mut self,
        cuda: &Cuda,
        slot: usize,
        spec: LayerExpertSpec,
        use_bucket: bool,
        gates_p: &[u64],
        ups_p: &[u64],
        downs_p: &[u64],
        route_map: &[u32],
        args: &mut OffloadMoeArgs<'_>,
    ) -> Result<()> {
        if use_bucket {
            // Group routes by unique expert base address (chunks <= 4) so multi-token
            // speculative verify reads each quantized weight matrix once per expert.
            self.scratch.tmp_gates.clear();
            self.scratch.tmp_ups.clear();
            self.scratch.tmp_downs.clear();
            self.scratch.host_route_map.clear();
            self.scratch.host_group_meta.clear();
            self.scratch.tmp_order.clear();
            self.scratch.tmp_order.extend(0..route_map.len());
            self.scratch.tmp_order.sort_unstable_by_key(|&i| gates_p[i]);
            let mut i = 0;
            let ord_len = self.scratch.tmp_order.len();
            while i < ord_len {
                let key = gates_p[self.scratch.tmp_order[i]];
                let mut end = i + 1;
                while end < ord_len && gates_p[self.scratch.tmp_order[end]] == key {
                    end += 1;
                }
                let mut chunk_start = i;
                while chunk_start < end {
                    let chunk_end = (chunk_start + 4).min(end);
                    let off = self.scratch.host_route_map.len() as u32;
                    for pos in chunk_start..chunk_end {
                        let idx = self.scratch.tmp_order[pos];
                        self.scratch.host_route_map.push(route_map[idx]);
                    }
                    self.scratch.host_group_meta.push(off);
                    self.scratch
                        .host_group_meta
                        .push((chunk_end - chunk_start) as u32);
                    let first = self.scratch.tmp_order[chunk_start];
                    self.scratch.tmp_gates.push(gates_p[first]);
                    self.scratch.tmp_ups.push(ups_p[first]);
                    self.scratch.tmp_downs.push(downs_p[first]);
                    chunk_start = chunk_end;
                }
                i = end;
            }
            if self.scratch.tmp_gates.len() < route_map.len() {
                let g_ptrs = std::mem::take(&mut self.scratch.tmp_gates);
                let u_ptrs = std::mem::take(&mut self.scratch.tmp_ups);
                let d_ptrs = std::mem::take(&mut self.scratch.tmp_downs);
                let rmap = std::mem::take(&mut self.scratch.host_route_map);
                let gmeta = std::mem::take(&mut self.scratch.host_group_meta);
                let num_groups = g_ptrs.len();
                let up = self
                    .scratch
                    .upload_meta_async(cuda, slot, &g_ptrs, &u_ptrs, &d_ptrs, &rmap, &gmeta);
                self.scratch.tmp_gates = g_ptrs;
                self.scratch.tmp_ups = u_ptrs;
                self.scratch.tmp_downs = d_ptrs;
                self.scratch.host_route_map = rmap;
                self.scratch.host_group_meta = gmeta;
                let (g_addr, u_addr, d_addr, rmap_addr, gmeta_addr) = up?;
                return cuda.routed_expert_ffn_dp4a_bucket(GenericRoutedGroupedArgs {
                    gate_kind: spec.gate_kind,
                    up_kind: spec.up_kind,
                    down_kind: spec.down_kind,
                    gate_ptrs_addr: g_addr,
                    up_ptrs_addr: u_addr,
                    down_ptrs_addr: d_addr,
                    group_meta_addr: gmeta_addr,
                    route_map_addr: rmap_addr,
                    input: args.input,
                    gates: args.gates,
                    projected: args.projected,
                    width: spec.width,
                    inner: spec.inner,
                    count: args.count,
                    top_k: args.top_k,
                    num_groups,
                    batch_routes: route_map.len(),
                });
            }
        }
        let (g_addr, u_addr, d_addr, rmap_addr, _) =
            self.scratch
                .upload_meta_async(cuda, slot, gates_p, ups_p, downs_p, route_map, &[])?;
        cuda.routed_expert_ffn_subset(GenericRoutedSubsetArgs {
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
            count: args.count,
            top_k: args.top_k,
            batch_routes: route_map.len(),
        })
    }

    fn run_layer_prefill_streaming(&mut self, cuda: &Cuda, args: OffloadMoeArgs<'_>) -> Result<()> {
        let layer_idx = args.layer_idx;
        let spec = self.layers[layer_idx].spec;
        let slot_bytes = spec.slot_bytes();
        let up_off = spec.up_offset() as u64;
        let down_off = spec.down_offset() as u64;
        let num_experts = spec.num_experts;

        self.ensure_stream_slabs(cuda)?;

        // Bucket all routes by expert ID into Hot (VRAM-resident) vs Cold (needs H2D stream).
        let mut by_expert: Vec<Vec<u32>> = vec![Vec::new(); num_experts];
        for (r_idx, &raw_id) in self.scratch.host_ids.iter().enumerate() {
            let e = raw_id as usize;
            if e >= num_experts {
                return Err(Error::invalid("routed expert id out of range"));
            }
            by_expert[e].push(r_idx as u32);
        }

        let use_grouped = cuda.can_use_generic_dp4a(
            spec.gate_kind,
            spec.up_kind,
            spec.down_kind,
            spec.width,
            spec.inner,
        );

        let mut hot_experts: Vec<(u64, usize)> = Vec::new();
        let mut cold_experts: Vec<usize> = Vec::new();
        {
            let layer = &self.layers[layer_idx];
            let pool_ptr = layer.gpu_pool.pointer();
            for (e, r_list) in by_expert.iter().enumerate() {
                if r_list.is_empty() {
                    continue;
                }
                match layer.location[e] {
                    ExpertLoc::Gpu(slot) => {
                        self.stats.hits += 1;
                        let base = pool_ptr + (slot as usize * slot_bytes) as u64;
                        hot_experts.push((base, e));
                    }
                    ExpertLoc::Ram(_) | ExpertLoc::Disk => {
                        self.stats.misses += 1;
                        cold_experts.push(e);
                    }
                }
            }
        }

        // `download_ids` synchronized the default stream at entry, so both slabs are idle.
        self.stream_slabs.as_mut().unwrap().armed = [false, false];
        let max_batch = self.stream_slabs.as_ref().unwrap().batch_experts;
        let batch_experts = if args.count <= 4 && cold_experts.len() > 1 {
            cold_experts.len().div_ceil(2).clamp(1, max_batch)
        } else {
            max_batch
        };
        let num_batches = cold_experts.len().div_ceil(batch_experts);

        // Queue Cold Batch 0 into Slab 0 BEFORE launching Hot GPU work so H2D overlaps Hot compute!
        if num_batches > 0 {
            let end = batch_experts.min(cold_experts.len());
            self.queue_cold_slab(layer_idx, 0, &cold_experts[..end])?;
        }

        let mut batch_gates = Vec::new();
        let mut batch_ups = Vec::new();
        let mut batch_downs = Vec::new();

        // Execute all Hot VRAM-resident experts on the default compute stream using meta slot 1.
        if !hot_experts.is_empty() {
            dispatch_expert_batch(
                cuda,
                &mut self.scratch,
                1,
                spec,
                up_off,
                down_off,
                use_grouped,
                &hot_experts,
                &by_expert,
                &mut batch_gates,
                &mut batch_ups,
                &mut batch_downs,
                args.input,
                args.gates,
                args.up,
                args.projected,
                args.count,
                args.top_k,
            )?;
            self.transfer.record_slab_compute_done(1)?;
            self.stream_slabs.as_mut().unwrap().armed[1] = true;
        }

        // Double-buffered ping-pong across Cold Batches 0..num_batches.
        let mut cold_batch: Vec<(u64, usize)> = Vec::with_capacity(batch_experts);
        for b in 0..num_batches {
            let cur = b & 1;
            let next = cur ^ 1;
            let start = b * batch_experts;
            let end = (start + batch_experts).min(cold_experts.len());

            if b + 1 < num_batches {
                let n_start = (b + 1) * batch_experts;
                let n_end = (n_start + batch_experts).min(cold_experts.len());
                self.queue_cold_slab(layer_idx, next, &cold_experts[n_start..n_end])?;
            }

            let (slab_ptr, slab_stride, cur_armed) = {
                let slabs = self.stream_slabs.as_ref().unwrap();
                (
                    slabs.slabs[cur].pointer(),
                    slabs.slot_stride,
                    slabs.armed[cur],
                )
            };
            if cur_armed {
                self.transfer.wait_slab_compute_host(cur)?;
            }
            cold_batch.clear();
            for (local_slot, &e) in cold_experts[start..end].iter().enumerate() {
                cold_batch.push((slab_ptr + (local_slot * slab_stride) as u64, e));
            }
            self.transfer.compute_wait_slab_transfer(cur)?;
            dispatch_expert_batch(
                cuda,
                &mut self.scratch,
                cur,
                spec,
                up_off,
                down_off,
                use_grouped,
                &cold_batch,
                &by_expert,
                &mut batch_gates,
                &mut batch_ups,
                &mut batch_downs,
                args.input,
                args.gates,
                args.up,
                args.projected,
                args.count,
                args.top_k,
            )?;
            self.transfer.record_slab_compute_done(cur)?;
            self.stream_slabs.as_mut().unwrap().armed[cur] = true;
        }

        let r_wts = self.scratch.route_weights.as_ref().unwrap();
        cuda.routed_expert_reduce(
            args.projected,
            r_wts,
            args.output,
            spec.width,
            args.count,
            args.top_k,
        )?;
        if args.count >= 32 {
            super::load_ram::warm_prefill_lru(
                &mut self.layers[layer_idx],
                &mut self.transfer,
                &mut self.stats,
                &mut self.tick,
                &by_expert,
                &cold_experts,
                super::cache::select_lru_victim,
            )?;
        }
        Ok(())
    }
}

impl Drop for DisjointExpertCache {
    fn drop(&mut self) {
        if std::env::var_os("INFERENCE_MOE_STATS").is_some() {
            let s = self.stats;
            let total = (s.hits + s.misses).max(1);
            eprintln!(
                "MOE_CACHE_STATS hits={} misses={} ({:.1}% hit) ev={} h2d={:.1}MB disk={:.1}MB cold={:.1}ms cpu_moe={:.1}ms gpu_moe={:.1}ms prefill_moe={:.1}ms",
                s.hits,
                s.misses,
                100.0 * s.hits as f64 / total as f64,
                s.evictions,
                s.h2d_bytes as f64 / 1048576.0,
                s.disk_read_bytes as f64 / 1048576.0,
                s.cold_read_ns as f64 / 1e6,
                s.cpu_moe_ns as f64 / 1e6,
                s.gpu_moe_ns as f64 / 1e6,
                s.prefill_moe_ns as f64 / 1e6,
            );
        }
    }
}
