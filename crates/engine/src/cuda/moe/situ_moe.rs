//! Offloaded GPU LRU + double-buffered streaming scheduler for sigmoid+bias
//! top-K SiTU routed MoE experts (reusing `DisjointExpertCache` pools & slabs).

#[cfg(test)]
#[path = "situ_tests.rs"]
mod tests;

use super::{
    cache::{DisjointExpertCache, ExpertLoc, LayerExpertSpec},
    routed_generic::{GenericRoutedGroupedArgs, GenericRoutedSubsetArgs},
    situ_kernels::{can_situ_dp4a, can_situ_tc},
};
use crate::{Error, Result, cuda::Cuda};

pub(super) use super::situ_kernels::ScaleScratch;
pub(crate) use super::situ_kernels::SituMoeArgs;

const STREAM_PREFILL_MIN_TOKENS: usize = 8;

struct StagedSituMeta {
    gate_ptrs: u64,
    up_ptrs: u64,
    down_ptrs: u64,
    route_map: u64,
    group_meta: u64,
    scales: u64,
    num_groups: usize,
    batch_routes: usize,
}

impl DisjointExpertCache {
    /// Executes sigmoid+bias top-K SiTU routed MoE over GPU LRU / pinned RAM / streaming slabs.
    pub(crate) fn run_layer_moe_situ(
        &mut self,
        cuda: &Cuda,
        mut args: SituMoeArgs<'_>,
    ) -> Result<()> {
        let spec = self.layers[args.layer_idx].spec;
        let routes = args.count * args.top_k;
        self.scratch.ensure(cuda, routes)?;
        {
            let r_ids = self.scratch.route_ids.as_mut().unwrap();
            let r_wts = self.scratch.route_weights.as_mut().unwrap();
            cuda.moe_sigmoid_bias_topk_routes(
                args.router_logits,
                args.router_bias,
                args.down_scales_dev,
                r_ids,
                r_wts,
                args.count,
                spec.num_experts,
                args.top_k,
                args.weights_scale,
            )?;
        }
        #[cfg(test)]
        super::situ_kernels::maybe_inject_invalid_route(
            args.layer_idx,
            spec.num_experts as u32,
            self.scratch.route_ids.as_ref().unwrap(),
        )?;
        if self.try_run_situ_resident_single(cuda, &mut args)? {
            return Ok(());
        }
        self.scratch.download_route_ids(cuda, routes)?;

        let gpu_slots = self.layers[args.layer_idx].gpu_slots;
        let use_streaming = (gpu_slots < spec.num_experts
            && (gpu_slots == 0 || args.count >= STREAM_PREFILL_MIN_TOKENS || routes > gpu_slots))
            || (gpu_slots == spec.num_experts
                && args.count * args.top_k >= spec.num_experts * 4
                && can_situ_tc(cuda, spec));

        if !use_streaming {
            let t0 = std::time::Instant::now();
            let host_ids = std::mem::take(&mut self.scratch.host_ids);
            let res = self.prepare_layer_routes_overlapped(args.layer_idx, &host_ids);
            self.scratch.host_ids = host_ids;
            let split = res?;
            let use_bucket = args.count >= 2 && can_situ_dp4a(cuda, spec);
            if !split.hit_map.is_empty() {
                self.dispatch_situ_decode_subset(
                    cuda,
                    0,
                    spec,
                    use_bucket,
                    (&split.hit_gates, &split.hit_ups, &split.hit_downs),
                    &split.hit_map,
                    &mut args,
                )?;
            }
            if !split.miss_map.is_empty() {
                self.transfer.wait_transfer_on_compute()?;
                self.dispatch_situ_decode_subset(
                    cuda,
                    1,
                    spec,
                    use_bucket,
                    (&split.miss_gates, &split.miss_ups, &split.miss_downs),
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
        let res = self.run_situ_prefill_streaming(cuda, args);
        self.stats.prefill_moe_ns += t0.elapsed().as_nanos() as u64;
        res
    }

    fn flush_staged_situ(
        &mut self,
        cuda: &Cuda,
        slot: usize,
        with_gmeta: bool,
    ) -> Result<StagedSituMeta> {
        let g_p = std::mem::take(&mut self.scratch.tmp_gates);
        let u_p = std::mem::take(&mut self.scratch.tmp_ups);
        let d_p = std::mem::take(&mut self.scratch.tmp_downs);
        let rmap = std::mem::take(&mut self.scratch.host_route_map);
        let gmeta = std::mem::take(&mut self.scratch.host_group_meta);
        let scales = std::mem::take(&mut self.situ_scales.tmp_scales);
        let n_grp = g_p.len();
        let n_rt = rmap.len();
        let gm_slice = if with_gmeta { gmeta.as_slice() } else { &[] };
        let up = self
            .scratch
            .upload_meta_async(cuda, slot, &g_p, &u_p, &d_p, &rmap, gm_slice);
        let sc = self.situ_scales.upload_async(cuda, slot, &scales);
        self.scratch.tmp_gates = g_p;
        self.scratch.tmp_ups = u_p;
        self.scratch.tmp_downs = d_p;
        self.scratch.host_route_map = rmap;
        self.scratch.host_group_meta = gmeta;
        self.situ_scales.tmp_scales = scales;
        let (gate_ptrs, up_ptrs, down_ptrs, route_map, group_meta) = up?;
        Ok(StagedSituMeta {
            gate_ptrs,
            up_ptrs,
            down_ptrs,
            route_map,
            group_meta,
            scales: sc?,
            num_groups: n_grp,
            batch_routes: n_rt,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_situ_decode_subset(
        &mut self,
        cuda: &Cuda,
        slot: usize,
        spec: LayerExpertSpec,
        use_bucket: bool,
        ptrs: (&[u64], &[u64], &[u64]),
        route_map: &[u32],
        args: &mut SituMoeArgs<'_>,
    ) -> Result<()> {
        let (gates_p, ups_p, downs_p) = ptrs;
        if use_bucket {
            self.scratch.tmp_gates.clear();
            self.scratch.tmp_ups.clear();
            self.scratch.tmp_downs.clear();
            self.scratch.host_route_map.clear();
            self.scratch.host_group_meta.clear();
            self.situ_scales.tmp_scales.clear();
            self.scratch.tmp_order.clear();
            self.scratch.tmp_order.extend(0..route_map.len());
            self.scratch.tmp_order.sort_unstable_by_key(|&i| gates_p[i]);
            let ord_len = self.scratch.tmp_order.len();
            let mut i = 0;
            while i < ord_len {
                let key = gates_p[self.scratch.tmp_order[i]];
                let mut end = i + 1;
                while end < ord_len && gates_p[self.scratch.tmp_order[end]] == key {
                    end += 1;
                }
                let mut c0 = i;
                while c0 < end {
                    let c1 = (c0 + 4).min(end);
                    let off = self.scratch.host_route_map.len() as u32;
                    for pos in c0..c1 {
                        self.scratch
                            .host_route_map
                            .push(route_map[self.scratch.tmp_order[pos]]);
                    }
                    self.scratch.host_group_meta.push(off);
                    self.scratch.host_group_meta.push((c1 - c0) as u32);
                    let first = self.scratch.tmp_order[c0];
                    self.scratch.tmp_gates.push(gates_p[first]);
                    self.scratch.tmp_ups.push(ups_p[first]);
                    self.scratch.tmp_downs.push(downs_p[first]);
                    if let Some(gs) = args.gate_up_scales {
                        let eid = self.scratch.host_ids[route_map[first] as usize] as usize;
                        self.situ_scales.tmp_scales.push(gs[eid]);
                    }
                    c0 = c1;
                }
                i = end;
            }
            if self.scratch.tmp_gates.len() < route_map.len() {
                let m = self.flush_staged_situ(cuda, slot, true)?;
                return cuda.routed_situ_ffn_dp4a_bucket(
                    GenericRoutedGroupedArgs {
                        gate_kind: spec.gate_kind,
                        up_kind: spec.up_kind,
                        down_kind: spec.down_kind,
                        gate_ptrs_addr: m.gate_ptrs,
                        up_ptrs_addr: m.up_ptrs,
                        down_ptrs_addr: m.down_ptrs,
                        group_meta_addr: m.group_meta,
                        route_map_addr: m.route_map,
                        input: args.input,
                        gates: args.gates,
                        projected: args.projected,
                        width: spec.width,
                        inner: spec.inner,
                        count: args.count,
                        top_k: args.top_k,
                        num_groups: m.num_groups,
                        batch_routes: m.batch_routes,
                    },
                    m.scales,
                    args.beta1,
                    args.beta2,
                );
            }
        }
        let sca = if let Some(gs) = args.gate_up_scales {
            let mut scales = std::mem::take(&mut self.situ_scales.tmp_scales);
            scales.clear();
            for &r in route_map {
                scales.push(gs[self.scratch.host_ids[r as usize] as usize]);
            }
            let res = self.situ_scales.upload_async(cuda, slot, &scales);
            self.situ_scales.tmp_scales = scales;
            res?
        } else {
            0
        };
        let (ga, ua, da, rma, _) =
            self.scratch
                .upload_meta_async(cuda, slot, gates_p, ups_p, downs_p, route_map, &[])?;
        cuda.routed_situ_ffn_subset(
            GenericRoutedSubsetArgs {
                gate_kind: spec.gate_kind,
                up_kind: spec.up_kind,
                down_kind: spec.down_kind,
                gate_ptrs_addr: ga,
                up_ptrs_addr: ua,
                down_ptrs_addr: da,
                route_map_addr: rma,
                input: args.input,
                gates: args.gates,
                up: args.up,
                projected: args.projected,
                width: spec.width,
                inner: spec.inner,
                count: args.count,
                top_k: args.top_k,
                batch_routes: route_map.len(),
            },
            sca,
            args.beta1,
            args.beta2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_situ_stream_batch(
        &mut self,
        cuda: &Cuda,
        slot: usize,
        spec: LayerExpertSpec,
        experts: &[(u64, usize)],
        by_expert: &[Vec<u32>],
        args: &mut SituMoeArgs<'_>,
    ) -> Result<()> {
        let up_off = spec.up_offset() as u64;
        let down_off = spec.down_offset() as u64;
        let use_dp4a = can_situ_dp4a(cuda, spec);
        let use_tc = args.count * args.top_k >= spec.num_experts * 4 && can_situ_tc(cuda, spec);
        self.scratch.tmp_gates.clear();
        self.scratch.tmp_ups.clear();
        self.scratch.tmp_downs.clear();
        self.scratch.host_route_map.clear();
        self.scratch.host_group_meta.clear();
        self.situ_scales.tmp_scales.clear();

        if use_dp4a {
            let chunk = if use_tc { 64 } else { 4 };
            for &(base, e) in experts {
                for ch in by_expert[e].chunks(chunk) {
                    let off = self.scratch.host_route_map.len() as u32;
                    self.scratch.host_route_map.extend_from_slice(ch);
                    self.scratch.host_group_meta.push(off);
                    self.scratch.host_group_meta.push(ch.len() as u32);
                    self.scratch.tmp_gates.push(base);
                    self.scratch.tmp_ups.push(base + up_off);
                    self.scratch.tmp_downs.push(base + down_off);
                    if let Some(gs) = args.gate_up_scales {
                        self.situ_scales.tmp_scales.push(gs[e]);
                    }
                }
            }
            if self.scratch.tmp_gates.is_empty() {
                return Ok(());
            }
            let m = self.flush_staged_situ(cuda, slot, true)?;
            let grouped = GenericRoutedGroupedArgs {
                gate_kind: spec.gate_kind,
                up_kind: spec.up_kind,
                down_kind: spec.down_kind,
                gate_ptrs_addr: m.gate_ptrs,
                up_ptrs_addr: m.up_ptrs,
                down_ptrs_addr: m.down_ptrs,
                group_meta_addr: m.group_meta,
                route_map_addr: m.route_map,
                input: args.input,
                gates: args.gates,
                projected: args.projected,
                width: spec.width,
                inner: spec.inner,
                count: args.count,
                top_k: args.top_k,
                num_groups: m.num_groups,
                batch_routes: m.batch_routes,
            };
            if use_tc {
                cuda.routed_situ_ffn_tc(grouped, m.scales, args.beta1, args.beta2)
            } else {
                cuda.routed_situ_ffn_dp4a_bucket(grouped, m.scales, args.beta1, args.beta2)
            }
        } else {
            for &(base, e) in experts {
                for &r in &by_expert[e] {
                    self.scratch.tmp_gates.push(base);
                    self.scratch.tmp_ups.push(base + up_off);
                    self.scratch.tmp_downs.push(base + down_off);
                    self.scratch.host_route_map.push(r);
                    if let Some(gs) = args.gate_up_scales {
                        self.situ_scales.tmp_scales.push(gs[e]);
                    }
                }
            }
            if self.scratch.host_route_map.is_empty() {
                return Ok(());
            }
            let m = self.flush_staged_situ(cuda, slot, false)?;
            cuda.routed_situ_ffn_subset(
                GenericRoutedSubsetArgs {
                    gate_kind: spec.gate_kind,
                    up_kind: spec.up_kind,
                    down_kind: spec.down_kind,
                    gate_ptrs_addr: m.gate_ptrs,
                    up_ptrs_addr: m.up_ptrs,
                    down_ptrs_addr: m.down_ptrs,
                    route_map_addr: m.route_map,
                    input: args.input,
                    gates: args.gates,
                    up: args.up,
                    projected: args.projected,
                    width: spec.width,
                    inner: spec.inner,
                    count: args.count,
                    top_k: args.top_k,
                    batch_routes: m.batch_routes,
                },
                m.scales,
                args.beta1,
                args.beta2,
            )
        }
    }

    fn run_situ_prefill_streaming(&mut self, cuda: &Cuda, mut args: SituMoeArgs<'_>) -> Result<()> {
        let layer_idx = args.layer_idx;
        let spec = self.layers[layer_idx].spec;
        let slot_bytes = spec.slot_bytes();
        let num_experts = spec.num_experts;
        let mut by_expert: Vec<Vec<u32>> = vec![Vec::new(); num_experts];
        for (r_idx, &raw_id) in self.scratch.host_ids.iter().enumerate() {
            let e = raw_id as usize;
            if e >= num_experts {
                return Err(Error::invalid("routed expert id out of range"));
            }
            by_expert[e].push(r_idx as u32);
        }
        let (mut hot, mut cold) = (Vec::new(), Vec::new());
        {
            let layer = &self.layers[layer_idx];
            let pool_ptr = layer.gpu_pool.pointer();
            for (e, list) in by_expert.iter().enumerate() {
                if list.is_empty() {
                    continue;
                }
                match layer.location[e] {
                    ExpertLoc::Gpu(slot) => {
                        self.stats.hits += 1;
                        hot.push((pool_ptr + (slot as usize * slot_bytes) as u64, e));
                    }
                    ExpertLoc::Ram(_) | ExpertLoc::Disk => {
                        self.stats.misses += 1;
                        cold.push(e);
                    }
                }
            }
        }
        if cold.is_empty() {
            if !hot.is_empty() {
                self.dispatch_situ_stream_batch(cuda, 1, spec, &hot, &by_expert, &mut args)?;
            }
            let r_wts = self.scratch.route_weights.as_ref().unwrap();
            return cuda.routed_expert_reduce(
                args.projected,
                r_wts,
                args.output,
                spec.width,
                args.count,
                args.top_k,
            );
        }
        self.ensure_stream_slabs(cuda)?;
        self.stream_slabs.as_mut().unwrap().armed = [false, false];
        let max_batch = self.stream_slabs.as_ref().unwrap().batch_experts;
        let batch_e = if args.count <= 4 && cold.len() > 1 {
            cold.len().div_ceil(2).clamp(1, max_batch)
        } else {
            max_batch
        };
        let num_batches = cold.len().div_ceil(batch_e);
        if num_batches > 0 {
            self.queue_cold_slab(layer_idx, 0, &cold[..batch_e.min(cold.len())])?;
        }
        if !hot.is_empty() {
            self.dispatch_situ_stream_batch(cuda, 1, spec, &hot, &by_expert, &mut args)?;
            self.transfer.record_slab_compute_done(1)?;
            self.stream_slabs.as_mut().unwrap().armed[1] = true;
        }
        let mut cold_batch = Vec::with_capacity(batch_e);
        for b in 0..num_batches {
            let (cur, next) = (b & 1, (b & 1) ^ 1);
            let (start, end) = (b * batch_e, ((b + 1) * batch_e).min(cold.len()));
            if b + 1 < num_batches {
                let ns = (b + 1) * batch_e;
                self.queue_cold_slab(layer_idx, next, &cold[ns..(ns + batch_e).min(cold.len())])?;
            }
            let (slab_ptr, slab_stride, armed) = {
                let s = self.stream_slabs.as_ref().unwrap();
                (s.slabs[cur].pointer(), s.slot_stride, s.armed[cur])
            };
            if armed {
                self.transfer.wait_slab_compute_host(cur)?;
            }
            cold_batch.clear();
            for (local_slot, &e) in cold[start..end].iter().enumerate() {
                cold_batch.push((slab_ptr + (local_slot * slab_stride) as u64, e));
            }
            self.transfer.compute_wait_slab_transfer(cur)?;
            self.dispatch_situ_stream_batch(cuda, cur, spec, &cold_batch, &by_expert, &mut args)?;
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
                &cold,
                super::cache::select_lru_victim,
            )?;
        }
        Ok(())
    }
}
