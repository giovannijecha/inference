//! Batched and grouped expert FFN dispatch helpers shared by
//! `DisjointExpertCache` decode and prefill paths.

use super::{
    cache::{ExpertLoc, LayerDiskBacking, LayerExpertSpec},
    route_scratch::RouteScratch,
    routed_generic::{GenericRoutedGroupedArgs, GenericRoutedSubsetArgs},
};
use crate::{
    Error, Result,
    cuda::{Cuda, device::buffer::Buffer},
};

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_expert_batch(
    cuda: &Cuda,
    scratch: &mut RouteScratch,
    meta_slot: usize,
    spec: LayerExpertSpec,
    up_off: u64,
    down_off: u64,
    use_grouped: bool,
    experts: &[(u64, usize)],
    by_expert: &[Vec<u32>],
    gates_p: &mut Vec<u64>,
    ups_p: &mut Vec<u64>,
    downs_p: &mut Vec<u64>,
    input: &Buffer,
    gates: &mut Buffer,
    up: &mut Buffer,
    projected: &mut Buffer,
    count: usize,
    top_k: usize,
) -> Result<()> {
    gates_p.clear();
    ups_p.clear();
    downs_p.clear();
    scratch.host_route_map.clear();
    scratch.host_group_meta.clear();

    if use_grouped {
        let use_tc = count * top_k >= spec.num_experts * 4
            && !experts.is_empty()
            && cuda.can_use_generic_tc(
                spec.gate_kind,
                spec.up_kind,
                spec.down_kind,
                spec.width,
                spec.inner,
            );
        let chunk_size = if use_tc { 64 } else { 4 };
        for &(base, e) in experts {
            for chunk in by_expert[e].chunks(chunk_size) {
                let off = scratch.host_route_map.len() as u32;
                scratch.host_route_map.extend_from_slice(chunk);
                scratch.host_group_meta.push(off);
                scratch.host_group_meta.push(chunk.len() as u32);
                gates_p.push(base);
                ups_p.push(base + up_off);
                downs_p.push(base + down_off);
            }
        }
        let num_groups = gates_p.len();
        let batch_routes = scratch.host_route_map.len();
        if num_groups == 0 {
            return Ok(());
        }
        let rmap = std::mem::take(&mut scratch.host_route_map);
        let gmeta = std::mem::take(&mut scratch.host_group_meta);
        let upload_res =
            scratch.upload_meta_async(cuda, meta_slot, gates_p, ups_p, downs_p, &rmap, &gmeta);
        scratch.host_route_map = rmap;
        scratch.host_group_meta = gmeta;
        let (g_addr, u_addr, d_addr, rmap_addr, gmeta_addr) = upload_res?;
        let grouped_args = GenericRoutedGroupedArgs {
            gate_kind: spec.gate_kind,
            up_kind: spec.up_kind,
            down_kind: spec.down_kind,
            gate_ptrs_addr: g_addr,
            up_ptrs_addr: u_addr,
            down_ptrs_addr: d_addr,
            group_meta_addr: gmeta_addr,
            route_map_addr: rmap_addr,
            input,
            gates,
            projected,
            width: spec.width,
            inner: spec.inner,
            count,
            top_k,
            num_groups,
            batch_routes,
        };
        if use_tc {
            cuda.routed_expert_ffn_tc(grouped_args)
        } else {
            cuda.routed_expert_ffn_grouped(grouped_args)
        }
    } else {
        for &(base, e) in experts {
            for &r in &by_expert[e] {
                gates_p.push(base);
                ups_p.push(base + up_off);
                downs_p.push(base + down_off);
                scratch.host_route_map.push(r);
            }
        }
        let batch_routes = scratch.host_route_map.len();
        if batch_routes == 0 {
            return Ok(());
        }
        let rmap = std::mem::take(&mut scratch.host_route_map);
        let upload_res =
            scratch.upload_meta_async(cuda, meta_slot, gates_p, ups_p, downs_p, &rmap, &[]);
        scratch.host_route_map = rmap;
        let (g_addr, u_addr, d_addr, rmap_addr, _) = upload_res?;
        cuda.routed_expert_ffn_subset(GenericRoutedSubsetArgs {
            gate_kind: spec.gate_kind,
            up_kind: spec.up_kind,
            down_kind: spec.down_kind,
            gate_ptrs_addr: g_addr,
            up_ptrs_addr: u_addr,
            down_ptrs_addr: d_addr,
            route_map_addr: rmap_addr,
            input,
            gates,
            up,
            projected,
            width: spec.width,
            inner: spec.inner,
            count,
            top_k,
            batch_routes,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_cold_into_stage(
    spec: LayerExpertSpec,
    up_off: usize,
    down_off: usize,
    disk: Option<&LayerDiskBacking>,
    ram_pool: &[u8],
    location: &[ExpertLoc],
    validated: &[bool],
    expert: usize,
    stage: &mut [u8],
) -> Result<()> {
    match location[expert] {
        ExpertLoc::Disk => {
            let disk = disk.ok_or_else(|| Error::device("missing disk backing for cold expert"))?;
            let (g_part, rest) = stage.split_at_mut(up_off);
            let (u_part, d_part) = rest.split_at_mut(down_off - up_off);
            if validated[expert] {
                disk.gate
                    .read_expert_bytes_raw(expert, &mut g_part[..spec.gate_bytes])?;
                disk.up
                    .read_expert_bytes_raw(expert, &mut u_part[..spec.up_bytes])?;
                disk.down
                    .read_expert_bytes_raw(expert, &mut d_part[..spec.down_bytes])?;
            } else {
                disk.gate
                    .read_expert_bytes(expert, &mut g_part[..spec.gate_bytes])?;
                disk.up
                    .read_expert_bytes(expert, &mut u_part[..spec.up_bytes])?;
                disk.down
                    .read_expert_bytes(expert, &mut d_part[..spec.down_bytes])?;
            }
            Ok(())
        }
        ExpertLoc::Ram(r) => {
            let slot_bytes = spec.slot_bytes();
            let r_idx = r as usize;
            stage[..slot_bytes]
                .copy_from_slice(&ram_pool[r_idx * slot_bytes..(r_idx + 1) * slot_bytes]);
            Ok(())
        }
        ExpertLoc::Gpu(_) => Err(Error::device("cold load requested for GPU-resident expert")),
    }
}

/// Reads a batch of disk-backed cold experts in parallel across up to 4 threads
/// into disjoint pinned staging slices.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_cold_batch_parallel(
    spec: LayerExpertSpec,
    up_off: usize,
    down_off: usize,
    disk: &LayerDiskBacking,
    validated: &[bool],
    experts: &[usize],
    slices: &mut [&mut [u8]],
) -> Result<()> {
    let n = experts.len();
    debug_assert_eq!(n, slices.len());
    let workers = n.min(4);
    if workers <= 1 {
        for (&e, stage) in experts.iter().zip(slices.iter_mut()) {
            read_cold_into_stage(
                spec,
                up_off,
                down_off,
                Some(disk),
                &[],
                &vec![ExpertLoc::Disk; spec.num_experts],
                validated,
                e,
                stage,
            )?;
        }
        return Ok(());
    }
    let chunk_size = n.div_ceil(workers);
    let mut results: Vec<Result<()>> = (0..workers).map(|_| Ok(())).collect();
    std::thread::scope(|scope| {
        let mut exp_rem = experts;
        let mut sl_rem = slices;
        for res_slot in &mut results {
            let take = chunk_size.min(exp_rem.len());
            if take == 0 {
                break;
            }
            let (e_part, e_next) = exp_rem.split_at(take);
            let (s_part, s_next) = sl_rem.split_at_mut(take);
            exp_rem = e_next;
            sl_rem = s_next;
            scope.spawn(move || {
                for (&e, stage) in e_part.iter().zip(s_part.iter_mut()) {
                    let (g_part, rest) = stage.split_at_mut(up_off);
                    let (u_part, d_part) = rest.split_at_mut(down_off - up_off);
                    let r = if validated[e] {
                        disk.gate
                            .read_expert_bytes_raw(e, &mut g_part[..spec.gate_bytes])
                            .and_then(|()| {
                                disk.up
                                    .read_expert_bytes_raw(e, &mut u_part[..spec.up_bytes])
                            })
                            .and_then(|()| {
                                disk.down
                                    .read_expert_bytes_raw(e, &mut d_part[..spec.down_bytes])
                            })
                    } else {
                        disk.gate
                            .read_expert_bytes(e, &mut g_part[..spec.gate_bytes])
                            .and_then(|()| {
                                disk.up.read_expert_bytes(e, &mut u_part[..spec.up_bytes])
                            })
                            .and_then(|()| {
                                disk.down
                                    .read_expert_bytes(e, &mut d_part[..spec.down_bytes])
                            })
                    };
                    if let Err(err) = r {
                        *res_slot = Err(err);
                        return;
                    }
                }
            });
        }
    });
    for r in results {
        r?;
    }
    Ok(())
}

/// Zero-sync device-side fast path for fully GPU-resident MoE layers (`routes <= 64`):
/// builds expert pointers and group metadata directly on the GPU, avoiding `route_ids` D2H.
pub(super) fn run_full_gpu_fast(
    cuda: &Cuda,
    scratch: &mut RouteScratch,
    spec: LayerExpertSpec,
    pool_base: u64,
    args: &mut super::stream::OffloadMoeArgs<'_>,
) -> Result<()> {
    let routes = args.count * args.top_k;
    let r_ids = scratch.route_ids.as_mut().unwrap();
    let r_wts = scratch.route_weights.as_mut().unwrap();
    cuda.moe_topk_routes(
        args.router_logits,
        r_ids,
        r_wts,
        args.count,
        spec.num_experts,
        args.top_k,
        args.renorm,
    )?;
    let (rmap_off, gmeta_off, _) = RouteScratch::meta_offsets(scratch.cap_routes);
    let ptrs_base = scratch.meta_dev[0].as_ref().unwrap().pointer();
    let stride = (routes * 8) as u64;
    let (g_addr, u_addr, d_addr) = (ptrs_base, ptrs_base + stride, ptrs_base + 2 * stride);
    let rmap_addr = ptrs_base + rmap_off as u64;
    let gmeta_addr = ptrs_base + gmeta_off as u64;
    cuda.plan_full_gpu_routes(
        scratch.route_ids.as_ref().unwrap(),
        pool_base,
        spec.slot_bytes() as u64,
        spec.up_offset() as u64,
        spec.down_offset() as u64,
        routes,
        g_addr,
        u_addr,
        d_addr,
        gmeta_addr,
        rmap_addr,
    )?;
    if args.count == 1 {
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
            batch_routes: routes,
        })?;
    } else {
        cuda.routed_expert_ffn_dp4a_bucket(GenericRoutedGroupedArgs {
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
            num_groups: routes,
            batch_routes: routes,
        })?;
    }
    cuda.routed_expert_reduce(
        args.projected,
        scratch.route_weights.as_ref().unwrap(),
        args.output,
        spec.width,
        args.count,
        args.top_k,
    )
}
