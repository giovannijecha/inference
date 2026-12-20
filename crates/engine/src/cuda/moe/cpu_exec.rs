//! Persistent zero-lock multicore CPU execution engine for Host-RAM MoE layers
//! (`FullRam`, `count <= 4`). Executes only unique active experts directly out
//! of `ram_pool` across `min(16, cores)` threads using AVX-VNNI / branchless AVX2.

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

use super::{cache::LayerExpertSpec, cpu_pool::WavePool};
use crate::{
    cpu::projection::raw_moe_simd::{
        Q8RowBlock, project_raw_rows_multi, quantize_q8_slice, try_project_q8_0_gate_up_swiglu,
    },
    ops::WeightType,
};

const ROW_TILE: usize = 64;
const MAX_GROUP_TOKENS: usize = 4;

#[derive(Clone, Copy)]
struct UniqueGroup {
    expert: usize,
    glen: usize,
    tokens: [usize; MAX_GROUP_TOKENS],
    routes: [usize; MAX_GROUP_TOKENS],
}

#[derive(Clone, Copy)]
enum Phase {
    Stop,
    GateUp,
    Down,
}

#[derive(Clone, Copy)]
struct Job {
    phase: Phase,
    ram_ptr: *const u8,
    ram_len: usize,
    spec: LayerExpertSpec,
    balanced: bool,
    groups_ptr: *const UniqueGroup,
    num_groups: usize,
    tiles_per_group: usize,
    total_tiles: usize,
    input_ptr: *const f32,
    input_len: usize,
    q8_ptr: *const Q8RowBlock,
    q8_stride: usize,
    hidden_ptr: *mut f32,
    up_ptr: *mut f32,
    proj_ptr: *mut f32,
}

// SAFETY: `Job` carries read-only weight/input pointers and disjoint per-(group, tile)
// output regions valid for the exact duration of one synchronized barrier wave.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn stop() -> Self {
        Self {
            phase: Phase::Stop,
            ram_ptr: std::ptr::null(),
            ram_len: 0,
            spec: LayerExpertSpec {
                num_experts: 0,
                width: 0,
                inner: 0,
                gate_kind: WeightType::F32,
                up_kind: WeightType::F32,
                down_kind: WeightType::F32,
                gate_bytes: 0,
                up_bytes: 0,
                down_bytes: 0,
            },
            balanced: false,
            groups_ptr: std::ptr::null(),
            num_groups: 0,
            tiles_per_group: 0,
            total_tiles: 0,
            input_ptr: std::ptr::null(),
            input_len: 0,
            q8_ptr: std::ptr::null(),
            q8_stride: 0,
            hidden_ptr: std::ptr::null_mut(),
            up_ptr: std::ptr::null_mut(),
            proj_ptr: std::ptr::null_mut(),
        }
    }
}

fn run_wave(job: &Job, cursor: &AtomicUsize) {
    let total = job.total_tiles;
    if total == 0 {
        return;
    }
    // SAFETY: slices remain valid and read-only (or disjoint per tile) for the wave.
    let ram = unsafe { std::slice::from_raw_parts(job.ram_ptr, job.ram_len) };
    let groups = unsafe { std::slice::from_raw_parts(job.groups_ptr, job.num_groups) };
    let input = unsafe { std::slice::from_raw_parts(job.input_ptr, job.input_len) };
    loop {
        let idx = cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= total {
            break;
        }
        let g_idx = idx / job.tiles_per_group;
        let tile = idx % job.tiles_per_group;
        let grp = groups[g_idx];
        let base = grp.expert * job.spec.slot_bytes();
        let up_off = job.spec.up_offset();
        let down_off = job.spec.down_offset();
        match job.phase {
            Phase::GateUp => {
                let r0 = tile * ROW_TILE;
                let r1 = (r0 + ROW_TILE).min(job.spec.inner);
                let mut x_refs: [&[f32]; MAX_GROUP_TOKENS] = [&[]; MAX_GROUP_TOKENS];
                for (slot, &t) in x_refs.iter_mut().zip(&grp.tokens).take(grp.glen) {
                    *slot = &input[t * job.spec.width..(t + 1) * job.spec.width];
                }
                let q8_opt = (!job.q8_ptr.is_null()).then(|| {
                    let mut q_refs: [&[Q8RowBlock]; MAX_GROUP_TOKENS] = [&[]; MAX_GROUP_TOKENS];
                    for (slot, &t) in q_refs.iter_mut().zip(&grp.tokens).take(grp.glen) {
                        *slot = unsafe {
                            std::slice::from_raw_parts(
                                job.q8_ptr.add(t * job.q8_stride),
                                job.q8_stride,
                            )
                        };
                    }
                    q_refs
                });
                let gate_w = &ram[base..base + job.spec.gate_bytes];
                let up_w = &ram[base + up_off..base + up_off + job.spec.up_bytes];
                let h_stride = job.spec.inner;
                let h_off = g_idx * MAX_GROUP_TOKENS * h_stride;
                // SAFETY: each `(g_idx, r0..r1)` is visited by exactly one thread.
                let h_slice = unsafe {
                    std::slice::from_raw_parts_mut(job.hidden_ptr.add(h_off), grp.glen * h_stride)
                };
                let u_slice = unsafe {
                    std::slice::from_raw_parts_mut(job.up_ptr.add(h_off), grp.glen * h_stride)
                };
                let q_slice = q8_opt.as_ref().map(|a| &a[..grp.glen]);
                if job.spec.gate_kind == WeightType::Q8_0
                    && job.spec.up_kind == WeightType::Q8_0
                    && try_project_q8_0_gate_up_swiglu(
                        gate_w,
                        up_w,
                        job.spec.width,
                        r0,
                        r1,
                        q_slice,
                        h_slice,
                        h_stride,
                        job.balanced,
                    )
                {
                    continue;
                }
                project_raw_rows_multi(
                    job.spec.gate_kind,
                    gate_w,
                    job.spec.width,
                    r0,
                    r1,
                    &x_refs[..grp.glen],
                    q_slice,
                    h_slice,
                    h_stride,
                    job.balanced,
                );
                project_raw_rows_multi(
                    job.spec.up_kind,
                    up_w,
                    job.spec.width,
                    r0,
                    r1,
                    &x_refs[..grp.glen],
                    q_slice,
                    u_slice,
                    h_stride,
                    job.balanced,
                );
                for gi in 0..grp.glen {
                    let row_off = gi * h_stride;
                    for r in r0..r1 {
                        let g = h_slice[row_off + r];
                        let u = u_slice[row_off + r];
                        h_slice[row_off + r] = (g / (1.0 + (-g).exp())) * u;
                    }
                }
            }
            Phase::Down => {
                let r0 = tile * ROW_TILE;
                let r1 = (r0 + ROW_TILE).min(job.spec.width);
                let h_stride = job.spec.inner;
                let p_stride = job.spec.width;
                let h_off = g_idx * MAX_GROUP_TOKENS * h_stride;
                let mut h_refs: [&[f32]; MAX_GROUP_TOKENS] = [&[]; MAX_GROUP_TOKENS];
                for (gi, slot) in h_refs.iter_mut().enumerate().take(grp.glen) {
                    *slot = unsafe {
                        std::slice::from_raw_parts(
                            job.hidden_ptr.add(h_off + gi * h_stride),
                            h_stride,
                        )
                    };
                }
                let q8_opt = (!job.q8_ptr.is_null()).then(|| {
                    let q_off = g_idx * MAX_GROUP_TOKENS * job.q8_stride;
                    let mut q_refs: [&[Q8RowBlock]; MAX_GROUP_TOKENS] = [&[]; MAX_GROUP_TOKENS];
                    for (gi, slot) in q_refs.iter_mut().enumerate().take(grp.glen) {
                        *slot = unsafe {
                            std::slice::from_raw_parts(
                                job.q8_ptr.add(q_off + gi * job.q8_stride),
                                job.q8_stride,
                            )
                        };
                    }
                    q_refs
                });
                let down_w = &ram[base + down_off..base + down_off + job.spec.down_bytes];
                let p_off = g_idx * MAX_GROUP_TOKENS * p_stride;
                let p_slice = unsafe {
                    std::slice::from_raw_parts_mut(job.proj_ptr.add(p_off), grp.glen * p_stride)
                };
                project_raw_rows_multi(
                    job.spec.down_kind,
                    down_w,
                    h_stride,
                    r0,
                    r1,
                    &h_refs[..grp.glen],
                    q8_opt.as_ref().map(|a| &a[..grp.glen]),
                    p_slice,
                    p_stride,
                    job.balanced,
                );
            }
            Phase::Stop => return,
        }
    }
}

/// Persistent host-RAM MoE execution pool with reusable per-step scratch buffers.
pub(crate) struct CpuMoePool {
    shared: Arc<WavePool<Job>>,
    workers: Vec<JoinHandle<()>>,
    groups: Vec<UniqueGroup>,
    host_in: Vec<f32>,
    host_out: Vec<f32>,
    host_wts: Vec<f32>,
    q8_in: Vec<Q8RowBlock>,
    q8_hid: Vec<Q8RowBlock>,
    hidden: Vec<f32>,
    up: Vec<f32>,
    proj: Vec<f32>,
}

impl CpuMoePool {
    pub(crate) fn new() -> Self {
        let default_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let total_threads = std::env::var("INFERENCE_CPU_MOE_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.clamp(1, 32))
            .unwrap_or(default_threads);
        let worker_count = total_threads.saturating_sub(1);
        let shared = Arc::new(WavePool::new(worker_count, Job::stop()));
        let mut workers = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let s = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut seen = 0_u64;
                while let Some(job) = s.await_job(&mut seen) {
                    if matches!(job.phase, Phase::Stop) {
                        break;
                    }
                    run_wave(&job, &s.cursor);
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            shared,
            workers,
            groups: Vec::new(),
            host_in: Vec::new(),
            host_out: Vec::new(),
            host_wts: Vec::new(),
            q8_in: Vec::new(),
            q8_hid: Vec::new(),
            hidden: Vec::new(),
            up: Vec::new(),
            proj: Vec::new(),
        }
    }

    pub(crate) fn buffers(
        &mut self,
        count: usize,
        width: usize,
        routes: usize,
    ) -> (&mut [f32], &mut [f32]) {
        self.host_in.resize(count * width, 0.0);
        self.host_wts.resize(routes, 0.0);
        (&mut self.host_in, &mut self.host_wts)
    }

    /// Runs one `FullRam` MoE layer on CPU (`1 <= count <= 4`) and returns `&[f32]` of length `count * width`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_full_ram(
        &mut self,
        ram_pool: &[u8],
        spec: LayerExpertSpec,
        route_ids: &[u32],
        count: usize,
        top_k: usize,
        balanced: bool,
    ) -> &[f32] {
        debug_assert!((1..=MAX_GROUP_TOKENS).contains(&count));
        self.groups.clear();
        let mut map = [usize::MAX; 256];
        for (r_idx, &raw_id) in route_ids.iter().enumerate() {
            let e = raw_id as usize;
            let tok = r_idx / top_k;
            if map[e] == usize::MAX {
                map[e] = self.groups.len();
                self.groups.push(UniqueGroup {
                    expert: e,
                    glen: 1,
                    tokens: [tok, 0, 0, 0],
                    routes: [r_idx, 0, 0, 0],
                });
            } else {
                let g = &mut self.groups[map[e]];
                if g.glen < MAX_GROUP_TOKENS {
                    g.tokens[g.glen] = tok;
                    g.routes[g.glen] = r_idx;
                    g.glen += 1;
                }
            }
        }
        let num_groups = self.groups.len();
        let supports_q8 = |k: WeightType| {
            matches!(
                k,
                WeightType::Q8_0
                    | WeightType::Q4K
                    | WeightType::Iq3Xxs
                    | WeightType::Iq3S
                    | WeightType::Iq4Xs
            )
        };
        let need_q8_in = balanced
            && (supports_q8(spec.gate_kind) || supports_q8(spec.up_kind))
            && spec.width.is_multiple_of(32);
        let q8_in_stride = spec.width / 32;
        if need_q8_in {
            self.q8_in
                .resize(count * q8_in_stride, Q8RowBlock::default());
            for t in 0..count {
                quantize_q8_slice(
                    &self.host_in[t * spec.width..(t + 1) * spec.width],
                    &mut self.q8_in[t * q8_in_stride..(t + 1) * q8_in_stride],
                );
            }
        }
        let hidden_stride = spec.inner;
        let proj_stride = spec.width;
        self.hidden
            .resize(num_groups * MAX_GROUP_TOKENS * hidden_stride, 0.0);
        self.up
            .resize(num_groups * MAX_GROUP_TOKENS * hidden_stride, 0.0);
        self.proj
            .resize(num_groups * MAX_GROUP_TOKENS * proj_stride, 0.0);

        let gu_tiles = spec.inner.div_ceil(ROW_TILE);
        let mut job = Job {
            phase: Phase::GateUp,
            ram_ptr: ram_pool.as_ptr(),
            ram_len: ram_pool.len(),
            spec,
            balanced,
            groups_ptr: self.groups.as_ptr(),
            num_groups,
            tiles_per_group: gu_tiles,
            total_tiles: num_groups * gu_tiles,
            input_ptr: self.host_in.as_ptr(),
            input_len: self.host_in.len(),
            q8_ptr: if need_q8_in {
                self.q8_in.as_ptr()
            } else {
                std::ptr::null()
            },
            q8_stride: q8_in_stride,
            hidden_ptr: self.hidden.as_mut_ptr(),
            up_ptr: self.up.as_mut_ptr(),
            proj_ptr: self.proj.as_mut_ptr(),
        };
        self.shared.dispatch(job, run_wave);

        let need_q8_hid =
            balanced && spec.down_kind == WeightType::Q8_0 && spec.inner.is_multiple_of(32);
        let q8_hid_stride = spec.inner / 32;
        if need_q8_hid {
            self.q8_hid.resize(
                num_groups * MAX_GROUP_TOKENS * q8_hid_stride,
                Q8RowBlock::default(),
            );
            for (g_idx, grp) in self.groups.iter().enumerate() {
                for gi in 0..grp.glen {
                    let h_off = (g_idx * MAX_GROUP_TOKENS + gi) * hidden_stride;
                    let q_off = (g_idx * MAX_GROUP_TOKENS + gi) * q8_hid_stride;
                    quantize_q8_slice(
                        &self.hidden[h_off..h_off + spec.inner],
                        &mut self.q8_hid[q_off..q_off + q8_hid_stride],
                    );
                }
            }
        }

        let dn_tiles = spec.width.div_ceil(ROW_TILE);
        job.phase = Phase::Down;
        job.tiles_per_group = dn_tiles;
        job.total_tiles = num_groups * dn_tiles;
        job.q8_ptr = if need_q8_hid {
            self.q8_hid.as_ptr()
        } else {
            std::ptr::null()
        };
        job.q8_stride = q8_hid_stride;
        self.shared.dispatch(job, run_wave);

        self.host_out.resize(count * spec.width, 0.0);
        self.host_out.fill(0.0);
        for (g_idx, grp) in self.groups.iter().enumerate() {
            for gi in 0..grp.glen {
                let w = self.host_wts[grp.routes[gi]];
                let tok = grp.tokens[gi];
                let src = &self.proj[(g_idx * MAX_GROUP_TOKENS + gi) * proj_stride..];
                let dst = &mut self.host_out[tok * spec.width..(tok + 1) * spec.width];
                for d in 0..spec.width {
                    dst[d] += w * src[d];
                }
            }
        }
        &self.host_out
    }
}

impl Drop for CpuMoePool {
    fn drop(&mut self) {
        self.shared.stop(Job::stop());
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
