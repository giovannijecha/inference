//! One bounded, persistent compute team shared by a loaded CPU model.
//! Uses a zero-lock atomic generation spin-barrier with idle condvar parking so
//! per-projection dispatch latency stays sub-microsecond during active inference.

use super::affinity::Guard;
use crate::{
    Error, Result,
    cpu::{
        KvCache,
        attention::{History, Tail, gate},
        math::simd_ops,
        projection::{packed::LANES, vnni_balanced::Q8ActBlock},
    },
    ops::Heads,
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
};

#[cfg(test)]
mod pair_tests;
mod pool;
mod projection;
use pool::SharedPool;
use projection::Job;

#[derive(Clone, Copy)]
struct AttentionJob {
    cache: *const KvCache,
    tail_keys: *const f32,
    tail_values: *const f32,
    tail_len: usize,
    query: *const f32,
    gates: *const f32,
    output: *mut f32,
    heads: Heads,
    start: usize,
    window: Option<usize>,
    tasks: usize,
    participants: usize,
    #[cfg(test)]
    pair: bool,
}

// SAFETY: Team::attend partitions complete output heads and drains every job
// before the borrowed cache, activations, gates, or output can be released.
unsafe impl Send for AttentionJob {}
unsafe impl Sync for AttentionJob {}

impl AttentionJob {
    unsafe fn run(self, worker_id: usize, scores: &mut Vec<f32>) {
        if worker_id >= self.participants {
            return;
        }
        let first_task = self.tasks * worker_id / self.participants;
        let end_task = self.tasks * (worker_id + 1) / self.participants;
        let cache = unsafe { &*self.cache };
        let tail = (self.tail_len != 0).then(|| Tail {
            start: self.start,
            keys: unsafe { std::slice::from_raw_parts(self.tail_keys, self.tail_len) },
            values: unsafe { std::slice::from_raw_parts(self.tail_values, self.tail_len) },
        });
        let history = History { cache, tail };
        let h = self.heads;
        for task in first_task..end_task {
            #[cfg(all(test, target_arch = "x86_64"))]
            if self.pair {
                let pairs = h.query / 2;
                let token = task / pairs;
                let head = task % pairs * 2;
                let position = self.start + token;
                let first = self
                    .window
                    .map_or(0, |window| (position + 1).saturating_sub(window));
                let len = position + 1 - first;
                scores.resize(2 * len, 0.0);
                let (scores_left, scores_right) = scores.split_at_mut(len);
                let offset = (token * h.query + head) * h.width;
                let queries = [
                    unsafe { std::slice::from_raw_parts(self.query.add(offset), h.width) },
                    unsafe {
                        std::slice::from_raw_parts(self.query.add(offset + h.width), h.width)
                    },
                ];
                let (o0, o1) = (
                    unsafe { std::slice::from_raw_parts_mut(self.output.add(offset), h.width) },
                    unsafe {
                        std::slice::from_raw_parts_mut(self.output.add(offset + h.width), h.width)
                    },
                );
                h.attend_pair(
                    history,
                    first,
                    head,
                    queries,
                    [scores_left, scores_right],
                    [o0, o1],
                );
                if !self.gates.is_null() {
                    let g = token * h.query + head;
                    gate(o0, unsafe { *self.gates.add(g) });
                    gate(o1, unsafe { *self.gates.add(g + 1) });
                }
                continue;
            }
            let token = task / h.query;
            let head = task % h.query;
            let position = self.start + token;
            let first = self
                .window
                .map_or(0, |window| (position + 1).saturating_sub(window));
            let len = position + 1 - first;
            scores.resize(len, 0.0);
            let offset = (token * h.query + head) * h.width;
            let query = unsafe { std::slice::from_raw_parts(self.query.add(offset), h.width) };
            let output =
                unsafe { std::slice::from_raw_parts_mut(self.output.add(offset), h.width) };
            h.attend_head(history, first, head, query, &mut scores[..len], output);
            if !self.gates.is_null() {
                gate(output, unsafe { *self.gates.add(token * h.query + head) });
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SwiGluJob {
    gate: *mut f32,
    up: *const f32,
    len: usize,
    threads: usize,
}

unsafe impl Send for SwiGluJob {}
unsafe impl Sync for SwiGluJob {}

impl SwiGluJob {
    unsafe fn run(self, worker_id: usize) {
        let chunks = self.len.div_ceil(8);
        let first = (chunks * worker_id / self.threads) * 8;
        let end = ((chunks * (worker_id + 1) / self.threads) * 8).min(self.len);
        if first < end {
            let n = end - first;
            let g = unsafe { std::slice::from_raw_parts_mut(self.gate.add(first), n) };
            let u = unsafe { std::slice::from_raw_parts(self.up.add(first), n) };
            unsafe { simd_ops::swiglu_avx2(g, u) };
        }
    }
}

#[derive(Clone, Copy)]
struct RangeJob {
    ctx: *const (),
    func: unsafe fn(*const (), usize, usize),
    total: usize,
    participants: usize,
}

unsafe impl Send for RangeJob {}
unsafe impl Sync for RangeJob {}

impl RangeJob {
    unsafe fn run(self, worker_id: usize) {
        if worker_id >= self.participants {
            return;
        }
        let first = self.total * worker_id / self.participants;
        let end = self.total * (worker_id + 1) / self.participants;
        if first < end {
            unsafe { (self.func)(self.ctx, first, end) };
        }
    }
}

#[derive(Clone, Copy)]
enum Command {
    Project(Job),
    Attention(AttentionJob),
    SwiGlu(SwiGluJob),
    Range(RangeJob),
    Stop,
}

struct Dispatch {
    pool: Arc<SharedPool>,
    handles: Vec<Option<JoinHandle<()>>>,
    panel: Vec<[f32; LANES]>,
    q8_panel: Vec<Q8ActBlock>,
    scratch: Vec<[f32; LANES]>,
    scores: Vec<f32>,
    failed: bool,
}

pub(in crate::cpu) struct Team {
    threads: usize,
    affinity: Option<Vec<usize>>,
    evaluation: Mutex<()>,
    dispatch: Mutex<Dispatch>,
}

pub(crate) struct Evaluation<'a> {
    _pin: Guard,
    _lock: std::sync::MutexGuard<'a, ()>,
}

impl Team {
    pub(in crate::cpu) fn new(threads: usize, affinity: Option<Vec<usize>>) -> Result<Self> {
        let available = thread::available_parallelism().map_err(Error::Io)?.get();
        if threads < 2 || threads > available {
            return Err(Error::invalid(format!(
                "CPU threads must be in 2..={available}"
            )));
        }
        if let Some(cpus) = &affinity {
            let mut unique = cpus.clone();
            unique.sort_unstable();
            unique.dedup();
            if cpus.len() != threads || unique.len() != threads {
                return Err(Error::invalid(
                    "CPU affinity needs one distinct logical CPU per thread",
                ));
            }
            drop(Guard::pin(Some(cpus[0]))?);
        }
        let pool = Arc::new(SharedPool::new(threads - 1));
        let mut handles = Vec::with_capacity(threads - 1);
        for index in 1..threads {
            let (ready_send, ready) = mpsc::sync_channel(0);
            let cpu = affinity.as_ref().map(|cpus| cpus[index]);
            let worker_pool = Arc::clone(&pool);
            let worker_id = index;
            let handle = thread::Builder::new()
                .name(format!("inference-cpu-{index}"))
                .spawn(move || {
                    let pin = Guard::pin(cpu);
                    let okay = pin.is_ok();
                    let _ = ready_send.send(pin.as_ref().map(|_| ()).map_err(ToString::to_string));
                    if !okay {
                        return;
                    }
                    let _pin = pin.expect("reported successful affinity");
                    let mut scratch = Vec::new();
                    let mut scores = Vec::new();
                    let mut seen = 0u64;
                    while let Some(cmd) = worker_pool.await_next(&mut seen) {
                        match cmd {
                            Command::Stop => {
                                worker_pool.mark_done(false);
                                break;
                            }
                            Command::Project(job) => {
                                let err = catch_unwind(AssertUnwindSafe(|| unsafe {
                                    job.run(&mut scratch)
                                }))
                                .is_err();
                                worker_pool.mark_done(err);
                            }
                            Command::Attention(job) => {
                                let err = catch_unwind(AssertUnwindSafe(|| unsafe {
                                    job.run(worker_id, &mut scores)
                                }))
                                .is_err();
                                worker_pool.mark_done(err);
                            }
                            Command::SwiGlu(job) => {
                                let err = catch_unwind(AssertUnwindSafe(|| unsafe {
                                    job.run(worker_id)
                                }))
                                .is_err();
                                worker_pool.mark_done(err);
                            }
                            Command::Range(job) => {
                                let err = catch_unwind(AssertUnwindSafe(|| unsafe {
                                    job.run(worker_id)
                                }))
                                .is_err();
                                worker_pool.mark_done(err);
                            }
                        }
                    }
                })
                .map_err(Error::Io)?;
            handles.push(Some(handle));
            ready
                .recv()
                .map_err(|_| Error::invalid("CPU worker failed to start"))?
                .map_err(Error::invalid)?;
        }
        Ok(Self {
            threads,
            affinity,
            evaluation: Mutex::new(()),
            dispatch: Mutex::new(Dispatch {
                pool,
                handles,
                panel: Vec::new(),
                q8_panel: Vec::new(),
                scratch: Vec::new(),
                scores: Vec::new(),
                failed: false,
            }),
        })
    }

    pub(in crate::cpu) fn enter(&self) -> Result<Evaluation<'_>> {
        let lock = self
            .evaluation
            .lock()
            .map_err(|_| Error::invalid("CPU evaluation lock poisoned"))?;
        let pin = Guard::pin(self.affinity.as_ref().map(|cpus| cpus[0]))?;
        Ok(Evaluation {
            _pin: pin,
            _lock: lock,
        })
    }

    pub(in crate::cpu) fn should_attend(&self, start: usize, count: usize, heads: Heads) -> bool {
        (start.saturating_add(count) >= 512 && count.saturating_mul(heads.query) >= 4)
            || (count >= 16 && count.saturating_mul(heads.query) >= 64)
    }

    pub(in crate::cpu) fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<()> {
        let mut state = self
            .dispatch
            .lock()
            .map_err(|_| Error::invalid("CPU team lock poisoned"))?;
        if state.failed {
            return Err(Error::invalid("CPU team failed in an earlier operation"));
        }
        let job = SwiGluJob {
            gate: gate.as_mut_ptr(),
            up: up.as_ptr(),
            len: gate.len().min(up.len()),
            threads: self.threads,
        };
        state.pool.publish(Command::SwiGlu(job));
        let caller_err = catch_unwind(AssertUnwindSafe(|| unsafe { job.run(0) })).is_err();
        let worker_err = state.pool.wait_workers();
        if caller_err || worker_err {
            state.failed = true;
            return Err(Error::invalid("CPU worker swiglu failed"));
        }
        Ok(())
    }

    /// Runs `work(first, end)` over disjoint sub-ranges partitioning `0..total`.
    pub(in crate::cpu) fn parallel_for<F>(&self, total: usize, work: &F) -> Result<()>
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return Ok(());
        }
        if total == 1 {
            work(0, 1);
            return Ok(());
        }
        let mut state = self
            .dispatch
            .lock()
            .map_err(|_| Error::invalid("CPU team lock poisoned"))?;
        if state.failed {
            return Err(Error::invalid("CPU team failed in an earlier operation"));
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), first: usize, end: usize) {
            let f = unsafe { &*(ctx as *const F) };
            f(first, end);
        }
        let participants = self.threads.min(total);
        let job = RangeJob {
            ctx: (work as *const F).cast(),
            func: trampoline::<F>,
            total,
            participants,
        };
        state.pool.publish(Command::Range(job));
        let caller_err = catch_unwind(AssertUnwindSafe(|| unsafe { job.run(0) })).is_err();
        let worker_err = state.pool.wait_workers();
        if caller_err || worker_err {
            state.failed = true;
            return Err(Error::invalid("CPU worker parallel_for failed"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::cpu) fn attend(
        &self,
        history: History<'_>,
        heads: Heads,
        start: usize,
        count: usize,
        window: Option<usize>,
        query: &[f32],
        gates: Option<&[f32]>,
        output: &mut [f32],
    ) -> Result<()> {
        if heads.query == 0
            || heads.kv == 0
            || heads.width == 0
            || !heads.query.is_multiple_of(heads.kv)
            || window == Some(0)
        {
            return Err(Error::invalid("CPU attention head shape mismatch"));
        }
        let stride = heads
            .kv
            .checked_mul(heads.width)
            .ok_or_else(|| Error::invalid("CPU attention KV width overflow"))?;
        let total_heads = count
            .checked_mul(heads.query)
            .ok_or_else(|| Error::invalid("CPU attention task count overflow"))?;
        let values = total_heads
            .checked_mul(heads.width)
            .ok_or_else(|| Error::invalid("CPU attention output width overflow"))?;
        if total_heads == 0
            || start.checked_add(count).is_none()
            || history.tail.is_some_and(|tail| {
                tail.start != start
                    || count.checked_mul(stride) != Some(tail.keys.len())
                    || tail.keys.len() != tail.values.len()
            })
            || query.len() != values
            || output.len() != values
            || gates.is_some_and(|gates| gates.len() != total_heads)
        {
            return Err(Error::invalid("CPU attention shape mismatch"));
        }
        let mut state = self
            .dispatch
            .lock()
            .map_err(|_| Error::invalid("CPU team lock poisoned"))?;
        if state.failed {
            return Err(Error::invalid("CPU team failed in an earlier operation"));
        }
        #[cfg(all(test, target_arch = "x86_64"))]
        let pair = crate::cpu::attention::pair_probe()
            && history.cache.pair_ready()
            && heads.width.is_multiple_of(32)
            && (heads.query / heads.kv).is_multiple_of(2)
            && total_heads / 2 >= self.threads
            && start.saturating_add(count) >= 32;
        #[cfg(any(not(test), not(target_arch = "x86_64")))]
        let pair = false;
        let tasks = if pair { total_heads / 2 } else { total_heads };
        let participants = self.threads.min(tasks);
        let job = AttentionJob {
            cache: history.cache,
            tail_keys: history.tail.map_or(std::ptr::null(), |t| t.keys.as_ptr()),
            tail_values: history.tail.map_or(std::ptr::null(), |t| t.values.as_ptr()),
            tail_len: history.tail.map_or(0, |t| t.keys.len()),
            query: query.as_ptr(),
            gates: gates.map_or(std::ptr::null(), |g| g.as_ptr()),
            output: output.as_mut_ptr(),
            heads,
            start,
            window,
            tasks,
            participants,
            #[cfg(test)]
            pair,
        };
        state.pool.publish(Command::Attention(job));
        let caller_err = catch_unwind(AssertUnwindSafe(|| unsafe {
            job.run(0, &mut state.scores)
        }))
        .is_err();
        let worker_err = state.pool.wait_workers();
        if caller_err || worker_err {
            state.failed = true;
            return Err(Error::invalid("CPU worker attention failed"));
        }
        Ok(())
    }
}

impl Drop for Dispatch {
    fn drop(&mut self) {
        self.pool.publish(Command::Stop);
        let _ = self.pool.wait_workers();
        for handle in &mut self.handles {
            if let Some(handle) = handle.take() {
                let _ = handle.join();
            }
        }
    }
}
