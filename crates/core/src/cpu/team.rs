//! One bounded, persistent compute team shared by a loaded CPU model.

use super::{
    KvCache,
    affinity::Guard,
    avx2_packed,
    packed::{LANES, Packed},
};
use crate::{Error, Result, ops::Heads};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Mutex, mpsc},
    thread::{self, JoinHandle},
};

#[derive(Clone, Copy)]
struct Job {
    packed: *const Packed,
    input: *const f32,
    output: *mut f32,
    panel: *const [f32; LANES],
    panel_len: usize,
    count: usize,
    first: usize,
    end: usize,
}

// SAFETY: dispatch serializes jobs, partitions output rows, and waits for every
// worker before the borrowed matrix, input, panel, or output can be released.
unsafe impl Send for Job {}

impl Job {
    unsafe fn run(self, scratch: &mut Vec<[f32; LANES]>) {
        // SAFETY: Team::project establishes all pointer lifetimes and shapes.
        let packed = unsafe { &*self.packed };
        if self.count == 1 {
            let input = unsafe { std::slice::from_raw_parts(self.input, packed.columns()) };
            unsafe {
                avx2_packed::project_decode_groups(packed, input, self.output, self.first, self.end)
            };
        } else {
            let panel = unsafe { std::slice::from_raw_parts(self.panel, self.panel_len) };
            unsafe {
                avx2_packed::project_prefill_groups(
                    packed,
                    panel,
                    self.count,
                    self.output,
                    self.first,
                    self.end,
                    scratch,
                )
            };
        }
    }
}

#[derive(Clone, Copy)]
struct AttentionJob {
    cache: *const KvCache,
    query: *const f32,
    gates: *const f32,
    output: *mut f32,
    heads: Heads,
    start: usize,
    window: Option<usize>,
    first_task: usize,
    end_task: usize,
}

// SAFETY: Team::attend partitions complete output heads and drains every job
// before the borrowed cache, activations, gates, or output can be released.
unsafe impl Send for AttentionJob {}

impl AttentionJob {
    unsafe fn run(self, scores: &mut Vec<f32>) {
        // SAFETY: all pointers and positions were checked in Team::attend.
        let cache = unsafe { &*self.cache };
        let h = self.heads;
        for task in self.first_task..self.end_task {
            let token = task / h.query;
            let head = task % h.query;
            let position = self.start + token;
            let first = self
                .window
                .map_or(0, |window| (position + 1).saturating_sub(window));
            let len = position + 1 - first;
            scores.resize(len, 0.0);
            let offset = task * h.width;
            let query = unsafe { std::slice::from_raw_parts(self.query.add(offset), h.width) };
            let output =
                unsafe { std::slice::from_raw_parts_mut(self.output.add(offset), h.width) };
            h.attend_head(cache, first, head, query, scores, output);
            let gate = unsafe { *self.gates.add(task) };
            let scale = (1.0 + (-gate).exp()).recip();
            for value in output {
                *value *= scale;
            }
        }
    }
}

enum Command {
    Project(Job),
    Attention(AttentionJob),
    Stop,
}

struct Worker {
    send: mpsc::Sender<Command>,
    done: mpsc::Receiver<std::result::Result<(), ()>>,
    handle: Option<JoinHandle<()>>,
}

struct Dispatch {
    workers: Vec<Worker>,
    panel: Vec<[f32; LANES]>,
    scratch: Vec<[f32; LANES]>,
    scores: Vec<f32>,
    failed: bool,
}

pub(super) struct Team {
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
    pub(super) fn new(threads: usize, affinity: Option<Vec<usize>>) -> Result<Self> {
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
            // Check caller affinity before model loading, with automatic restoration.
            drop(Guard::pin(Some(cpus[0]))?);
        }
        let mut dispatch = Dispatch {
            workers: Vec::new(),
            panel: Vec::new(),
            scratch: Vec::new(),
            scores: Vec::new(),
            failed: false,
        };
        for index in 1..threads {
            let (send, commands) = mpsc::channel();
            let (completed_send, completed_recv) = mpsc::channel();
            let (ready_send, ready) = mpsc::sync_channel(0);
            let cpu = affinity.as_ref().map(|cpus| cpus[index]);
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
                    while let Ok(command) = commands.recv() {
                        match command {
                            Command::Stop => break,
                            Command::Project(job) => {
                                let result = catch_unwind(AssertUnwindSafe(|| unsafe {
                                    job.run(&mut scratch)
                                }))
                                .map_err(|_| ());
                                if completed_send.send(result).is_err() {
                                    break;
                                }
                            }
                            Command::Attention(job) => {
                                let result = catch_unwind(AssertUnwindSafe(|| unsafe {
                                    job.run(&mut scores)
                                }))
                                .map_err(|_| ());
                                if completed_send.send(result).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                })
                .map_err(Error::Io)?;
            dispatch.workers.push(Worker {
                send,
                done: completed_recv,
                handle: Some(handle),
            });
            ready
                .recv()
                .map_err(|_| Error::invalid("CPU worker failed to start"))?
                .map_err(Error::invalid)?;
        }
        Ok(Self {
            threads,
            affinity,
            evaluation: Mutex::new(()),
            dispatch: Mutex::new(dispatch),
        })
    }

    pub(super) fn enter(&self) -> Result<Evaluation<'_>> {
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

    pub(super) fn project(&self, packed: &Packed, input: &[f32], output: &mut [f32]) -> Result<()> {
        let count = input.len() / packed.columns();
        let groups = packed.rows.div_ceil(LANES);
        let mut state = self
            .dispatch
            .lock()
            .map_err(|_| Error::invalid("CPU team lock poisoned"))?;
        if state.failed {
            return Err(Error::invalid("CPU team failed in an earlier projection"));
        }
        if packed.exact_only || groups < self.threads * 4 {
            // SAFETY: model loading checked features and all matrix shapes.
            unsafe { avx2_packed::project(packed, input, output) };
            return Ok(());
        }
        if count > 1 {
            let columns = packed.columns();
            #[cfg(feature = "cpu-timing")]
            let started = std::time::Instant::now();
            state
                .panel
                .resize(count.div_ceil(LANES) * columns, [0.0; LANES]);
            avx2_packed::prepare(input, columns, &mut state.panel);
            #[cfg(feature = "cpu-timing")]
            crate::cpu_timing::record_activation_preparation(started.elapsed());
        }
        let base = Job {
            packed,
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            panel: state.panel.as_ptr(),
            panel_len: state.panel.len(),
            count,
            first: 0,
            end: 0,
        };
        let mut sent = 0;
        let mut failed = false;
        for (index, worker) in state.workers.iter().enumerate() {
            let job = Job {
                first: groups * index / self.threads,
                end: groups * (index + 1) / self.threads,
                ..base
            };
            if worker.send.send(Command::Project(job)).is_err() {
                failed = true;
                break;
            }
            sent += 1;
        }
        if !failed {
            let job = Job {
                first: groups * (self.threads - 1) / self.threads,
                end: groups,
                ..base
            };
            // Catch caller-side panic too: borrowed buffers remain alive while
            // every already dispatched worker is acknowledged below.
            if catch_unwind(AssertUnwindSafe(|| unsafe { job.run(&mut state.scratch) })).is_err() {
                failed = true;
            }
        }
        for worker in state.workers.iter().take(sent) {
            if !matches!(worker.done.recv(), Ok(Ok(()))) {
                failed = true;
            }
        }
        if failed {
            state.failed = true;
            return Err(Error::invalid("CPU worker projection failed"));
        }
        Ok(())
    }

    pub(super) fn should_attend(&self, start: usize, count: usize, heads: Heads) -> bool {
        start.saturating_add(count) >= 512 && count.saturating_mul(heads.query) >= 4
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &self,
        cache: &KvCache,
        heads: Heads,
        start: usize,
        count: usize,
        window: Option<usize>,
        query: &[f32],
        gates: &[f32],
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
        let tasks = count
            .checked_mul(heads.query)
            .ok_or_else(|| Error::invalid("CPU attention task count overflow"))?;
        let values = tasks
            .checked_mul(heads.width)
            .ok_or_else(|| Error::invalid("CPU attention output width overflow"))?;
        if tasks == 0
            || start
                .checked_add(count)
                .is_none_or(|end| end > cache.capacity(stride))
            || query.len() != values
            || output.len() != values
            || gates.len() != tasks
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
        let participants = self.threads.min(tasks);
        let base = AttentionJob {
            cache,
            query: query.as_ptr(),
            gates: gates.as_ptr(),
            output: output.as_mut_ptr(),
            heads,
            start,
            window,
            first_task: 0,
            end_task: 0,
        };
        let mut sent = 0;
        let mut failed = false;
        for (index, worker) in state.workers.iter().take(participants - 1).enumerate() {
            let job = AttentionJob {
                first_task: tasks * index / participants,
                end_task: tasks * (index + 1) / participants,
                ..base
            };
            if worker.send.send(Command::Attention(job)).is_err() {
                failed = true;
                break;
            }
            sent += 1;
        }
        if !failed {
            let job = AttentionJob {
                first_task: tasks * (participants - 1) / participants,
                end_task: tasks,
                ..base
            };
            if catch_unwind(AssertUnwindSafe(|| unsafe { job.run(&mut state.scores) })).is_err() {
                failed = true;
            }
        }
        for worker in state.workers.iter().take(sent) {
            if !matches!(worker.done.recv(), Ok(Ok(()))) {
                failed = true;
            }
        }
        if failed {
            state.failed = true;
            return Err(Error::invalid("CPU worker attention failed"));
        }
        Ok(())
    }
}

impl Drop for Dispatch {
    fn drop(&mut self) {
        for worker in &self.workers {
            let _ = worker.send.send(Command::Stop);
        }
        for worker in &mut self.workers {
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
    }
}
