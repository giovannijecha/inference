//! One bounded, persistent compute team shared by a loaded CPU model.

use super::{KvCache, affinity::Guard, packed::LANES};
use crate::{Error, Result, ops::Heads};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Mutex, mpsc},
    thread::{self, JoinHandle},
};

#[cfg(test)]
mod pair_tests;
mod projection;
use super::attention::{History, Tail, gate};
use projection::Job;

// Adjacent projections often start as soon as the preceding workers finish.
// Check briefly for that handoff, then let an idle worker sleep normally.
fn receive<T>(channel: &mpsc::Receiver<T>) -> std::result::Result<T, mpsc::RecvError> {
    for _ in 0..96 {
        match channel.try_recv() {
            Ok(value) => return Ok(value),
            Err(mpsc::TryRecvError::Disconnected) => return Err(mpsc::RecvError),
            Err(mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
        }
    }
    channel.recv()
}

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
    first_task: usize,
    end_task: usize,
    #[cfg(test)]
    pair: bool,
}

// SAFETY: Team::attend partitions complete output heads and drains every job
// before the borrowed cache, activations, gates, or output can be released.
unsafe impl Send for AttentionJob {}

impl AttentionJob {
    unsafe fn run(self, scores: &mut Vec<f32>) {
        // SAFETY: all pointers and positions were checked in Team::attend.
        let cache = unsafe { &*self.cache };
        let tail = (self.tail_len != 0).then(|| Tail {
            start: self.start,
            keys: unsafe { std::slice::from_raw_parts(self.tail_keys, self.tail_len) },
            values: unsafe { std::slice::from_raw_parts(self.tail_values, self.tail_len) },
        });
        let history = History { cache, tail };
        let h = self.heads;
        for task in self.first_task..self.end_task {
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
                let outputs = [
                    unsafe { std::slice::from_raw_parts_mut(self.output.add(offset), h.width) },
                    unsafe {
                        std::slice::from_raw_parts_mut(self.output.add(offset + h.width), h.width)
                    },
                ];
                h.attend_pair(
                    history,
                    first,
                    head,
                    queries,
                    [scores_left, scores_right],
                    outputs,
                );
                if !self.gates.is_null() {
                    let output =
                        unsafe { std::slice::from_raw_parts_mut(self.output.add(offset), h.width) };
                    gate(output, unsafe { *self.gates.add(token * h.query + head) });
                    let output = unsafe {
                        std::slice::from_raw_parts_mut(self.output.add(offset + h.width), h.width)
                    };
                    gate(output, unsafe {
                        *self.gates.add(token * h.query + head + 1)
                    });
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
            let offset = task * h.width;
            let query = unsafe { std::slice::from_raw_parts(self.query.add(offset), h.width) };
            let output =
                unsafe { std::slice::from_raw_parts_mut(self.output.add(offset), h.width) };
            h.attend_head(history, first, head, query, scores, output);
            if !self.gates.is_null() {
                gate(output, unsafe { *self.gates.add(task) });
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
                    while let Ok(command) = receive(&commands) {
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

    pub(super) fn should_attend(&self, start: usize, count: usize, heads: Heads) -> bool {
        start.saturating_add(count) >= 512 && count.saturating_mul(heads.query) >= 4
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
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
        let pair = super::attention::pair_probe()
            && history.cache.pair_ready()
            && heads.width.is_multiple_of(32)
            && (heads.query / heads.kv).is_multiple_of(2)
            && total_heads / 2 >= self.threads
            && start.saturating_add(count) >= 32;
        #[cfg(any(not(test), not(target_arch = "x86_64")))]
        let pair = false;
        let tasks = if pair { total_heads / 2 } else { total_heads };
        let participants = self.threads.min(tasks);
        let base = AttentionJob {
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
            first_task: 0,
            end_task: 0,
            #[cfg(test)]
            pair,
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
            if !matches!(receive(&worker.done), Ok(Ok(()))) {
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
