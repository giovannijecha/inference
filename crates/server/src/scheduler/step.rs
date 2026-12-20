//! Turn stepping and batched prefill/decode execution for the concurrent scheduler.

use std::time::Instant;

use inference_engine::{Error, TurnPhase};

use super::{active::Active, group::Batch};

impl<'a> Batch<'a, '_> {
    fn pop_phase(&mut self, phase: TurnPhase) -> Option<Active<'a>> {
        let index = self
            .active
            .iter()
            .position(|job| job.phase() == Some(phase))?;
        self.active.remove(index)
    }

    pub(super) fn step(&mut self) {
        if let Some(commit) = self.pop_phase(TurnPhase::Commit) {
            self.single(commit, TurnPhase::Commit);
            return;
        }
        let decode_count = self
            .active
            .iter()
            .filter(|job| job.phase() == Some(TurnPhase::Decode))
            .count();
        let prefill_count = self
            .active
            .iter()
            .filter(|job| job.phase() == Some(TurnPhase::Prefill))
            .count();
        let batch_capable = self.server.model.supports_batched_prefill();
        // While a large decode batch (>= 4 lanes) is active and only a single
        // prefill is waiting on a batch-prefill-capable backend, allow up to 4
        // consecutive decode steps so staggered arrivals coalesce into one
        // shared-weight `batch_prefill`, keeping ITL p95 smooth without starvation.
        let coalesce_singleton =
            batch_capable && prefill_count == 1 && decode_count >= 4 && self.decode_streak < 4;
        if prefill_count > 0
            && (decode_count == 0 || (self.decode_streak > 0 && !coalesce_singleton))
        {
            self.decode_streak = 0;
            if batch_capable {
                let ready = self
                    .active
                    .iter()
                    .filter(|job| job.is_constrained_prefill())
                    .count();
                if ready >= 2 {
                    let mut jobs = Vec::with_capacity(ready.min(self.server.scheduling.max_batch));
                    for _ in 0..self.server.scheduling.max_batch {
                        let Some(idx) = self.active.iter().position(Active::is_constrained_prefill)
                        else {
                            break;
                        };
                        jobs.push(self.active.remove(idx).expect("constrained prefill"));
                    }
                    self.batch_prefill(jobs);
                    return;
                }
            }
            let job = self.pop_phase(TurnPhase::Prefill).expect("prefill ready");
            self.single(job, TurnPhase::Prefill);
        } else if decode_count > 0 {
            self.decode_streak = self.decode_streak.saturating_add(1);
            let mut jobs = Vec::new();
            for _ in 0..self.server.scheduling.max_batch {
                let Some(job) = self.pop_phase(TurnPhase::Decode) else {
                    break;
                };
                jobs.push(job);
            }
            if jobs.len() == 1 {
                self.single(jobs.pop().expect("one decode"), TurnPhase::Decode);
            } else {
                self.batch(jobs);
            }
        }
    }

    fn single(&mut self, mut job: Active<'a>, phase: TurnPhase) {
        job.begin();
        let quantum = self
            .server
            .scheduling
            .prefill_quantum
            .unwrap_or_else(|| job.prefill_quantum());
        let started = Instant::now();
        let result = job.advance(quantum);
        job.record_work(phase, started.elapsed());
        if phase == TurnPhase::Decode && result.is_ok() {
            self.server.state.stats.max_batch_used = self.server.state.stats.max_batch_used.max(1);
        }
        match result {
            Ok(None) => self.active.push_back(job),
            Ok(Some(generation)) => {
                let allow_disk_flush = self.active.is_empty();
                job.complete(&mut self.server, generation, allow_disk_flush);
            }
            Err(error) => {
                job.fail(&mut self.server, error);
            }
        }
    }

    fn batch_prefill(&mut self, mut jobs: Vec<Active<'a>>) {
        for job in &mut jobs {
            job.begin();
        }
        let budget = self.server.scheduling.prefill_quantum.unwrap_or(1024);
        let started = Instant::now();
        let result = {
            let mut turns = Vec::with_capacity(jobs.len());
            let mut observers = Vec::with_capacity(jobs.len());
            for job in &mut jobs {
                let (turn, observer) = job.split_for_constrained_batch();
                turns.push(turn);
                observers.push(observer);
            }
            self.server
                .model
                .prefill_constrained_batch(&mut turns, budget, |lane, event| {
                    observers[lane].observe(event)
                })
        };
        let elapsed = started.elapsed();
        for job in &mut jobs {
            job.record_work(TurnPhase::Prefill, elapsed);
        }
        match result {
            Ok(results) => {
                for (job, result) in jobs.into_iter().zip(results) {
                    match result {
                        Ok(()) => self.active.push_back(job),
                        Err(error) => {
                            job.fail(&mut self.server, error);
                        }
                    }
                }
            }
            Err(error) => {
                let message = error.to_string();
                for job in jobs {
                    job.fail(&mut self.server, Error::Device(message.clone()));
                }
            }
        }
    }

    fn batch(&mut self, mut jobs: Vec<Active<'a>>) {
        for job in &mut jobs {
            job.begin();
        }
        let started = Instant::now();
        let result = {
            let mut lanes = Vec::with_capacity(jobs.len());
            let mut observers = Vec::with_capacity(jobs.len());
            for job in &mut jobs {
                let (lane, observer) = job.split_for_batch();
                lanes.push(lane);
                observers.push(observer);
            }
            self.server
                .model
                .decode_mixed_batch(&mut lanes, |lane, event| observers[lane].observe(event))
        };
        let elapsed = started.elapsed();
        for job in &mut jobs {
            job.record_work(TurnPhase::Decode, elapsed);
        }
        match result {
            Ok(results) => {
                self.server.state.stats.decode_batch_steps =
                    self.server.state.stats.decode_batch_steps.saturating_add(1);
                self.server.state.stats.max_batch_used =
                    self.server.state.stats.max_batch_used.max(jobs.len());
                for (job, result) in jobs.into_iter().zip(results) {
                    match result {
                        Ok(()) => self.active.push_back(job),
                        Err(error) => {
                            job.fail(&mut self.server, error);
                        }
                    }
                }
            }
            Err(error) => {
                // All lanes can have been advanced before a device failure.
                let message = error.to_string();
                for job in jobs {
                    job.fail(&mut self.server, Error::Device(message.clone()));
                }
            }
        }
    }
}
