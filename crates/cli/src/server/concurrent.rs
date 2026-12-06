//! One compute owner; independent I/O, bounded admission and cooperative turns.

mod timing;
mod transport;

use inference_core::{Conversation, Error, Generation, StreamEvent, TurnPhase};
use std::{
    collections::{BTreeMap, VecDeque},
    io,
    net::TcpListener,
    sync::mpsc::{RecvTimeoutError, TryRecvError},
    time::{Duration, Instant},
};

use super::{
    Server,
    dispatch::{Action, Delivery, GenerationJob, Owner, Prepared, busy},
    emit_event,
    error::ApiError,
    frames::{Frame, Sink},
    response::Emitter,
};
use timing::Timing;
use transport::{ChannelSink, Event, Transport};

const QUEUE_DEADLINE: Duration = Duration::from_secs(120);

struct Pending {
    id: u64,
    action: Action,
    sink: ChannelSink,
    received: Instant,
}

struct Active<'a> {
    id: u64,
    conversation: Conversation<'a>,
    owner: Owner,
    emitter: Emitter<ChannelSink>,
    timing: Timing,
}

impl<'a> Active<'a> {
    fn new(request: PendingOutput, job: GenerationJob<'a>, timing: bool) -> Self {
        Self {
            id: request.id,
            conversation: job.conversation,
            owner: job.owner,
            emitter: Emitter::new(request.sink, job.kind, job.streaming),
            timing: Timing::new(request.received, timing),
        }
    }

    fn begin(&mut self) {
        if let Some(wait) = self.timing.begin() {
            self.emitter.set_queue_wait(wait);
        }
    }
}

struct PendingOutput {
    id: u64,
    sink: ChannelSink,
    received: Instant,
}

pub(super) fn run(server: &mut Server<'_>, listener: &TcpListener) -> io::Result<()> {
    let config = server.scheduling;
    // Active and queued requests can all retain a reader/writer, plus a
    // fixed allowance for control traffic. No unbounded connection threads.
    let workers = config.max_active + config.max_pending + 4;
    // The accept thread can receive a whole active burst before an I/O
    // worker is scheduled. Stage that burst, retaining the small-mode floor.
    let ingress = config.max_active.max(4);
    let transport = Transport::start(listener, workers, ingress)?;
    let mut scheduler = Scheduler {
        server,
        active: VecDeque::new(),
        pending: VecDeque::new(),
        delivering: BTreeMap::new(),
        prefer_decode: true,
    };
    let result = scheduler.run(&transport, workers * 2 + ingress);
    scheduler.shutdown();
    result
}

struct Scheduler<'s, 'a> {
    server: &'s mut Server<'a>,
    active: VecDeque<Active<'a>>,
    pending: VecDeque<Pending>,
    delivering: BTreeMap<u64, Delivery>,
    prefer_decode: bool,
}

impl<'a> Scheduler<'_, 'a> {
    fn run(&mut self, transport: &Transport, event_budget: usize) -> io::Result<()> {
        loop {
            // Bound event draining so continuous control traffic cannot
            // starve admitted compute. Wait only when no work is runnable.
            for _ in 0..event_budget {
                match transport.try_recv() {
                    Ok(event) => self.handle(event)?,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        return Err(io::Error::other("local transport stopped"));
                    }
                }
            }
            self.admit();
            if self.active.is_empty() {
                if self.pending.is_empty() {
                    self.handle(
                        transport
                            .recv()
                            .map_err(|_| io::Error::other("local transport stopped"))?,
                    )?;
                } else {
                    match transport.recv_timeout(Duration::from_millis(100)) {
                        Ok(event) => self.handle(event)?,
                        Err(RecvTimeoutError::Timeout) => (),
                        Err(RecvTimeoutError::Disconnected) => {
                            return Err(io::Error::other("local transport stopped"));
                        }
                    }
                }
            } else {
                self.step();
            }
        }
    }

    fn handle(&mut self, event: Event) -> io::Result<()> {
        match event {
            Event::Fatal(error) => return Err(error),
            Event::Request {
                id,
                request,
                mut sink,
                received,
            } => {
                let action = match self.server.classify(request) {
                    Ok(action) => action,
                    Err(error) => {
                        reject(&mut sink, error);
                        return Ok(());
                    }
                };
                // Pending native turns reserve ordering, but do not reserve
                // another workspace or mutate the committed transcript.
                let waiting_delivery = action
                    .session_id()
                    .is_some_and(|id| self.server.awaiting_delivery(id));
                if let Some(session) = action.session_id() {
                    if self
                        .pending
                        .iter()
                        .any(|pending| pending.action.session_id() == Some(session))
                    {
                        reject(&mut sink, busy());
                        return Ok(());
                    }
                    if !waiting_delivery
                        && let Err(error) = self.server.check_native(session, action.generating())
                    {
                        reject(&mut sink, error);
                        return Ok(());
                    }
                }
                if waiting_delivery
                    || (action.generating()
                        && (self.active.len() >= self.server.scheduling.max_active
                            || !self.pending.is_empty()))
                {
                    if self.pending.len() >= self.server.scheduling.max_pending {
                        reject(
                            &mut sink,
                            ApiError::new(429, "queue_full", "generation queue is full"),
                        );
                    } else {
                        self.pending.push_back(Pending {
                            id,
                            action,
                            sink,
                            received,
                        });
                    }
                } else {
                    self.start(Pending {
                        id,
                        action,
                        sink,
                        received,
                    });
                }
            }
            Event::Delivered { id, successful } => {
                if let Some(delivery) = self.delivering.remove(&id) {
                    self.server.settle(delivery, successful);
                } else if let Some(index) = self.pending.iter().position(|pending| pending.id == id)
                {
                    self.pending.remove(index);
                } else if let Some(index) = self.active.iter().position(|job| job.id == id) {
                    let mut job = self.active.remove(index).expect("active connection");
                    job.conversation.cancel_turn();
                    job.timing.log(job.id, None);
                    let delivery = self.server.finish_job(job.owner, job.conversation);
                    self.server.settle(delivery, false);
                }
            }
        }
        Ok(())
    }

    fn admit(&mut self) {
        expire_pending(&mut self.pending, Instant::now());
        loop {
            let available = self.active.len() < self.server.scheduling.max_active;
            let Some(index) = self.pending.iter().position(|pending| {
                (available || !pending.action.generating())
                    && !pending
                        .action
                        .session_id()
                        .is_some_and(|id| self.server.awaiting_delivery(id))
            }) else {
                break;
            };
            let pending = self
                .pending
                .remove(index)
                .expect("eligible pending request");
            self.start(pending);
        }
    }

    fn start(&mut self, pending: Pending) {
        let Pending {
            id,
            action,
            mut sink,
            received,
        } = pending;
        self.server.stats.active = self.active.len();
        self.server.stats.pending = self.pending.len();
        match self.server.prepare(action) {
            Err(error) => reject(&mut sink, error),
            Ok(Prepared::Immediate(frame, delivery)) => {
                let sent = sink.send(frame).is_ok();
                self.await_delivery(id, delivery, sent);
            }
            Ok(Prepared::Generation(job)) => {
                self.active.push_back(Active::new(
                    PendingOutput { id, sink, received },
                    *job,
                    self.server.scheduling.timing,
                ));
                self.server.stats.peak_active =
                    self.server.stats.peak_active.max(self.active.len());
            }
        }
    }

    fn await_delivery(&mut self, id: u64, delivery: Delivery, sent: bool) {
        if !sent {
            self.server.settle(delivery, false);
        } else if !matches!(delivery, Delivery::None) {
            self.delivering.insert(id, delivery);
        }
    }

    fn pop_phase(&mut self, phase: TurnPhase) -> Option<Active<'a>> {
        let index = self
            .active
            .iter()
            .position(|job| job.conversation.turn_phase() == Some(phase))?;
        self.active.remove(index)
    }

    fn step(&mut self) {
        if let Some(commit) = self.pop_phase(TurnPhase::Commit) {
            self.single(commit, TurnPhase::Commit);
            return;
        }
        let decode = self
            .active
            .iter()
            .any(|job| job.conversation.turn_phase() == Some(TurnPhase::Decode));
        let prefill = self
            .active
            .iter()
            .any(|job| job.conversation.turn_phase() == Some(TurnPhase::Prefill));
        // Between decode rounds, advance at least one bounded prefill tile.
        // With no peer ready, perform the available work immediately.
        if prefill && (!decode || !self.prefer_decode) {
            self.prefer_decode = true;
            let job = self.pop_phase(TurnPhase::Prefill).expect("prefill ready");
            self.single(job, TurnPhase::Prefill);
        } else if decode {
            self.prefer_decode = false;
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
            .unwrap_or_else(|| job.conversation.prefill_quantum());
        let started = Instant::now();
        let result = job.conversation.advance_turn(quantum, |event| {
            observe(&mut job.emitter, &mut job.timing, event)
        });
        job.timing.work(phase, started.elapsed());
        if phase == TurnPhase::Decode && result.is_ok() {
            self.server.stats.max_batch_used = self.server.stats.max_batch_used.max(1);
        }
        match result {
            Ok(None) => self.active.push_back(job),
            Ok(Some(generation)) => self.complete(job, generation),
            Err(error) => self.fail(job, error),
        }
    }

    fn batch(&mut self, mut jobs: Vec<Active<'a>>) {
        for job in &mut jobs {
            job.begin();
        }
        let started = Instant::now();
        let result = {
            let mut conversations = Vec::with_capacity(jobs.len());
            let mut observers = Vec::with_capacity(jobs.len());
            for job in &mut jobs {
                conversations.push(&mut job.conversation);
                observers.push((&mut job.emitter, &mut job.timing));
            }
            self.server
                .model
                .decode_turn_batch(&mut conversations, |lane, event| {
                    let (emitter, timing) = &mut observers[lane];
                    observe(emitter, timing, event)
                })
        };
        let elapsed = started.elapsed();
        for job in &mut jobs {
            job.timing.work(TurnPhase::Decode, elapsed);
        }
        match result {
            Ok(results) => {
                self.server.stats.decode_batch_steps =
                    self.server.stats.decode_batch_steps.saturating_add(1);
                self.server.stats.max_batch_used = self.server.stats.max_batch_used.max(jobs.len());
                for (job, result) in jobs.into_iter().zip(results) {
                    match result {
                        Ok(()) => self.active.push_back(job),
                        Err(error) => self.fail(job, error),
                    }
                }
            }
            Err(error) => {
                // All lanes can have been advanced before a device failure.
                let message = error.to_string();
                for job in jobs {
                    self.fail(job, Error::Device(message.clone()));
                }
            }
        }
    }

    fn complete(&mut self, mut job: Active<'a>, generation: Generation) {
        job.timing.log(job.id, Some(&generation));
        let sent = job
            .emitter
            .complete(&generation, job.conversation.position())
            .is_ok();
        let delivery = self.server.finish_job(job.owner, job.conversation);
        self.await_delivery(job.id, delivery, sent);
    }

    fn fail(&mut self, mut job: Active<'a>, error: Error) {
        job.conversation.cancel_turn();
        job.timing.log(job.id, None);
        let sent = job.emitter.fail(error.into()).is_ok();
        let delivery = self.server.finish_job(job.owner, job.conversation);
        self.await_delivery(job.id, delivery, sent);
    }

    fn shutdown(&mut self) {
        self.pending.clear();
        while let Some(mut job) = self.active.pop_front() {
            job.conversation.cancel_turn();
            let delivery = self.server.finish_job(job.owner, job.conversation);
            self.server.settle(delivery, false);
        }
        for (_, delivery) in std::mem::take(&mut self.delivering) {
            self.server.settle(delivery, false);
        }
    }
}

fn expire_pending(pending: &mut VecDeque<Pending>, now: Instant) {
    let mut index = 0;
    while index < pending.len() {
        if now.saturating_duration_since(pending[index].received) >= QUEUE_DEADLINE {
            let mut item = pending.remove(index).expect("expired queue item");
            reject(
                &mut item.sink,
                ApiError::new(503, "queue_timeout", "generation queue wait expired"),
            );
        } else {
            index += 1;
        }
    }
}

fn reject(sink: &mut ChannelSink, error: ApiError) {
    let _ = sink.send(Frame::json(error.status, error.json()));
}

#[cfg(test)]
mod tests;

fn observe(
    emitter: &mut Emitter<ChannelSink>,
    timing: &mut Timing,
    event: StreamEvent<'_>,
) -> inference_core::Result<()> {
    timing.event(event);
    emit_event(emitter, event)
}
