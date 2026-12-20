//! One compute owner; independent I/O, bounded admission and cooperative turns.

mod active;
mod group;
use group::{Command, Group};
use std::cell::RefCell;
pub(crate) mod capacity;
mod step;
mod timing;
pub(crate) use crate::transport::channel as transport;

use std::{
    collections::VecDeque,
    io,
    net::TcpListener,
    sync::mpsc::{RecvTimeoutError, TryRecvError},
    time::{Duration, Instant},
};

use super::{
    Server,
    dispatch::Request,
    error::ApiError,
    frames::{Frame, Sink},
};

use transport::{ChannelSink, Event, Transport};

const QUEUE_DEADLINE: Duration = Duration::from_secs(120);

struct Pending {
    id: u64,
    target: String,
    awaiting_release: bool,
    request: crate::transport::http::Request,
    sink: ChannelSink,
    received: Instant,
}

pub(super) fn run(server: &mut Server, listener: &TcpListener) -> io::Result<()> {
    let config = server.scheduling;
    // Active and queued requests can all retain a reader/writer, plus a
    // fixed allowance for control traffic. No unbounded connection threads.
    let workers = config.max_active + config.max_pending + 4;
    // A burst can arrive before any I/O worker runs. Stage every active
    // and pending connection plus control traffic, bounded by the worker cap.
    let ingress = workers;
    let transport = Transport::start(listener, workers, ingress)?;
    let owner = RefCell::new(server);
    let mut scheduler = Scheduler {
        owner: &owner,
        config,
        groups: VecDeque::new(),
        pending: VecDeque::new(),
    };
    let result = scheduler.run(&transport, workers * 2 + ingress);
    for mut group in scheduler.groups {
        group.send(Command::Shutdown);
    }
    result
}

struct Scheduler<'s, 'a> {
    owner: &'s RefCell<&'a mut Server>,
    config: crate::SchedulingConfig,
    groups: VecDeque<Group<'s>>,
    pending: VecDeque<Pending>,
}

impl<'s> Scheduler<'s, '_> {
    fn count(&self) -> usize {
        self.groups.iter().map(Group::len).sum()
    }
    fn requeue(&mut self, group: Group<'s>) {
        if group.len() > 0 {
            self.groups.push_back(group)
        } else {
            self.owner.borrow_mut().registry.touch(&group.id)
        }
    }
    fn advance(&mut self, mut group: Group<'s>, command: Command) {
        let n = group.len();
        group.send(command);
        if group.len() < n {
            for request in &mut self.pending {
                request.awaiting_release = false;
            }
        }
        self.requeue(group);
    }

    fn run(&mut self, transport: &Transport, event_budget: usize) -> io::Result<()> {
        loop {
            let was_idle = self.groups.is_empty();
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
            if self.groups.is_empty() {
                if self.pending.is_empty() {
                    self.handle(
                        transport
                            .recv()
                            .map_err(|_| io::Error::other("local transport stopped"))?,
                    )?;
                    self.admit();
                } else {
                    match transport.recv_timeout(Duration::from_millis(100)) {
                        Ok(event) => {
                            self.handle(event)?;
                            self.admit();
                        }
                        Err(RecvTimeoutError::Timeout) => (),
                        Err(RecvTimeoutError::Disconnected) => {
                            return Err(io::Error::other("local transport stopped"));
                        }
                    }
                }
            }
            // When transitioning from idle on a batching server, coalesce an
            // incoming burst (2 ms inter-arrival gap, 15 ms total cap) so
            // simultaneous requests share one batched prefill and decode cohort.
            if was_idle
                && !self.groups.is_empty()
                && self.config.max_batch > 1
                && self.groups.iter().any(|g| g.packed)
                && self.count() < self.config.max_active
            {
                let hard_deadline = Instant::now() + Duration::from_micros(15_000);
                while self.count() < self.config.max_active {
                    let Some(rem) = hard_deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    let wait = rem.min(Duration::from_micros(2000));
                    match transport.recv_timeout(wait) {
                        Ok(event) => {
                            self.handle(event)?;
                            self.admit();
                        }
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => {
                            return Err(io::Error::other("local transport stopped"));
                        }
                    }
                }
            }
            if !self.groups.is_empty() {
                let group = self.groups.pop_front().unwrap();
                self.advance(group, Command::Step);
            }
        }
    }

    fn handle(&mut self, event: Event) -> io::Result<()> {
        match event {
            Event::Fatal(e) => return Err(e),
            Event::Request {
                id,
                request,
                mut sink,
                received,
            } => {
                let action = {
                    let mut service = self.owner.borrow_mut();
                    service.state.stats.active = self.count();
                    service.state.stats.pending = self.pending.len();
                    service.route(request)
                };
                match action {
                    Err(e) => reject(&mut sink, e),
                    Ok(Request::Reply(frame)) => {
                        let _ = sink.send(frame);
                    }
                    Ok(Request::Generate(target, request)) => {
                        let pending = Pending {
                            id,
                            target,
                            awaiting_release: false,
                            request,
                            sink,
                            received,
                        };
                        let item = if self.pending.is_empty() {
                            self.start(pending)
                        } else {
                            Some(pending)
                        };
                        if let Some(mut item) = item {
                            if self.pending.len() >= self.config.max_pending {
                                reject(
                                    &mut item.sink,
                                    ApiError::new(429, "queue_full", "generation queue is full"),
                                );
                            } else {
                                self.pending.push_back(item);
                                self.admit();
                            }
                        }
                    }
                }
            }
            Event::Delivered {
                successful: true, ..
            } => {}
            Event::Delivered {
                id,
                successful: false,
            } => {
                self.pending.retain(|p| p.id != id);
                for _ in 0..self.groups.len() {
                    let g = self.groups.pop_front().unwrap();
                    self.advance(g, Command::Cancel(id));
                }
            }
        }
        Ok(())
    }

    fn admit(&mut self) {
        expire_pending(&mut self.pending, Instant::now());
        for _ in 0..self.pending.len() {
            if self.count() >= self.config.max_active {
                break;
            }
            let pending = self.pending.pop_front().unwrap();
            if let Some(wait) = self.start(pending) {
                self.pending.push_back(wait);
            }
        }
    }

    fn start(&mut self, mut pending: Pending) -> Option<Pending> {
        // A pinned conflict cannot clear until a lane completes. Avoid
        // loading and dropping the same weights on every token boundary.
        if self.count() >= self.config.max_active
            || (pending.awaiting_release && !self.groups.is_empty())
        {
            return Some(pending);
        }
        let target = &pending.target;
        let handle = self.owner.borrow_mut().acquire(target);
        let handle = match handle {
            Ok(h) => h,
            Err(e)
                if !self.groups.is_empty()
                    && matches!(e.code, "memory_pinned" | "memory_limit") =>
            {
                pending.awaiting_release = true;
                return Some(pending);
            }
            Err(e) => {
                reject(&mut pending.sink, e);
                return None;
            }
        };
        let idx = self.groups.iter().position(|g| g.id == *target);
        let mut group = idx
            .map(|i| self.groups.remove(i).unwrap())
            .unwrap_or_else(|| Group::new(target.clone(), handle, self.owner));
        group.send(Command::Start(pending));
        self.requeue(group);
        let mut service = self.owner.borrow_mut();
        service.state.stats.peak_active = service.state.stats.peak_active.max(self.count());
        None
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
    let body = if sink.messages {
        error.messages_json()
    } else {
        error.json()
    };
    let _ = sink.send(Frame::json(error.status, body));
}

#[cfg(test)]
mod tests;
