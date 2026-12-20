//! A pinned future owns a model lease and its borrowing turns. Polling is
//! synchronous on the sole compute owner, one command per scheduler visit.
use super::{
    Pending,
    active::{Active, PendingOutput},
    reject,
};
use crate::{ModelView, Server, dispatch::Prepared, registry::ModelHandle};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    future::{Future, poll_fn},
    pin::Pin,
    rc::Rc,
    task::{Context, Poll, Waker},
};

pub(super) enum Command {
    Start(Pending),
    Step,
    Cancel(u64),
    Shutdown,
}

struct Mailbox {
    command: Cell<Option<Command>>,
    count: Cell<usize>,
}

pub(super) struct Group<'s> {
    pub id: String,
    pub packed: bool,
    mailbox: Rc<Mailbox>,
    task: Pin<Box<dyn Future<Output = ()> + 's>>,
}

impl<'s> Group<'s> {
    pub fn new(id: String, handle: ModelHandle, service: &'s RefCell<&mut Server>) -> Self {
        let packed = handle.model.supports_batched_prefill();
        let mailbox = Rc::new(Mailbox {
            command: Cell::new(None),
            count: Cell::new(0),
        });
        let inbox = mailbox.clone();
        let name = id.clone();
        let task = Box::pin(async move {
            let model = handle.model;
            let mut active = VecDeque::new();
            let mut streak = 0;
            poll_fn(|_| {
                let Some(command) = inbox.command.take() else {
                    return Poll::Pending;
                };
                let mut service = service.borrow_mut();
                let mut batch = Batch {
                    server: service.view(&name, &model, handle.context),
                    active: std::mem::take(&mut active),
                    decode_streak: streak,
                };
                match command {
                    Command::Step => batch.step(),
                    Command::Start(pending) => batch.start(pending),
                    Command::Cancel(id) => {
                        if let Some(i) = batch.active.iter().position(|j| j.id == id) {
                            batch
                                .active
                                .remove(i)
                                .unwrap()
                                .cancel_drop(&mut batch.server);
                        }
                    }
                    Command::Shutdown => {
                        for job in batch.active {
                            job.cancel_drop(&mut batch.server);
                        }
                        return Poll::Ready(());
                    }
                }
                streak = batch.decode_streak;
                active = batch.active;
                inbox.count.set(active.len());
                Poll::Pending
            })
            .await
        });
        Self {
            id,
            packed,
            task,
            mailbox,
        }
    }

    pub fn send(&mut self, command: Command) {
        self.mailbox.command.set(Some(command));
        let _ = self
            .task
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()));
    }
    pub fn len(&self) -> usize {
        self.mailbox.count.get()
    }
}

pub(super) struct Batch<'a, 's> {
    pub server: ModelView<'a, 's>,
    pub active: VecDeque<Active<'a>>,
    pub decode_streak: usize,
}
impl Batch<'_, '_> {
    fn start(&mut self, pending: Pending) {
        let Pending {
            id,
            request,
            mut sink,
            received,
            ..
        } = pending;
        let timing = self.server.scheduling.timing;
        let job = self
            .server
            .classify(request)
            .and_then(|action| self.server.prepare(action));
        let lane = match job {
            Err(error) => return reject(&mut sink, error),
            Ok(Prepared::Generation(job)) => {
                Active::from_generation(PendingOutput { id, sink, received }, *job, timing)
            }
            Ok(Prepared::Chat(job)) => {
                Active::from_chat(PendingOutput { id, sink, received }, *job, timing)
            }
        };
        self.active.push_back(lane);
    }
}
