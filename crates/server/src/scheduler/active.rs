//! Unified active generation lane for the concurrent scheduler:
//! serves `/v1/responses` and `/v1/chat/completions` inside
//! one shared chunked-prefill and continuous-batching decode loop.

use std::time::Instant;

use inference_engine::{
    BatchLane, ConstrainedTurn, Conversation, Error, Generation, StreamEvent, TurnPhase,
    WorkspaceMemory,
};

use super::{
    super::{
        ModelView,
        chat_exec::{ChatEmitter, ChatJob},
        dispatch::GenerationJob,
        emit_event,
        response::Emitter,
    },
    timing::Timing,
    transport::ChannelSink,
};

pub(super) struct PendingOutput {
    pub(super) id: u64,
    pub(super) sink: ChannelSink,
    pub(super) received: Instant,
}

enum Lane<'a> {
    Conversation {
        conversation: Conversation<'a>,
        reservation: WorkspaceMemory,
        emitter: Emitter<ChannelSink>,
    },
    Chat {
        turn: ConstrainedTurn<'a>,
        reservation: WorkspaceMemory,
        emitter: ChatEmitter<ChannelSink>,
    },
}

pub(super) struct Active<'a> {
    pub(super) id: u64,
    lane: Lane<'a>,
    timing: Timing,
}

impl<'a> Active<'a> {
    pub(super) fn from_generation(
        request: PendingOutput,
        job: GenerationJob<'a>,
        timing: bool,
    ) -> Self {
        Self {
            id: request.id,
            lane: Lane::Conversation {
                conversation: job.conversation,
                reservation: job.reservation,
                emitter: Emitter::new(request.sink, job.kind, job.streaming),
            },
            timing: Timing::new(request.received, timing),
        }
    }

    pub(super) fn from_chat(request: PendingOutput, job: ChatJob<'a>, timing: bool) -> Self {
        Self {
            id: request.id,
            lane: Lane::Chat {
                turn: job.turn,
                reservation: job.reservation,
                emitter: ChatEmitter::new(request.sink, job.meta),
            },
            timing: Timing::new(request.received, timing),
        }
    }

    pub(super) fn begin(&mut self) {
        if let Some(wait) = self.timing.begin() {
            match &mut self.lane {
                Lane::Conversation { emitter, .. } => emitter.set_queue_wait(wait),
                Lane::Chat { emitter, .. } => emitter.set_queue_wait(wait),
            }
        }
    }

    pub(super) fn phase(&self) -> Option<TurnPhase> {
        match &self.lane {
            Lane::Conversation { conversation, .. } => conversation.turn_phase(),
            Lane::Chat { turn, .. } => Some(turn.turn_phase()),
        }
    }

    pub(super) fn prefill_quantum(&self) -> usize {
        match &self.lane {
            Lane::Conversation { conversation, .. } => conversation.prefill_quantum(),
            Lane::Chat { turn, .. } => turn.prefill_quantum(),
        }
    }

    pub(super) fn record_work(&mut self, phase: TurnPhase, elapsed: std::time::Duration) {
        self.timing.work(phase, elapsed);
    }

    pub(super) fn advance(
        &mut self,
        quantum: usize,
    ) -> inference_engine::Result<Option<Generation>> {
        let timing = &mut self.timing;
        match &mut self.lane {
            Lane::Conversation {
                conversation,
                emitter,
                ..
            } => conversation.advance_turn(quantum, |event| {
                timing.event(event);
                emit_event(emitter, event)
            }),
            Lane::Chat { turn, emitter, .. } => turn.advance(quantum, |event| {
                timing.event(event);
                if let StreamEvent::Text(chunk) = event {
                    emitter.text(chunk)?;
                }
                Ok(())
            }),
        }
    }

    pub(super) fn is_constrained_prefill(&self) -> bool {
        matches!(&self.lane, Lane::Chat { turn, .. } if turn.turn_phase() == TurnPhase::Prefill)
    }

    pub(super) fn split_for_constrained_batch<'b>(
        &'b mut self,
    ) -> (&'b mut ConstrainedTurn<'a>, BatchObserver<'b>) {
        let timing = &mut self.timing;
        match &mut self.lane {
            Lane::Chat { turn, emitter, .. } => (turn, BatchObserver::Chat(emitter, timing)),
            Lane::Conversation { .. } => unreachable!("expected constrained chat lane"),
        }
    }

    pub(super) fn split_for_batch<'b>(&'b mut self) -> (BatchLane<'a, 'b>, BatchObserver<'b>) {
        let timing = &mut self.timing;
        match &mut self.lane {
            Lane::Conversation {
                conversation,
                emitter,
                ..
            } => (
                BatchLane::Conversation(conversation),
                BatchObserver::Conversation(emitter, timing),
            ),
            Lane::Chat { turn, emitter, .. } => (
                BatchLane::Constrained(turn),
                BatchObserver::Chat(emitter, timing),
            ),
        }
    }

    pub(super) fn complete(
        self,
        server: &mut ModelView<'a, '_>,
        generation: Generation,
        allow_disk_flush: bool,
    ) {
        server.record(&generation, self.timing.elapsed());
        self.timing.log(self.id, Some(&generation));
        match self.lane {
            Lane::Conversation {
                mut conversation,
                reservation,
                mut emitter,
            } => {
                if emitter.complete(&generation).is_ok() && allow_disk_flush {
                    conversation.flush_pending_disk_cache();
                }
                drop(conversation);
                server
                    .state
                    .budget
                    .release(&server.config.model_id, reservation);
            }
            Lane::Chat {
                mut turn,
                reservation,
                mut emitter,
            } => {
                let _ = emitter.complete(&generation);
                if !allow_disk_flush {
                    turn.skip_pending_disk_cache();
                }
                drop(turn);
                server
                    .state
                    .budget
                    .release(&server.config.model_id, reservation);
            }
        }
    }

    pub(super) fn fail(self, server: &mut ModelView<'a, '_>, error: Error) {
        self.timing.log(self.id, None);
        match self.lane {
            Lane::Conversation {
                mut conversation,
                reservation,
                mut emitter,
            } => {
                conversation.cancel_turn();
                let _ = emitter.fail(error.into());
                drop(conversation);
                server
                    .state
                    .budget
                    .release(&server.config.model_id, reservation);
            }
            Lane::Chat {
                mut turn,
                reservation,
                mut emitter,
            } => {
                turn.cancel();
                let _ = emitter.fail(error.into());
                drop(turn);
                server
                    .state
                    .budget
                    .release(&server.config.model_id, reservation);
            }
        }
    }

    pub(super) fn cancel_drop(self, server: &mut ModelView<'a, '_>) {
        self.timing.log(self.id, None);
        match self.lane {
            Lane::Conversation {
                mut conversation,
                reservation,
                ..
            } => {
                conversation.cancel_turn();
                drop(conversation);
                server
                    .state
                    .budget
                    .release(&server.config.model_id, reservation);
            }
            Lane::Chat {
                mut turn,
                reservation,
                ..
            } => {
                turn.cancel();
                drop(turn);
                server
                    .state
                    .budget
                    .release(&server.config.model_id, reservation);
            }
        }
    }
}

pub(super) enum BatchObserver<'b> {
    Conversation(&'b mut Emitter<ChannelSink>, &'b mut Timing),
    Chat(&'b mut ChatEmitter<ChannelSink>, &'b mut Timing),
}

impl BatchObserver<'_> {
    pub(super) fn observe(&mut self, event: StreamEvent<'_>) -> inference_engine::Result<()> {
        match self {
            Self::Conversation(emitter, timing) => {
                timing.event(event);
                emit_event(emitter, event)
            }
            Self::Chat(emitter, timing) => {
                timing.event(event);
                if let StreamEvent::Text(chunk) = event {
                    emitter.text(chunk)?;
                }
                Ok(())
            }
        }
    }
}
