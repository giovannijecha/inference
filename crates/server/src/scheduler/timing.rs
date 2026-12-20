//! Optional numeric-only internal phase telemetry; no prompt or text logging.

use inference_engine::{Generation, GenerationEvent, StreamEvent, TurnPhase};
use std::time::{Duration, Instant};

pub(super) struct Timing {
    received: Instant,
    started: Option<Instant>,
    enabled: bool,
    prefill: Duration,
    decode: Duration,
    commit: Duration,
    tokens: Vec<u64>,
    visible: Option<u64>,
}

impl Timing {
    pub(super) fn new(received: Instant, enabled: bool) -> Self {
        Self {
            received,
            started: None,
            enabled,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
            commit: Duration::ZERO,
            tokens: Vec::new(),
            visible: None,
        }
    }

    /// Queue wait begins after the HTTP request has been read and ends
    /// before the first compute quantum. It excludes socket request upload.
    pub(super) fn begin(&mut self) -> Option<u64> {
        if self.started.is_some() {
            return None;
        }
        let started = Instant::now();
        self.started = Some(started);
        Some(us(started.duration_since(self.received)))
    }

    pub(super) fn elapsed(&self) -> Duration {
        self.started.unwrap_or(self.received).elapsed()
    }

    pub(super) fn event(&mut self, event: StreamEvent<'_>) {
        if !self.enabled {
            return;
        }
        match event {
            StreamEvent::Generation(GenerationEvent::Token(_)) => {
                self.tokens.push(us(self.received.elapsed()))
            }
            StreamEvent::Text(_) if self.visible.is_none() => {
                self.visible = Some(us(self.received.elapsed()))
            }
            _ => (),
        }
    }

    pub(super) fn work(&mut self, phase: TurnPhase, elapsed: Duration) {
        if !self.enabled {
            return;
        }
        match phase {
            TurnPhase::Prefill => self.prefill += elapsed,
            TurnPhase::Decode => self.decode += elapsed,
            TurnPhase::Commit => self.commit += elapsed,
        }
    }

    pub(super) fn log(&self, id: u64, generation: Option<&Generation>) {
        if !self.enabled {
            return;
        }
        let queue = self
            .started
            .map(|t| us(t.duration_since(self.received)))
            .unwrap_or(0);
        let (input, output) = generation.map_or((0, 0), |g| (g.input_tokens, g.tokens.len()));
        // Decode work is per-lane wall duration of its shared step, not
        // additive GPU time across lanes. ID timestamps include pauses.
        eprintln!(
            "inference_timing id={id} success={} input={input} output={output} queue_us={queue} prefill_work_us={} decode_work_us={} commit_work_us={} total_us={} first_visible_us={:?} id_times_us={:?}",
            generation.is_some(),
            us(self.prefill),
            us(self.decode),
            us(self.commit),
            us(self.received.elapsed()),
            self.visible,
            self.tokens
        );
    }
}

fn us(value: Duration) -> u64 {
    value.as_micros().min(u128::from(u64::MAX)) as u64
}
