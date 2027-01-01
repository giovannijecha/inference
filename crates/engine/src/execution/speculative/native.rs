//! Run a native prediction head and prompt lookup through the same verifier.
//! The recipe owns physical state slots, embedding staging and target operations.
use super::{
    adaptive::{AdaptiveSpeculator, DraftSource},
    rejection::sample_from_dist,
    verify::{self, DraftChoice},
};
use crate::{Result, Tokenizer, execution::sampling::Sampler};
use std::time::Instant;

pub(crate) enum Prediction<'a> {
    Token(u32),
    Scores(&'a [f32]),
}

/// One verified row follows each input. A native draft advances its first
/// state slot already, while a lookup draft needs to sync the input as well.
pub(crate) trait Head {
    fn predict(&mut self, input: u32, step: usize, greedy: bool) -> Result<Prediction<'_>>;
    fn stage_state(&mut self, step: usize) -> Result<()>;
    fn plain(
        &mut self,
        input: u32,
        host: &mut [f32],
        sampler: &mut Sampler,
        keep_sync: bool,
    ) -> Result<(u32, f64)>;
    fn evaluate(&mut self, tokens: &[u32], batched: bool) -> Result<()>;
    fn batch_winners(&mut self, rows: usize) -> Result<Option<Vec<u32>>>;
    fn score(&mut self, row: usize, host: &mut [f32], greedy: bool) -> Result<Option<u32>>;
    fn rewind(&mut self, committed: &[u32], batched: bool) -> Result<()>;
    fn sync(&mut self, committed: &[u32], include_input: bool) -> Result<()>;
    fn record(&mut self, stats: StepStats);
}

#[derive(Default)]
pub(crate) struct StepStats {
    pub proposed: usize,
    pub accepted: usize,
    pub draft_ns: u64,
    pub trunk_ns: u64,
    pub lm_ns: u64,
    pub rollback_ns: u64,
    pub sync_ns: u64,
}

pub(crate) struct Window {
    token: u32,
    depth: usize,
    aligned: bool,
    batch_capacity: usize,
}

impl Window {
    pub fn new(
        tokens: &[u32],
        position: usize,
        context: usize,
        synced_at: Option<usize>,
        paused: bool,
        tokenizer: &Tokenizer,
    ) -> Option<Self> {
        let [token] = *tokens else { return None };
        let aligned = synced_at? == position.checked_sub(1)?;
        let room = context.checked_sub(position)?.checked_sub(1)?;
        if (!aligned && !paused) || room == 0 || tokenizer.is_stop(token) {
            return None;
        }
        Some(Self {
            token,
            depth: room,
            aligned,
            batch_capacity: 1,
        })
    }

    pub fn limit(mut self, depth: usize, batch_capacity: usize) -> Self {
        self.depth = self.depth.min(depth);
        self.batch_capacity = batch_capacity;
        self
    }

    pub fn run(
        self,
        head: &mut impl Head,
        host: &mut [f32],
        sampler: &mut Sampler,
        tokenizer: &Tokenizer,
        spec: &mut AdaptiveSpeculator,
    ) -> Result<(u32, Vec<(u32, u32)>)> {
        let start = Instant::now();
        let greedy = sampler.is_greedy();
        let choice =
            verify::choose_hybrid_draft(spec, self.depth, self.aligned, |id| tokenizer.is_stop(id));
        let sync = self.aligned && !spec.controller.is_mtp_paused();
        let mut distributions = Vec::new();
        let (source, drafts) = match choice {
            DraftChoice::None => {
                let (id, elapsed) = head.plain(self.token, host, sampler, sync)?;
                spec.controller
                    .record_step(DraftSource::None, 0, 0, elapsed);
                return Ok((id, Vec::new()));
            }
            DraftChoice::Ngram(drafts) => (DraftSource::Ngram, drafts),
            DraftChoice::Native(depth) => {
                let mut drafts = Vec::with_capacity(depth);
                let mut input = self.token;
                for step in 0..depth {
                    let id = match head.predict(input, step, greedy)? {
                        Prediction::Token(id) => id,
                        Prediction::Scores(logits) => {
                            let distribution = sampler.distribution(logits)?;
                            let id = sample_from_dist(&distribution, sampler.draw_unit());
                            distributions.push(distribution);
                            id
                        }
                    };
                    drafts.push(id);
                    head.stage_state(step)?;
                    if tokenizer.is_stop(id) {
                        break;
                    }
                    input = id;
                }
                (DraftSource::Mtp, drafts)
            }
        };
        let drafted = Instant::now();
        let tokens = verify::verification_tokens(self.token, &drafts);
        let batched = self.batch_capacity >= tokens.len();
        head.evaluate(&tokens, batched)?;
        let forwarded = Instant::now();
        let winners = if greedy && batched {
            head.batch_winners(tokens.len())?
        } else {
            None
        };
        let projected = Instant::now();
        let rows = (source == DraftSource::Mtp).then_some(distributions.as_slice());
        let acceptance = verify::verify(
            &drafts,
            rows,
            host,
            sampler,
            |t| tokenizer.is_stop(t),
            |row, host, greedy| match &winners {
                Some(ids) => Ok(Some(ids[row])),
                None => head.score(row, host, greedy),
            },
        )?;
        let verified = Instant::now();
        let count = acceptance.commit(drafts.len(), |n| head.rewind(&tokens[..n], batched))?;
        let rolled_back = Instant::now();
        if sync {
            head.sync(&tokens[..count], source == DraftSource::Ngram)?;
        }
        let synced = Instant::now();
        spec.controller.record_step(
            source,
            drafts.len(),
            acceptance.count,
            start.elapsed().as_secs_f64() * 1000.,
        );
        head.record(StepStats {
            proposed: drafts.len(),
            accepted: acceptance.count,
            draft_ns: (drafted - start).as_nanos() as u64,
            trunk_ns: (forwarded - drafted).as_nanos() as u64,
            lm_ns: (projected - forwarded).as_nanos() as u64,
            rollback_ns: (rolled_back - verified).as_nanos() as u64,
            sync_ns: (synced - rolled_back).as_nanos() as u64,
        });
        acceptance.complete(&drafts, host, sampler, |row, host, greedy| match &winners {
            Some(ids) => Ok(Some(ids[row])),
            None => head.score(row, host, greedy),
        })
    }
}
