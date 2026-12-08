//! A candidate can occupy one provisional KV row. The public session consumes
//! one input at a time and publishes only the target's next-token decision.

use super::{
    Head, Network, Workspace,
    config::{VOCAB, WIDTH},
    draft::{self, Draft, DraftOps, DraftWorkspace},
};
use crate::{Error, Result, Tokenizer, sampling::argmax};

pub(crate) trait Target<D: DraftOps> {
    type State;
    fn tail(&self) -> (&D, &Head<D>, f32);
    fn workspace_tail(state: &mut Self::State) -> &mut Workspace<D>;
    fn forward_input(&self, tokens: &[u32], start: usize, state: &mut Self::State) -> Result<()>;

    fn normalize(&self, state: &mut Self::State, row: usize, out: &mut D::Buffer) -> Result<()> {
        let (device, head, epsilon) = self.tail();
        let _guard = device.enter()?;
        device.norm(
            &Self::workspace_tail(state).hidden,
            row..row + 1,
            &head.norm,
            epsilon,
            out,
        )
    }

    fn scores(
        &self,
        state: &mut Self::State,
        hidden: &D::Buffer,
        host: &mut [f32],
        greedy: bool,
    ) -> Result<Option<u32>> {
        let (device, head, _) = self.tail();
        let _guard = device.enter()?;
        let logits = &mut Self::workspace_tail(state).logits;
        device.logits(&head.matrix, hidden, logits, host)?;
        if greedy {
            if let Some(id) = device.read_greedy(logits, host)? {
                return Ok(Some(id));
            }
            if host.iter().any(|x| !x.is_finite()) {
                return Err(Error::invalid("non-finite target logits"));
            }
            Ok(Some(argmax(host)))
        } else {
            device.read_logits(logits, host)?;
            Ok(None)
        }
    }
}

impl<D: DraftOps> Target<D> for Network<D> {
    type State = Workspace<D>;
    fn tail(&self) -> (&D, &Head<D>, f32) {
        (&self.device, &self.output, self.stage.epsilon)
    }
    fn workspace_tail(state: &mut Self::State) -> &mut Workspace<D> {
        state
    }
    fn forward_input(&self, ids: &[u32], start: usize, work: &mut Self::State) -> Result<()> {
        let _guard = self.device.enter()?;
        self.stage
            .tile(&self.device, Some(&self.embedding), ids, start, work)
    }
}

#[cfg(feature = "cuda")]
impl Target<crate::cuda::Cuda> for super::Hybrid {
    type State = super::HybridWorkspace;
    fn tail(&self) -> (&crate::cuda::Cuda, &Head<crate::cuda::Cuda>, f32) {
        (&self.gpu, &self.output, self.device_layers.epsilon)
    }
    fn workspace_tail(state: &mut Self::State) -> &mut Workspace<crate::cuda::Cuda> {
        &mut state.device
    }
    fn forward_input(&self, ids: &[u32], start: usize, work: &mut Self::State) -> Result<()> {
        self.forward(ids, start, work)
    }
}

struct Pending {
    token: u32,
    next: u32,
}

pub(crate) struct Lookahead<'a, D: DraftOps> {
    head: &'a Draft<D>,
    tokenizer: &'a Tokenizer,
    draft_state: DraftWorkspace<D>,
    previous: D::Buffer,
    future: D::Buffer,
    scratch: Vec<f32>,
    pending: Option<Pending>,
    context: usize,
    pub(crate) proposed: usize,
    pub(crate) accepted: usize,
}

impl<'a, D: DraftOps> Lookahead<'a, D> {
    pub(crate) fn new(
        head: &'a Draft<D>,
        device: &D,
        tokenizer: &'a Tokenizer,
        context: usize,
    ) -> Result<Self> {
        let draft_state = head.workspace(device, context)?;
        let _guard = device.enter()?;
        Ok(Self {
            head,
            tokenizer,
            draft_state,
            previous: device.scratch(WIDTH)?,
            future: device.scratch(WIDTH)?,
            scratch: vec![0.0; VOCAB],
            pending: None,
            context,
            proposed: 0,
            accepted: 0,
        })
    }

    pub(crate) fn evaluate<T: Target<D>>(
        &mut self,
        target: &T,
        state: &mut T::State,
        mut tokens: &[u32],
        mut position: usize,
        host: Option<&mut [f32]>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        let (d, _, _) = target.tail();
        if let Some(p) = self.pending.take()
            && tokens.first() == Some(&p.token)
        {
            // The target evaluated this exact row when it verified the pair.
            // Bring the draft up to date using the preceding *target* hidden.
            self.head.advance(
                d,
                p.token,
                Some(&self.previous),
                position,
                &mut self.draft_state,
                None,
            )?;
            std::mem::swap(&mut self.previous, &mut self.future);
            tokens = &tokens[1..];
            position += 1;
            if tokens.is_empty() && greedy {
                return Ok(Some(p.next));
            }
        }
        if let [id] = tokens
            && greedy
            && position + 1 < self.context
            && !self.tokenizer.is_stop(*id)
        {
            return self.verify(target, state, *id, position).map(Some);
        }
        // Prompt evaluation is layer-major on the target. Prime the draft
        // with each actual predecessor in the resulting causal tile.
        let capacity = T::workspace_tail(state).tile_capacity();
        for tile in tokens.chunks(capacity) {
            target.forward_input(tile, position, state)?;
            for (row, &id) in tile.iter().enumerate() {
                let prev = (position > 0).then_some(&self.previous);
                self.head
                    .advance(d, id, prev, position, &mut self.draft_state, None)?;
                target.normalize(state, row, &mut self.previous)?;
                position += 1;
            }
        }
        if let Some(logits) = host {
            target.scores(state, &self.previous, logits, greedy)
        } else {
            let _guard = d.enter()?;
            d.synchronize()?;
            Ok(None)
        }
    }

    fn verify<T: Target<D>>(
        &mut self,
        target: &T,
        work: &mut T::State,
        id: u32,
        position: usize,
    ) -> Result<u32> {
        let d = target.tail().0;
        let candidate = self
            .head
            .advance(
                d,
                id,
                (position > 0).then_some(&self.previous),
                position,
                &mut self.draft_state,
                Some(&mut self.scratch),
            )?
            .ok_or_else(|| Error::invalid("draft did not produce a candidate"))?;
        self.proposed += 1;
        let pair = T::workspace_tail(work).tile_capacity() >= 2;
        if pair {
            target.forward_input(&[id, candidate], position, work)?;
        } else {
            target.forward_input(&[id], position, work)?;
        }
        target.normalize(work, 0, &mut self.previous)?;
        let actual = target
            .scores(work, &self.previous, &mut self.scratch, true)?
            .ok_or_else(|| Error::invalid("target did not verify candidate"))?;
        if let Some(token) =
            draft::confirmed(id, candidate, actual, self.context - position, |token| {
                self.tokenizer.is_stop(token)
            })?
        {
            if !pair {
                target.forward_input(&[candidate], position + 1, work)?;
            }
            target.normalize(work, usize::from(pair), &mut self.future)?;
            let next = target
                .scores(work, &self.future, &mut self.scratch, true)?
                .ok_or_else(|| Error::invalid("missing verified continuation"))?;
            self.pending = Some(Pending { token, next });
            self.accepted += 1;
        }
        // After rejection the logical end is immediately after id. The next
        // append overwrites the unused row. Mellum has no recurrent state,
        // and any evicted local key predates that next query's window.
        Ok(actual)
    }
}
