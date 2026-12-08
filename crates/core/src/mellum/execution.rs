#[cfg(all(test, feature = "cuda"))]
mod debug_first;
#[cfg(feature = "cuda")]
mod pair;

use super::{
    Head, Network, Stage,
    config::{ACTIVE, EXPERTS, HEADS, INNER, VOCAB, WIDTH, WINDOW},
    experts::ExpertBuffers,
    routing::{Attention, RoutedOps},
};
use crate::{
    Error, Result, WorkspaceMemory,
    ops::{Batch, Ops, Sequence},
};

pub(crate) struct Workspace<D: Ops> {
    capacity: usize,
    context: usize,
    decode_schedule: D::Schedule,
    last_count: usize,
    cache: Vec<D::Kv>,
    ids: D::Ids,
    full: D::Rotations,
    local: D::Rotations,
    pub(super) hidden: D::Buffer,
    pub(super) normalized: D::Buffer,
    branch: D::Buffer,
    query: D::Buffer,
    key: D::Buffer,
    value: D::Buffer,
    attended: D::Buffer,
    scores: D::Buffer,
    experts: ExpertBuffers<D>,
    pub(super) logits: D::Logits,
}

impl<D: RoutedOps> Network<D> {
    pub(crate) fn context_limit(&self) -> usize {
        self.context_limit
    }

    pub(crate) fn session_memory(&self, context: usize, cuda: bool) -> WorkspaceMemory {
        self.stage
            .tile_memory(context, cuda, self.device.routed_tile(context))
            .plus(host_session())
    }

    pub(crate) fn workspace(&self, context: usize) -> Result<Box<Workspace<D>>> {
        if !(1..=self.context_limit()).contains(&context) {
            return Err(Error::invalid(
                "Mellum context exceeds native placement limit",
            ));
        }
        self.stage
            .tile_workspace(&self.device, context, self.device.routed_tile(context))
    }

    pub(crate) fn evaluate(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut Workspace<D>,
        host: Option<&mut [f32]>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        let d = &self.device;
        let _guard = d.enter()?;
        let mut position = start;
        for ids in tokens.chunks(work.capacity) {
            self.stage
                .tile(d, Some(&self.embedding), ids, position, work)?;
            position += ids.len();
        }
        self.stage.read_output(d, &self.output, work, host, greedy)
    }
}

impl<D: RoutedOps> Stage<D> {
    pub(super) fn session_memory(&self, context: usize, cuda: bool) -> WorkspaceMemory {
        self.tile_memory(context, cuda, 1)
    }

    pub(super) fn tile_memory(&self, context: usize, cuda: bool, cap: usize) -> WorkspaceMemory {
        let kv_rows: usize = self
            .sliding
            .iter()
            .map(|&local| if local { context.min(WINDOW) } else { context })
            .sum();
        let scratch = 4 * WIDTH
            + 2 * HEADS.query_width()
            + 2 * HEADS.kv_width()
            + 2 * INNER
            + EXPERTS
            + 2 * HEADS.width;
        let routing = if cuda || cap > 1 {
            (ACTIVE - 1) * (2 * INNER + WIDTH)
        } else {
            0
        };
        // Host scheduling keeps each route and can materialize up to two
        // padded activation rows per selected expert/token in the team panel.
        let team = if !cuda && cap > 1 {
            ACTIVE * (4 + 2 * WIDTH)
        } else {
            0
        };
        let state = 2 * HEADS.kv_width() * kv_rows + (scratch + routing + team) * cap;
        if cuda {
            let scores = HEADS.query * context.div_ceil(64) * (HEADS.width + 2);
            let plan = super::experts::group_plan_words(cap);
            WorkspaceMemory {
                host: 0,
                device: (state + scores + VOCAB + plan) * 4 + (1 << 20),
            }
        } else {
            WorkspaceMemory {
                host: (state + context) * 4,
                device: 0,
            }
        }
    }

    pub(super) fn workspace(&self, d: &D, context: usize) -> Result<Box<Workspace<D>>> {
        self.tile_workspace(d, context, 1)
    }

    pub(super) fn tile_workspace(
        &self,
        d: &D,
        context: usize,
        cap: usize,
    ) -> Result<Box<Workspace<D>>> {
        let _guard = d.enter()?;
        let cache = self
            .sliding
            .iter()
            .map(|&local| d.kv_state_window(context, HEADS, local.then_some(WINDOW)))
            .collect::<Result<_>>()?;
        Ok(Box::new(Workspace {
            cache,
            capacity: cap,
            context,
            decode_schedule: D::Schedule::default(),
            last_count: 0,
            ids: d.ids(cap)?,
            full: d.rotation_buffer(cap * HEADS.width / 2)?,
            local: d.rotation_buffer(cap * HEADS.width / 2)?,
            hidden: d.scratch(cap * WIDTH)?,
            normalized: d.normalized_input(WIDTH, cap)?,
            branch: d.scratch(cap * WIDTH)?,
            query: d.scratch(cap * HEADS.query_width())?,
            key: d.scratch(cap * HEADS.kv_width())?,
            value: d.scratch(cap * HEADS.kv_width())?,
            attended: d.scratch(cap * HEADS.query_width())?,
            scores: d.attention_scratch(context, HEADS)?,
            experts: ExpertBuffers::new(d, cap)?,
            logits: d.logits_buffer(VOCAB)?,
        }))
    }

    pub(super) fn read_output(
        &self,
        d: &D,
        head: &Head<D>,
        work: &mut Workspace<D>,
        host: Option<&mut [f32]>,
        greedy: bool,
    ) -> Result<Option<u32>> {
        if let Some(host) = host {
            d.norm(
                &work.hidden,
                work.last_count - 1..work.last_count,
                &head.norm,
                self.epsilon,
                &mut work.normalized,
            )?;
            d.logits(&head.matrix, &work.normalized, &mut work.logits, host)?;
            if greedy {
                d.read_greedy(&work.logits, host)
            } else {
                d.read_logits(&work.logits, host)?;
                Ok(None)
            }
        } else {
            d.synchronize()?;
            Ok(None)
        }
    }

    pub(super) fn step(
        &self,
        d: &D,
        embedding: Option<&D::Matrix>,
        token: u32,
        position: usize,
        w: &mut Workspace<D>,
    ) -> Result<()> {
        self.tile(d, embedding, std::slice::from_ref(&token), position, w)
    }

    pub(super) fn tile(
        &self,
        d: &D,
        embedding: Option<&D::Matrix>,
        tokens: &[u32],
        position: usize,
        w: &mut Workspace<D>,
    ) -> Result<()> {
        let count = tokens.len();
        if !(1..=w.capacity).contains(&count)
            || position
                .checked_add(count)
                .is_none_or(|end| end > w.context)
        {
            return Err(Error::invalid("Mellum tile capacity"));
        }
        let batch = Batch {
            start: position,
            count,
        };
        d.prepare_batch(batch, tokens, &mut w.ids)?;
        // The first eager tile materializes the immutable expert table. The
        // graph then binds this workspace's buffers and reads fresh IDs and
        // absolute positions from the device cursor on every replay.
        if count == 1 && w.last_count != 0 && d.device_routes() {
            let mut schedule = std::mem::take(&mut w.decode_schedule);
            let result = d.execute_schedule(&mut schedule, || {
                self.forward_tile(d, embedding, tokens, batch, w)
            });
            w.decode_schedule = schedule;
            result?;
        } else {
            self.forward_tile(d, embedding, tokens, batch, w)?;
        }
        w.last_count = count;
        Ok(())
    }

    fn forward_tile(
        &self,
        d: &D,
        embedding: Option<&D::Matrix>,
        tokens: &[u32],
        batch: Batch,
        w: &mut Workspace<D>,
    ) -> Result<()> {
        let count = batch.count;
        let sequence = Sequence { batch, ids: &w.ids };
        if let Some(matrix) = embedding {
            d.embedding(matrix, WIDTH, tokens, &w.ids, &mut w.hidden)?;
        }
        d.rotations(&self.full_freqs, sequence, &mut w.full)?;
        d.rotations(&self.local_freqs, sequence, &mut w.local)?;
        let epsilon = self.epsilon;
        for (index, (layer, &local)) in self.layers.iter().zip(&self.sliding).enumerate() {
            layer.project_attention(d, w, count, epsilon)?;
            d.attend_row(
                &mut w.cache[index],
                Attention {
                    sequence: Sequence { batch, ids: &w.ids },
                    window: local.then_some(WINDOW),
                    epsilon,
                    amplitude: if local { 1.0 } else { self.amplitude },
                    query_norm: &layer.query_norm,
                    key_norm: &layer.key_norm,
                    rotations: if local { &w.local } else { &w.full },
                    query: &mut w.query,
                    key: &mut w.key,
                    value: &w.value,
                    scores: &mut w.scores,
                    output: &mut w.attended,
                },
            )?;
            #[cfg(all(test, feature = "cuda"))]
            layer.finish_attention(d, w, count, epsilon, index, Some(batch.start))?;
            #[cfg(not(all(test, feature = "cuda")))]
            layer.finish_attention(d, w, count, epsilon)?;
        }
        Ok(())
    }
}

impl<D: Ops> Workspace<D> {
    pub(crate) fn tile_capacity(&self) -> usize {
        self.capacity
    }
}

impl<D: RoutedOps> super::Layer<D> {
    fn project_attention(
        &self,
        d: &D,
        w: &mut Workspace<D>,
        count: usize,
        epsilon: f32,
    ) -> Result<()> {
        d.norm(
            &w.hidden,
            0..count,
            &self.attention_norm,
            epsilon,
            &mut w.normalized,
        )?;
        let matrices = [&self.query, &self.key, &self.value];
        let outputs = [&mut w.query, &mut w.key, &mut w.value];
        if (2..8).contains(&count) {
            for (matrix, out) in matrices.into_iter().zip(outputs) {
                d.project_rows(matrix, &w.normalized, out, count)?;
            }
            Ok(())
        } else {
            d.project_group(matrices, &w.normalized, outputs, count)
        }
    }

    fn finish_attention(
        &self,
        d: &D,
        w: &mut Workspace<D>,
        count: usize,
        epsilon: f32,
        #[cfg(all(test, feature = "cuda"))] layer_index: usize,
        #[cfg(all(test, feature = "cuda"))] position: Option<usize>,
    ) -> Result<()> {
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_attribution::capture(
                d,
                &w.hidden,
                layer_index,
                position,
                count,
                WIDTH,
                super::route_attribution::Point::LayerInput,
            )?;
            super::route_attribution::capture(
                d,
                &w.attended,
                layer_index,
                position,
                count,
                HEADS.query_width(),
                super::route_attribution::Point::Attended,
            )?;
        }
        d.project_rows(&self.output, &w.attended, &mut w.branch, count)?;
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_attribution::capture(
                d,
                &w.branch,
                layer_index,
                position,
                count,
                WIDTH,
                super::route_attribution::Point::AttentionBranch,
            )?;
        }
        d.accumulate(&mut w.hidden, &w.branch, 1.0, false, count * WIDTH)?;
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_attribution::capture(
                d,
                &w.hidden,
                layer_index,
                position,
                count,
                WIDTH,
                super::route_attribution::Point::PostAttention,
            )?;
        }
        d.norm(
            &w.hidden,
            0..count,
            &self.ffn_norm,
            epsilon,
            &mut w.normalized,
        )?;
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_attribution::capture(
                d,
                &w.normalized,
                layer_index,
                position,
                count,
                WIDTH,
                super::route_attribution::Point::RouterInput,
            )?;
        }
        d.project_rows(&self.router, &w.normalized, &mut w.experts.router, count)?;
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_attribution::capture(
                d,
                &w.experts.router,
                layer_index,
                position,
                count,
                EXPERTS,
                super::route_attribution::Point::RouterScores,
            )?;
        }
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_trace::capture(d, &w.experts.router, layer_index, position, count)?;
            super::route_trace::apply_frozen(
                d,
                &mut w.experts.router,
                layer_index,
                position,
                count,
            )?;
        }
        d.mix_experts(self, &w.normalized, &mut w.branch, &mut w.experts, count)?;
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_trace::capture_selected(
                d,
                &w.experts.router,
                layer_index,
                position,
                count,
            )?;
        }
        d.accumulate(&mut w.hidden, &w.branch, 1.0, false, count * WIDTH)?;
        #[cfg(all(test, feature = "cuda"))]
        if let Some(position) = position {
            super::route_attribution::capture(
                d,
                &w.hidden,
                layer_index,
                position,
                count,
                WIDTH,
                super::route_attribution::Point::LayerOutput,
            )?;
        }
        Ok(())
    }
}

pub(super) fn host_session() -> WorkspaceMemory {
    WorkspaceMemory {
        host: VOCAB * 40 + (4 << 20),
        device: 0,
    }
}
