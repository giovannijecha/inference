//! Translate the shared operation contract into native kernel launches.

use std::ops::Range;

use super::{
    Conv, Cuda, Kv, Logits, Matrix,
    buffer::Buffer,
    context::{Current, Kernel},
    dispatch::{dim, grid, launch, require},
    graph::Graph,
};
use crate::{
    Error, Result,
    limits::MAX_CONTEXT_TOKENS,
    ops::{Attention, Batch, Heads, LayerScratch, Ops, Sequence, TileSize, WeightType},
};

impl Cuda {
    pub(super) fn allocate(&self, count: usize, zero: bool) -> Result<Buffer> {
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| Error::invalid("CUDA buffer size overflow"))?;
        Buffer::new(&self.context, bytes, zero)
    }
}

impl Ops for Cuda {
    type Matrix = Matrix;
    type Vector = Buffer;
    type Buffer = Buffer;
    type Ids = Buffer;
    type Rotations = Buffer;
    type Conv = Conv;
    type Kv = Kv;
    type Logits = Logits;
    type Schedule = Option<Graph>;
    type Guard<'a> = Current<'a>;

    fn enter(&self) -> Result<Current<'_>> {
        self.context.enter()
    }

    fn tile_size(&self, context: usize) -> TileSize {
        TileSize {
            capacity: (if self.quant_planes() == 0 { 128 } else { 512 }).min(context),
            partial: true,
        }
    }

    fn reuse_workspace(&self) -> bool {
        true
    }

    fn lazy_scratch(&self) -> bool {
        true
    }

    fn reset_conv(&self, history: &mut Conv) -> Result<()> {
        history.history.clear()
    }

    fn prepare_batch(&self, batch: Batch, tokens: &[u32], ids: &mut Buffer) -> Result<()> {
        require(
            batch.count == tokens.len()
                && batch.count > 0
                && ids.len() > batch.count
                && batch.start + batch.count <= MAX_CONTEXT_TOKENS,
        )?;
        if tokens.len() == 1 {
            ids.upload_ids(&[dim(batch.start), tokens[0]])
        } else {
            let mut data = Vec::with_capacity(tokens.len() + 1);
            data.push(dim(batch.start));
            data.extend_from_slice(tokens);
            ids.upload_ids(&data)
        }
    }

    fn schedules_prefill(&self) -> bool {
        self.quant_planes() != 0 && !cfg!(feature = "cuda-timing")
    }

    fn execute_schedule(
        &self,
        schedule: &mut Option<Graph>,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        // Profiling synchronizes individual kernels and cannot be captured.
        if cfg!(feature = "cuda-timing") {
            return operation();
        }
        if schedule.is_none() {
            *schedule = Some(Graph::new(&self.context)?);
        }
        let graph = schedule.as_mut().expect("CUDA schedule");
        if !graph.is_ready() {
            graph.capture(|stream| self.context.on_stream(stream, operation))?;
        }
        // Replay on the legacy default stream after the sequence upload.
        // The caller's blocking logits/ID download completes this schedule.
        graph.launch_default()
    }

    fn begin_weights(&self) -> Result<()> {
        self.begin_weight_batch()
    }

    fn finish_weights(&self) -> Result<()> {
        self.finish_weight_batch()
    }

    fn matrix(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        bytes: Vec<u8>,
    ) -> Result<Matrix> {
        self.load_matrix(kind, columns, rows, bytes)
    }

    fn vector(&self, values: Vec<f32>) -> Result<Buffer> {
        let buffer = self.allocate(values.len(), false)?;
        buffer.upload_f32(&values)?;
        Ok(buffer)
    }

    fn scratch(&self, len: usize) -> Result<Buffer> {
        self.allocate(len, false)
    }

    fn projection_input(&self, width: usize, count: usize) -> Result<Buffer> {
        self.scratch(width * count)?
            .with_quant_batch_encoding(width, count, self.quant_planes())
    }

    fn normalized_input(&self, width: usize, count: usize) -> Result<Buffer> {
        Ok(self
            .scratch(width * count)?
            .with_quant_batch_encoding(width, count, self.quant_planes())?
            .for_encoded_producer())
    }

    fn layer_scratch(
        &self,
        width: usize,
        hidden: usize,
        heads: Heads,
        count: usize,
    ) -> Result<LayerScratch<Self>> {
        self.layer_buffers(width, hidden, heads, count)
    }

    fn ids(&self, capacity: usize) -> Result<Buffer> {
        self.allocate(capacity + 1, false)
    }

    fn rotation_buffer(&self, pairs: usize) -> Result<Buffer> {
        self.allocate(2 * pairs, false)
    }

    fn conv_state(&self, width: usize, taps: usize) -> Result<Conv> {
        Ok(Conv {
            history: self.allocate(width * taps, true)?,
            taps,
        })
    }

    fn kv_state(&self, context: usize, heads: Heads) -> Result<Kv> {
        self.kv_state_window(context, heads, None)
    }

    fn kv_state_window(&self, context: usize, heads: Heads, window: Option<usize>) -> Result<Kv> {
        require(context > 0 && context <= MAX_CONTEXT_TOKENS && window != Some(0))?;
        let capacity = window.map_or(context, |size| context.min(size));
        let len = capacity * heads.kv_width();
        Ok(Kv {
            keys: self.allocate(len, false)?,
            values: self.allocate(len, false)?,
            context,
            capacity,
        })
    }

    fn attention_scratch(&self, context: usize, heads: Heads) -> Result<Buffer> {
        let chunks = context.div_ceil(64);
        self.allocate(heads.query * chunks * (heads.width + 2), false)
    }

    fn logits_buffer(&self, vocab: usize) -> Result<Logits> {
        let blocks = vocab.div_ceil(1024).clamp(1, 256);
        Ok(Logits {
            values: self.allocate(vocab, false)?,
            partials: self.allocate(blocks * 3, false)?,
            selected: self.allocate(2, false)?,
            blocks,
        })
    }

    fn embedding(
        &self,
        matrix: &Matrix,
        width: usize,
        tokens: &[u32],
        ids: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        require(
            width == matrix.columns
                && !tokens.is_empty()
                && tokens.len() < ids.len()
                && tokens.iter().all(|&id| (id as usize) < matrix.rows)
                && out.len() >= tokens.len() * width,
        )?;
        let kind = match matrix.kind {
            WeightType::F32 => 0_u32,
            WeightType::Q8_0 => 8,
        };
        launch!(self, Embed, grid(tokens.len() * width, 256), 256;
            matrix.data.pointer(), ids.pointer(), out.pointer(),
            dim(width), dim(matrix.rows), dim(tokens.len()), kind)
    }

    fn rotations(
        &self,
        frequencies: &Buffer,
        sequence: Sequence<'_, Self>,
        dst: &mut Buffer,
    ) -> Result<()> {
        let batch = sequence.batch;
        let pairs = frequencies.len();
        let len = batch.count * pairs;
        require(batch.count > 0 && dst.len() >= 2 * len)?;
        launch!(self, Rotations, grid(len, 256), 256;
            frequencies.pointer(), dst.pointer(), dim(pairs), sequence.ids.pointer(), dim(batch.count))
    }

    fn project(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        self.project_matrix(matrix, input, output, count)
    }

    fn project_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        self.project_grouped(matrices, input, outputs, count)
    }

    fn gated_projection(
        &self,
        matrices: [&Matrix; 2],
        input: &Buffer,
        gate: &mut Buffer,
        up: &mut Buffer,
        count: usize,
        len: usize,
    ) -> Result<()> {
        self.project_gated(matrices, input, gate, up, count, len)
    }

    fn norm(
        &self,
        input: &Buffer,
        rows: Range<usize>,
        weights: &Buffer,
        epsilon: f32,
        output: &mut Buffer,
    ) -> Result<()> {
        self.normalize(input, rows, weights, epsilon, output)
    }

    fn residual(
        &self,
        input: &mut Buffer,
        branch: &mut Buffer,
        weights: &Buffer,
        epsilon: f32,
        count: usize,
    ) -> Result<()> {
        let width = weights.len();
        require(
            count != 0
                && width <= 4096
                && input.len() >= count * width
                && branch.len() >= count * width,
        )?;
        launch!(self, Residual, [dim(count), 1, 1], 256;
            input.pointer(), branch.pointer(), weights.pointer(), dim(width), epsilon)
    }

    fn residual_norm(
        &self,
        input: &mut Buffer,
        branch: &mut Buffer,
        weights: [&Buffer; 2],
        epsilon: f32,
        count: usize,
        normalized: &mut Buffer,
    ) -> Result<()> {
        self.normalize_residual(input, branch, weights, epsilon, count, normalized)
    }

    fn swiglu(&self, gate: &mut Buffer, up: &Buffer, len: usize) -> Result<()> {
        require(len > 0 && gate.len() >= len && up.len() >= len)?;
        launch!(self, SwiGlu, grid(len, 256), 256; gate.pointer(), up.pointer(), dim(len))
    }

    fn short_conv(
        &self,
        state: &mut Conv,
        sequence: Sequence<'_, Self>,
        width: usize,
        filter: &Buffer,
        packed: &mut Buffer,
        output: &mut Buffer,
    ) -> Result<()> {
        let batch = sequence.batch;
        require(
            batch.count > 0
                && filter.len() == width * state.taps
                && state.history.len() == filter.len()
                && packed.len() >= batch.count * 3 * width
                && output.len() >= batch.count * width,
        )?;
        if batch.count >= 8 {
            let grid = grid(width * batch.count, 256);
            launch!(self, ShortConvBatch, grid, 256;
                state.history.pointer(), filter.pointer(), packed.pointer(), output.pointer(),
                dim(width), dim(state.taps), sequence.ids.pointer(), dim(batch.count))?;
            launch!(self, ShortConvCommit, grid, 256;
                state.history.pointer(), packed.pointer(), dim(width), dim(state.taps),
                sequence.ids.pointer(), dim(batch.count))
        } else {
            let [digits, scales, flags] = self.producer_encoding(output, width, batch.count)?;
            launch!(self, ShortConv, grid(width, 256), 256;
                state.history.pointer(), filter.pointer(), packed.pointer(), output.pointer(),
                dim(width), dim(state.taps), sequence.ids.pointer(), dim(batch.count), digits, scales, flags)
        }
    }

    fn attention(&self, cache: &mut Kv, args: Attention<'_, Self>) -> Result<()> {
        let h = args.heads;
        let batch = args.sequence.batch;
        let width = h.width;
        let end = batch.start + batch.count;
        require(
            batch.count > 0
                && end <= cache.context
                && end <= MAX_CONTEXT_TOKENS
                && width.is_multiple_of(2)
                && width <= 512
                && h.kv > 0
                && h.query.is_multiple_of(h.kv)
                && args.q_norm.len() == width
                && args.k_norm.len() == width
                && args.rotations.len() >= width * batch.count
                && args.q.len() >= h.query_width() * batch.count
                && args.output.len() >= h.query_width() * batch.count
                && args.k.len() >= h.kv_width() * batch.count
                && args.v.len() >= h.kv_width() * batch.count
                && args.gates.len() >= h.query * batch.count
                && cache.capacity > 0
                && cache.capacity
                    == args
                        .window
                        .map_or(cache.context, |size| cache.context.min(size))
                && cache.keys.len() >= h.kv_width() * cache.capacity
                && cache.values.len() >= h.kv_width() * cache.capacity,
        )?;
        let ring_mask = if cache.capacity.is_power_of_two() {
            dim(cache.capacity - 1)
        } else {
            u32::MAX
        };
        let [digits, scales, flags] =
            self.producer_encoding(args.output, h.query_width(), batch.count)?;
        launch!(self, PrepareAttention, [dim(batch.count * (h.query + h.kv)), 1, 1], 128;
            args.q.pointer(), args.k.pointer(), args.v.pointer(), args.q_norm.pointer(),
            args.k_norm.pointer(), args.rotations.pointer(), cache.keys.pointer(),
            cache.values.pointer(), args.sequence.ids.pointer(), dim(h.query), dim(h.kv), dim(width),
            args.epsilon, dim(cache.capacity), dim(batch.count), dim(args.window.unwrap_or(0)),
            ring_mask)?;
        if batch.count == 1 && cache.context >= 128 {
            let chunks = cache.capacity.div_ceil(64);
            require(args.scores.len() >= h.query * chunks * (width + 2))?;
            if width == 128 {
                launch!(self, AttentionPartial128, [dim(h.query * chunks), 1, 1], 256;
                    args.q.pointer(), cache.keys.pointer(), cache.values.pointer(), args.scores.pointer(),
                    args.sequence.ids.pointer(), dim(h.query), dim(h.kv), dim(width),
                    dim(args.window.unwrap_or(0)), dim(cache.capacity), ring_mask, dim(chunks))?;
            } else {
                launch!(self, AttentionPartial, [dim(h.query * chunks), 1, 1], 128;
                    args.q.pointer(), cache.keys.pointer(), cache.values.pointer(), args.scores.pointer(),
                    args.sequence.ids.pointer(), dim(h.query), dim(h.kv), dim(width),
                    dim(args.window.unwrap_or(0)), dim(cache.capacity), ring_mask, dim(chunks))?;
            }
            let merge = if chunks <= 16 {
                Kernel::AttentionMerge
            } else {
                Kernel::AttentionMergeLong
            };
            launch!(self, (merge), [dim(h.query), 1, 1], 128;
                args.scores.pointer(), args.gates.pointer(), args.output.pointer(),
                dim(width), dim(chunks), digits, scales, flags)?;
        } else if width == 128 && batch.count >= 32 {
            let sharing = h.query / h.kv;
            let (head_shift, threads) = if sharing.is_multiple_of(4) {
                (2u32, 512u32)
            } else {
                (0, 256)
            };
            let heads = 1 << head_shift;
            let tokens = threads as usize / 32 / heads;
            launch!(self, AttentionBatch128, [dim(h.query / heads), dim(batch.count.div_ceil(tokens)), 1], threads;
                args.q.pointer(), args.k.pointer(), args.v.pointer(), cache.keys.pointer(),
                cache.values.pointer(), args.gates.pointer(), args.output.pointer(),
                args.sequence.ids.pointer(), dim(h.query), dim(h.kv), dim(width),
                dim(args.window.unwrap_or(0)), dim(cache.capacity), ring_mask, dim(batch.count), head_shift)?;
        } else {
            // Select by capacity, not the current position: captured schedules
            // can replay at later positions with the same batch shape.
            let attention = if cache.capacity <= 1024 {
                Kernel::Attention
            } else {
                Kernel::AttentionLong
            };
            launch!(self, (attention), [dim(batch.count * h.query), 1, 1], 128;
                args.q.pointer(), args.k.pointer(), args.v.pointer(), cache.keys.pointer(),
                cache.values.pointer(), args.gates.pointer(),
                args.output.pointer(), args.sequence.ids.pointer(), dim(h.query), dim(h.kv),
                dim(width), dim(args.window.unwrap_or(0)), dim(cache.capacity), ring_mask, digits, scales, flags)?;
        }
        if args.window.is_some() && batch.count > 1 {
            launch!(self, CommitAttention, [dim(batch.count.min(cache.capacity) * h.kv), 1, 1], 128;
                args.k.pointer(), args.v.pointer(), cache.keys.pointer(), cache.values.pointer(),
                args.sequence.ids.pointer(), dim(h.kv), dim(width), dim(cache.capacity),
                dim(batch.count), ring_mask)?;
        }
        Ok(())
    }

    fn logits(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        scratch: &mut Logits,
        host: &mut [f32],
    ) -> Result<()> {
        require(host.len() == matrix.rows)?;
        self.project(matrix, input, &mut scratch.values, 1)?;
        self.select_logits(scratch)
    }

    fn read_logits(&self, scratch: &Logits, host: &mut [f32]) -> Result<()> {
        scratch.values.download_f32(host)
    }

    fn read_greedy(&self, scratch: &Logits, _host: &mut [f32]) -> Result<Option<u32>> {
        let mut result = [0; 2];
        scratch.selected.download_ids(&mut result)?;
        if result[1] != 0 {
            return Err(Error::invalid("model produced non-finite logits"));
        }
        require((result[0] as usize) < scratch.values.len())?;
        Ok(Some(result[0]))
    }

    fn synchronize(&self) -> Result<()> {
        self.context.synchronize()
    }
}

impl Cuda {
    pub(super) fn select_logits(&self, scratch: &Logits) -> Result<()> {
        launch!(self, SelectPartial, [dim(scratch.blocks), 1, 1], 256;
            scratch.values.pointer(), dim(scratch.values.len()), scratch.partials.pointer())?;
        launch!(self, SelectFinal, [1, 1, 1], 256;
            scratch.partials.pointer(), dim(scratch.blocks), scratch.selected.pointer())
    }
}
