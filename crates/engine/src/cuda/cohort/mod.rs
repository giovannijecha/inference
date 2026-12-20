//! CUDA operations for independent one-token decode lanes.

mod control;
pub(crate) use control::Controls;
mod lanes;
mod packed;
pub(crate) use packed::Packed;
mod buffers;
mod paged;
#[cfg(test)]
pub(crate) use paged::BatchGraphKey;
pub(crate) use paged::{DecodeShape, PagedBatch};
mod projection;
pub(crate) use buffers::upload_pointer_columns;
pub(crate) use lanes::{Lanes, upload_block_table, upload_positions};

use crate::{
    Error, Result,
    cuda::{
        Cuda, Logits, Matrix,
        device::{
            buffer::Buffer,
            context::Kernel,
            dispatch::{dim, grid, launch, require},
        },
        sampling,
    },
    format::limits::MAX_CONTEXT_TOKENS,
    ops::{Attention, Cohort, CohortOps, Heads, LaneOutput, Ops, StateRef, WeightType},
};

const DESCRIPTOR_WORDS: usize = 6;
const MAX_LANES: usize = 8;

fn control_words(count: usize, layers: usize) -> Result<usize> {
    require((2..=MAX_LANES).contains(&count) && layers > 0)?;
    1usize
        .checked_add(2 * count)
        .and_then(|n| n.checked_add(DESCRIPTOR_WORDS.checked_mul(count)?.checked_mul(layers)?))
        .ok_or_else(|| Error::invalid("CUDA cohort control size overflow"))
}

fn push_pointer(words: &mut Vec<u32>, pointer: u64) {
    words.push(pointer as u32);
    words.push((pointer >> 32) as u32);
}

impl CohortOps for Cuda {
    fn cohort_project(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        if matrix.kind != WeightType::Q8_0 || !(2..=8).contains(&count) {
            return self.project(matrix, input, output, count);
        }
        require(input.len() >= count * matrix.columns && output.len() >= count * matrix.rows)?;
        if !self.is_balanced() && count < 8 && matrix.columns >= 256 {
            self.cohort_f32_matrix(matrix, input, output, count)
        } else {
            self.project(matrix, input, output, count)
        }
    }

    fn cohort_project_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Buffer,
        outputs: [&mut Buffer; N],
        count: usize,
    ) -> Result<()> {
        if N == 0 {
            return Ok(());
        }
        let columns = matrices[0].columns;
        if !(2..=8).contains(&count)
            || matrices
                .iter()
                .any(|m| m.kind != WeightType::Q8_0 || m.columns != columns)
        {
            return self.project_group(matrices, input, outputs, count);
        }
        require(
            input.len() >= count * columns
                && matrices
                    .iter()
                    .zip(&outputs)
                    .all(|(m, out)| out.len() >= count * m.rows),
        )?;
        if !self.is_balanced() && count < 8 && columns >= 256 {
            self.cohort_f32_group(matrices, input, outputs, count)
        } else {
            self.project_group(matrices, input, outputs, count)
        }
    }

    fn cohort_gated_projection(
        &self,
        matrices: [&Matrix; 2],
        input: &Buffer,
        gate: &mut Buffer,
        up: &mut Buffer,
        count: usize,
        len: usize,
    ) -> Result<()> {
        let [g, u] = matrices;
        if !(2..=8).contains(&count)
            || g.kind != WeightType::Q8_0
            || u.kind != WeightType::Q8_0
            || g.columns != u.columns
            || g.rows != u.rows
        {
            return self.gated_projection(matrices, input, gate, up, count, len);
        }
        require(
            len == count * g.rows
                && input.len() >= count * g.columns
                && gate.len() >= len
                && up.len() >= u.rows,
        )?;
        if !self.is_balanced() && count < 8 && g.columns >= 256 {
            self.cohort_f32_gated(g, u, input, gate, count)
        } else {
            self.gated_projection(matrices, input, gate, up, count, len)
        }
    }

    fn cohort_control(&self, count: usize, layers: usize) -> Result<Buffer> {
        self.allocate(control_words(count, layers)?, false)
    }

    fn prepare_cohort(
        &self,
        positions: &[usize],
        tokens: &[u32],
        states: &[StateRef<'_, Self>],
        ids: &mut Buffer,
    ) -> Result<()> {
        let count = tokens.len();
        require(
            (2..=MAX_LANES).contains(&count)
                && positions.len() == count
                && states.len().is_multiple_of(count)
                && ids.len() == control_words(count, states.len() / count)?
                && positions.iter().all(|&p| p < MAX_CONTEXT_TOKENS),
        )?;
        let mut words = Vec::with_capacity(ids.len());
        words.push(0); // embedding reads token IDs at offsets one through count.
        words.extend_from_slice(tokens);
        words.extend(positions.iter().map(|&p| dim(p)));
        for layer in states.chunks_exact(count) {
            let first_is_conv = matches!(layer[0], StateRef::Conv(_));
            require(
                layer
                    .iter()
                    .all(|state| matches!(state, StateRef::Conv(_)) == first_is_conv),
            )?;
            for (lane, state) in layer.iter().enumerate() {
                match state {
                    StateRef::Conv(conv) => {
                        require(conv.taps > 0 && conv.history.len().is_multiple_of(conv.taps))?;
                        push_pointer(&mut words, conv.history.pointer());
                        push_pointer(&mut words, 0);
                        words.extend_from_slice(&[dim(conv.taps), 0]);
                    }
                    StateRef::Attention(kv) => {
                        require(
                            kv.context > positions[lane]
                                && kv.context <= MAX_CONTEXT_TOKENS
                                && kv.capacity > 0
                                && kv.capacity <= kv.context
                                && kv.keys.len() == kv.values.len()
                                && kv.keys.len().is_multiple_of(kv.capacity),
                        )?;
                        push_pointer(&mut words, kv.keys.pointer());
                        push_pointer(&mut words, kv.values.pointer());
                        words.extend_from_slice(&[dim(kv.capacity), dim(kv.context)]);
                    }
                }
            }
        }
        ids.upload_ids(&words)
    }

    fn cohort_attention_scratch(
        &self,
        context: usize,
        heads: Heads,
        count: usize,
    ) -> Result<Buffer> {
        require((2..=MAX_LANES).contains(&count) && context > 0 && context <= MAX_CONTEXT_TOKENS)?;
        self.allocate(
            count * heads.query * context.div_ceil(64) * (heads.width + 2),
            false,
        )
    }

    fn cohort_rotations(
        &self,
        frequencies: &Buffer,
        rows: Cohort<'_, Self>,
        dst: &mut Buffer,
    ) -> Result<()> {
        let pairs = frequencies.len();
        require(
            rows.count >= 2
                && rows.count <= MAX_LANES
                && pairs > 0
                && dst.len() >= 2 * rows.count * pairs,
        )?;
        launch!(self, CohortRotations, grid(rows.count * pairs, 256), 256;
            frequencies.pointer(), dst.pointer(), dim(pairs), rows.ids.pointer(), dim(rows.count))
    }

    fn cohort_short_conv(
        &self,
        rows: Cohort<'_, Self>,
        width: usize,
        taps: usize,
        filter: &Buffer,
        packed: &mut Buffer,
        output: &mut Buffer,
    ) -> Result<()> {
        require(
            (2..=MAX_LANES).contains(&rows.count)
                && width > 0
                && taps > 0
                && filter.len() == width * taps
                && packed.len() >= rows.count * 3 * width
                && output.len() >= rows.count * width,
        )?;
        launch!(self, CohortConv, grid(rows.count * width, 256), 256;
            rows.ids.pointer(), dim(rows.count), dim(rows.layer), filter.pointer(),
            packed.pointer(), output.pointer(), dim(width), dim(taps))
    }

    fn cohort_attention(&self, args: Attention<'_, Self, Cohort<'_, Self>>) -> Result<()> {
        let rows = args.sequence;
        let h = args.heads;
        let count = rows.count;
        let width = h.width;
        require(
            (2..=MAX_LANES).contains(&count)
                && rows.context > 0
                && rows.context <= MAX_CONTEXT_TOKENS
                && args.window != Some(0)
                && h.kv > 0
                && h.query.is_multiple_of(h.kv)
                && width.is_multiple_of(2)
                && width <= 512
                && args.q_norm.len() == width
                && args.k_norm.len() == width
                && args.rotations.len() >= count * width
                && args.q.len() >= count * h.query_width()
                && args.k.len() >= count * h.kv_width()
                && args.v.len() >= count * h.kv_width()
                && args.gates.len() >= count * h.query
                && args.output.len() >= count * h.query_width(),
        )?;
        let window = dim(args.window.unwrap_or(0));
        launch!(self, CohortPrepareAttention, [dim(count * (h.query + h.kv)), 1, 1], 128;
            args.q.pointer(), args.k.pointer(), args.v.pointer(),
            args.q_norm.pointer(), args.k_norm.pointer(), args.rotations.pointer(),
            rows.ids.pointer(), dim(count), dim(rows.layer), dim(h.query), dim(h.kv),
            dim(width), args.epsilon, window)?;
        if rows.context >= 128 {
            let chunks = args
                .window
                .unwrap_or(rows.context)
                .min(rows.context)
                .div_ceil(64);
            require(args.scores.len() >= count * h.query * chunks * (width + 2))?;
            let partial = if width == 128 {
                Kernel::CohortAttentionPartial128
            } else {
                Kernel::CohortAttentionPartial
            };
            let threads = if width == 128 { 256 } else { 128 };
            launch!(self, (partial), [dim(count * h.query * chunks), 1, 1], threads;
                args.q.pointer(), args.scores.pointer(), rows.ids.pointer(), dim(count),
                dim(rows.layer), dim(h.query), dim(h.kv), dim(width), window, dim(chunks))?;
            launch!(self, CohortAttentionMerge, [dim(count * h.query), 1, 1], 128;
                args.scores.pointer(), args.gates.pointer(), args.output.pointer(),
                dim(h.query), dim(width), dim(chunks))
        } else {
            launch!(self, CohortAttention, [dim(count * h.query), 1, 1], 128;
                args.q.pointer(), args.k.pointer(), args.v.pointer(),
                args.gates.pointer(), args.output.pointer(), rows.ids.pointer(),
                dim(count), dim(rows.layer), dim(h.query), dim(h.kv), dim(width), window)
        }
    }

    fn cohort_logits_buffer(&self, vocab: usize, count: usize) -> Result<Logits> {
        require(vocab > 0 && (2..=MAX_LANES).contains(&count))?;
        let blocks = vocab.div_ceil(1024).clamp(1, 256);
        Ok(Logits {
            values: self.allocate(vocab * count, false)?,
            partials: self.allocate(blocks * 3 * count, false)?,
            selected: self.allocate(2 * count, false)?,
            sample_buf: Buffer::new(&self.context, sampling::SAMPLE_BUF_BYTES, false)?,
            sample_out: self.allocate(3, false)?,
            blocks,
        })
    }

    fn cohort_logits(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        scratch: &mut Logits,
        count: usize,
    ) -> Result<()> {
        require(
            (2..=MAX_LANES).contains(&count)
                && scratch.values.len() == matrix.rows * count
                && scratch.partials.len() >= scratch.blocks * 3 * count
                && scratch.selected.len() >= 2 * count,
        )?;
        self.cohort_project(matrix, input, &mut scratch.values, count)?;
        launch!(self, CohortSelectPartial, [dim(scratch.blocks * count), 1, 1], 256;
            scratch.values.pointer(), dim(matrix.rows), dim(scratch.blocks), scratch.partials.pointer())?;
        launch!(self, CohortSelectFinal, [dim(count), 1, 1], 256;
            scratch.partials.pointer(), dim(scratch.blocks), scratch.selected.pointer())
    }

    fn read_cohort_outputs(&self, scratch: &Logits, outputs: &mut [LaneOutput<'_>]) -> Result<()> {
        let count = outputs.len();
        require((2..=MAX_LANES).contains(&count) && scratch.values.len().is_multiple_of(count))?;
        let vocab = scratch.values.len() / count;
        require(outputs.iter().all(|o| o.greedy || o.host.len() == vocab))?;
        let mut selected = vec![0_u32; 2 * count];
        scratch.selected.download_ids(&mut selected)?;
        if selected.chunks_exact(2).any(|pair| pair[1] != 0) {
            return Err(Error::invalid("model produced non-finite logits"));
        }
        require(
            selected
                .chunks_exact(2)
                .all(|pair| (pair[0] as usize) < vocab),
        )?;
        if outputs.iter().any(|o| !o.greedy) {
            let mut values = vec![0.0; scratch.values.len()];
            scratch.values.download_f32(&mut values)?;
            for (lane, output) in outputs.iter_mut().enumerate() {
                if !output.greedy {
                    output
                        .host
                        .copy_from_slice(&values[lane * vocab..(lane + 1) * vocab]);
                }
            }
        }
        for (lane, output) in outputs.iter_mut().enumerate() {
            output.selected = output.greedy.then_some(selected[2 * lane]);
        }
        Ok(())
    }

    fn cohort_schedule(
        &self,
        schedule: &mut Self::Schedule,
        count: usize,
        operation: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        require((2..=MAX_LANES).contains(&count))?;
        if count >= 8 {
            // Batch packing uses a shared mutable arena at this shape.
            operation()
        } else {
            self.execute_schedule(schedule, operation)
        }
    }
}
