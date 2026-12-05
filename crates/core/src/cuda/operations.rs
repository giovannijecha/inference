//! Translate the shared operation contract into native kernel launches.

use std::ops::Range;

use super::{
    ActivationPacking, Conv, Cuda, Kv, Matrix,
    buffer::Buffer,
    context::{Current, Kernel},
};
use crate::{
    Error, Result,
    ops::{Attention, Batch, Heads, Ops, TileSize, WeightType},
};

macro_rules! launch {
    ($device:expr, $kernel:ident, $grid:expr, $threads:expr; $($arg:expr),+ $(,)?) => {{
        // SAFETY: the operation below validates its shaped buffers; the
        // scalar arguments match the corresponding device entry point.
        unsafe {
            $device.context.launch(
                Kernel::$kernel,
                $grid,
                [$threads, 1, 1],
                [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+],
            )
        }
    }};
}

fn dim(n: usize) -> u32 {
    u32::try_from(n).expect("bounded model and session dimension")
}

fn grid(n: usize, threads: u32) -> [u32; 3] {
    [dim(n).div_ceil(threads), 1, 1]
}

fn require(condition: bool) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::invalid("CUDA operation shape mismatch"))
    }
}

impl Cuda {
    fn allocate(&self, count: usize, zero: bool) -> Result<Buffer> {
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| Error::invalid("CUDA buffer size overflow"))?;
        Buffer::new(&self.context, bytes, zero)
    }

    fn project_fixed(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        let columns = matrix.columns;
        let capacity = count.next_multiple_of(8) * columns;
        // This reusable scratch is shared only within the model's ordered
        // default stream. The lock covers both dependent launches, so
        // separate sessions cannot interleave preparation and consumption.
        let mut packing = self
            .packing
            .lock()
            .map_err(|_| Error::device("CUDA packing lock"))?;
        if packing
            .as_ref()
            .is_none_or(|scratch| scratch.capacity < capacity)
        {
            let groups = capacity / 32;
            *packing = Some(ActivationPacking {
                capacity,
                digits: Buffer::new(&self.context, capacity * 5, false)?,
                scales: self.allocate(groups, false)?,
                residuals: self.allocate(capacity, false)?,
                flags: self.allocate(groups, false)?,
            });
        }
        let scratch = packing.as_ref().expect("activation scratch");
        let tiles = count.div_ceil(8) * (columns / 32);
        launch!(self, PackActivations, [dim(tiles).div_ceil(8), 1, 1], 256;
            input.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
            scratch.residuals.pointer(), scratch.flags.pointer(), dim(columns), dim(count))?;
        let threads = if count <= 32 { 128 } else { 256 };
        launch!(self, BatchQ8Int8, [dim(matrix.rows).div_ceil(16), dim(count).div_ceil(threads / 4), 1], threads;
            matrix.data.pointer(), scratch.digits.pointer(), scratch.scales.pointer(),
            scratch.residuals.pointer(), scratch.flags.pointer(), output.pointer(),
            dim(columns), dim(matrix.rows), dim(count))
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
    type Logits = Buffer;
    type Guard<'a> = Current<'a>;

    fn enter(&self) -> Result<Current<'_>> {
        self.context.enter()
    }

    fn tile_size(&self, context: usize) -> TileSize {
        TileSize {
            capacity: 128.min(context),
            partial: true,
        }
    }

    fn matrix(
        &self,
        kind: WeightType,
        columns: usize,
        rows: usize,
        bytes: Vec<u8>,
    ) -> Result<Matrix> {
        let row_bytes = kind
            .row_bytes(columns)
            .ok_or_else(|| Error::invalid("CUDA matrix width"))?;
        require(row_bytes.checked_mul(rows) == Some(bytes.len()))?;
        let raw = Buffer::new(&self.context, bytes.len(), false)?;
        raw.upload_bytes(&bytes)?;
        let data = if kind == WeightType::Q8_0 {
            let padded = rows.next_multiple_of(16);
            let packed_len = padded
                .checked_mul(row_bytes)
                .ok_or_else(|| Error::invalid("CUDA packed matrix size"))?;
            let packed = Buffer::new(&self.context, packed_len, false)?;
            let tiles = padded / 16 * (columns / 32);
            let grid = [dim(tiles).div_ceil(8).min(65_535), 1, 1];
            launch!(self, PackQ8, grid, 256; raw.pointer(), packed.pointer(), dim(columns), dim(rows))?;
            self.context.synchronize()?;
            packed
        } else {
            raw
        };
        Ok(Matrix {
            data,
            kind,
            columns,
            rows,
        })
    }

    fn vector(&self, values: Vec<f32>) -> Result<Buffer> {
        let buffer = self.allocate(values.len(), false)?;
        buffer.upload_f32(&values)?;
        Ok(buffer)
    }

    fn scratch(&self, len: usize) -> Result<Buffer> {
        self.allocate(len, false)
    }

    fn ids(&self, capacity: usize) -> Result<Buffer> {
        self.allocate(capacity, false)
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
        let len = context * heads.kv_width();
        Ok(Kv {
            keys: self.allocate(len, false)?,
            values: self.allocate(len, false)?,
            context,
        })
    }

    fn logits_buffer(&self, vocab: usize) -> Result<Buffer> {
        self.allocate(vocab, false)
    }

    fn embedding(
        &self,
        matrix: &Matrix,
        width: usize,
        tokens: &[u32],
        ids: &mut Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        require(
            width == matrix.columns
                && !tokens.is_empty()
                && tokens.len() <= ids.len()
                && tokens.iter().all(|&id| (id as usize) < matrix.rows)
                && out.len() >= tokens.len() * width,
        )?;
        if tokens.len() != 1 {
            ids.upload_ids(tokens)?;
        }
        let kind = match matrix.kind {
            WeightType::F32 => 0_u32,
            WeightType::Q8_0 => 8,
        };
        launch!(self, Embed, grid(tokens.len() * width, 256), 256;
            matrix.data.pointer(), ids.pointer(), out.pointer(),
            dim(width), dim(matrix.rows), dim(tokens.len()), tokens[0], kind)
    }

    fn rotations(&self, frequencies: &Buffer, batch: Batch, dst: &mut Buffer) -> Result<()> {
        let pairs = frequencies.len();
        let len = batch.count * pairs;
        require(batch.count > 0 && dst.len() >= 2 * len)?;
        launch!(self, Rotations, grid(len, 256), 256;
            frequencies.pointer(), dst.pointer(), dim(pairs), dim(batch.start), dim(batch.count))
    }

    fn project(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        output: &mut Buffer,
        count: usize,
    ) -> Result<()> {
        require(
            count > 0
                && input.len() >= count * matrix.columns
                && output.len() >= count * matrix.rows,
        )?;
        let w = matrix.data.pointer();
        let x = input.pointer();
        let y = output.pointer();
        let columns = dim(matrix.columns);
        let rows = dim(matrix.rows);
        match (matrix.kind, count) {
            (WeightType::Q8_0, 1) => {
                launch!(self, ProjectQ8, [rows.div_ceil(16), 1, 1], 256; w, x, y, columns, rows)
            }
            (WeightType::F32, 1) => {
                launch!(self, ProjectF32, [rows.div_ceil(4), 1, 1], 128; w, x, y, columns, rows)
            }
            (WeightType::Q8_0, 2..=7) => {
                launch!(self, BatchQ8, [rows.div_ceil(32), dim(count).div_ceil(32), 1], 256;
                    w, x, y, columns, rows, dim(count))
            }
            (WeightType::Q8_0, _) => self.project_fixed(matrix, input, output, count),
            (WeightType::F32, _) => {
                launch!(self, BatchF32, [rows.div_ceil(32), dim(count).div_ceil(32), 1], 256;
                    w, x, y, columns, rows, dim(count))
            }
        }
    }

    fn norm(
        &self,
        input: &Buffer,
        rows: Range<usize>,
        weights: &Buffer,
        epsilon: f32,
        output: &mut Buffer,
    ) -> Result<()> {
        let width = weights.len();
        require(
            !rows.is_empty()
                && width <= 4096
                && input.len() >= rows.end * width
                && output.len() >= rows.len() * width,
        )?;
        launch!(self, Norm, [dim(rows.len()), 1, 1], 256;
            input.pointer(), weights.pointer(), output.pointer(),
            dim(width), dim(rows.start), epsilon)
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

    fn swiglu(&self, gate: &mut Buffer, up: &Buffer, len: usize) -> Result<()> {
        require(len > 0 && gate.len() >= len && up.len() >= len)?;
        launch!(self, SwiGlu, grid(len, 256), 256; gate.pointer(), up.pointer(), dim(len))
    }

    fn short_conv(
        &self,
        state: &mut Conv,
        batch: Batch,
        width: usize,
        filter: &Buffer,
        packed: &mut Buffer,
        output: &mut Buffer,
    ) -> Result<()> {
        require(
            batch.count > 0
                && filter.len() == width * state.taps
                && state.history.len() == filter.len()
                && packed.len() >= batch.count * 3 * width
                && output.len() >= batch.count * width,
        )?;
        launch!(self, ShortConv, grid(width, 256), 256;
            state.history.pointer(), filter.pointer(), packed.pointer(), output.pointer(),
            dim(width), dim(state.taps), dim(batch.start), dim(batch.count))
    }

    fn attention(&self, cache: &mut Kv, args: Attention<'_, Self>) -> Result<()> {
        let h = args.heads;
        let batch = args.batch;
        let width = h.width;
        let end = batch.start + batch.count;
        require(
            batch.count > 0
                && end <= cache.context
                && end <= 1024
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
                && cache.keys.len() >= h.kv_width() * cache.context
                && cache.values.len() >= h.kv_width() * cache.context,
        )?;
        launch!(self, PrepareAttention, [dim(batch.count * (h.query + h.kv)), 1, 1], 128;
            args.q.pointer(), args.k.pointer(), args.v.pointer(), args.q_norm.pointer(),
            args.k_norm.pointer(), args.rotations.pointer(), cache.keys.pointer(),
            cache.values.pointer(), dim(batch.start), dim(h.query), dim(h.kv), dim(width),
            args.epsilon)?;
        launch!(self, Attention, [dim(batch.count * h.query), 1, 1], 128;
            args.q.pointer(), cache.keys.pointer(), cache.values.pointer(), args.gates.pointer(),
            args.output.pointer(), dim(batch.start), dim(h.query), dim(h.kv),
            dim(width), dim(args.window.unwrap_or(0)))
    }

    fn logits(
        &self,
        matrix: &Matrix,
        input: &Buffer,
        scratch: &mut Buffer,
        host: &mut [f32],
    ) -> Result<()> {
        require(host.len() == matrix.rows)?;
        self.project(matrix, input, scratch, 1)?;
        scratch.download_f32(host)
    }

    fn synchronize(&self) -> Result<()> {
        self.context.synchronize()
    }
}
