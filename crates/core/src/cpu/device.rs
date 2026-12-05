//! CPU placement for the shared causal batch recipe.

use std::ops::Range;

use super::{self as cpu, CpuKernel, KvCache, Matrix, ShortConv};
use crate::{
    Result,
    ops::{Attention, Heads, Ops, Sequence, TileSize, WeightType},
};

pub(crate) struct Cpu(pub(crate) CpuKernel);

impl Ops for Cpu {
    type Matrix = Matrix;
    type Vector = Vec<f32>;
    type Buffer = Vec<f32>;
    type Ids = ();
    type Rotations = Vec<(f32, f32)>;
    type Conv = ShortConv;
    type Kv = KvCache;
    type Logits = ();
    type Schedule = ();
    type Guard<'a> = ();

    fn enter(&self) -> Result<()> {
        Ok(())
    }

    fn tile_size(&self, context: usize) -> TileSize {
        let partial = self.0.partial_tiles();
        let size = self.0.tile_size().unwrap_or(1);
        TileSize {
            capacity: if partial {
                size.min(context)
            } else if size <= context {
                size
            } else {
                1
            },
            partial,
        }
    }

    fn reset_conv(&self, history: &mut ShortConv) -> Result<()> {
        history.clear();
        Ok(())
    }

    fn matrix(
        &self,
        kind: WeightType,
        columns: usize,
        _rows: usize,
        bytes: Vec<u8>,
    ) -> Result<Matrix> {
        Matrix::new(kind, columns, bytes, self.0)
    }

    fn vector(&self, values: Vec<f32>) -> Result<Vec<f32>> {
        Ok(values)
    }

    fn scratch(&self, len: usize) -> Result<Vec<f32>> {
        Ok(vec![0.0; len])
    }

    fn ids(&self, _capacity: usize) -> Result<()> {
        Ok(())
    }

    fn rotation_buffer(&self, pairs: usize) -> Result<Vec<(f32, f32)>> {
        Ok(vec![(0.0, 0.0); pairs])
    }

    fn conv_state(&self, width: usize, taps: usize) -> Result<ShortConv> {
        Ok(ShortConv::new(width, taps))
    }

    fn kv_state(&self, context: usize, heads: Heads) -> Result<KvCache> {
        KvCache::new(context, heads)
    }

    fn logits_buffer(&self, _vocab: usize) -> Result<()> {
        Ok(())
    }

    fn embedding(
        &self,
        matrix: &Matrix,
        width: usize,
        tokens: &[u32],
        _ids: &(),
        out: &mut Vec<f32>,
    ) -> Result<()> {
        for (&id, row) in tokens.iter().zip(out.chunks_exact_mut(width)) {
            matrix.read_row(id as usize, row);
        }
        Ok(())
    }

    fn rotations(
        &self,
        frequencies: &Vec<f32>,
        sequence: Sequence<'_, Self>,
        dst: &mut Vec<(f32, f32)>,
    ) -> Result<()> {
        let Sequence { batch, ids: &() } = sequence;
        for (i, row) in dst
            .chunks_exact_mut(frequencies.len())
            .take(batch.count)
            .enumerate()
        {
            for (value, &frequency) in row.iter_mut().zip(frequencies) {
                *value = ((batch.start + i) as f32 * frequency).sin_cos();
            }
        }
        Ok(())
    }

    #[inline]
    fn project(
        &self,
        matrix: &Matrix,
        input: &Vec<f32>,
        output: &mut Vec<f32>,
        count: usize,
    ) -> Result<()> {
        let x = &input[..count * matrix.columns()];
        let y = &mut output[..count * matrix.rows()];
        if count == 1 {
            matrix.project(x, y);
        } else {
            matrix.project_tile(x, y);
        }
        Ok(())
    }

    fn norm(
        &self,
        input: &Vec<f32>,
        rows: Range<usize>,
        weights: &Vec<f32>,
        epsilon: f32,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let width = weights.len();
        let source = &input[rows.start * width..rows.end * width];
        for (from, to) in source
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(width))
        {
            cpu::rms_norm(from, weights, epsilon, to);
        }
        Ok(())
    }

    fn residual(
        &self,
        input: &mut Vec<f32>,
        branch: &mut Vec<f32>,
        weights: &Vec<f32>,
        epsilon: f32,
        count: usize,
    ) -> Result<()> {
        let len = count * weights.len();
        cpu::rms_norm_heads(&mut branch[..len], weights, epsilon);
        cpu::add_in_place(&mut input[..len], &branch[..len]);
        Ok(())
    }

    fn swiglu(&self, gate: &mut Vec<f32>, up: &Vec<f32>, len: usize) -> Result<()> {
        cpu::swiglu(&mut gate[..len], &up[..len]);
        Ok(())
    }

    fn short_conv(
        &self,
        history: &mut ShortConv,
        sequence: Sequence<'_, Self>,
        width: usize,
        filter: &Vec<f32>,
        packed: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let batch = sequence.batch;
        for (i, (packed, output)) in packed
            .chunks_exact_mut(3 * width)
            .zip(output.chunks_exact_mut(width))
            .take(batch.count)
            .enumerate()
        {
            let (b, cx) = packed.split_at_mut(width);
            let (c, x) = cx.split_at(width);
            b.iter_mut().zip(x).for_each(|(b, x)| *b *= *x);
            history.step(batch.start + i, b, filter, output);
            output.iter_mut().zip(c).for_each(|(y, c)| *y *= *c);
        }
        Ok(())
    }

    fn attention(&self, cache: &mut KvCache, args: Attention<'_, Self>) -> Result<()> {
        let h = args.heads;
        for i in 0..args.sequence.batch.count {
            let position = args.sequence.batch.start + i;
            let q = row_mut(args.q, h.query_width(), i);
            let k = row_mut(args.k, h.kv_width(), i);
            let v = row(args.v, h.kv_width(), i);
            let gates = row(args.gates, h.query, i);
            let out = row_mut(args.output, h.query_width(), i);
            let rotations = row(args.rotations, h.width / 2, i);
            cpu::rms_norm_heads(q, args.q_norm, args.epsilon);
            cpu::rms_norm_heads(k, args.k_norm, args.epsilon);
            let first = args
                .window
                .map_or(0, |window| (position + 1).saturating_sub(window));
            cpu::rope(q, rotations);
            cpu::rope(k, rotations);
            cache.store(position, k, v);
            h.attend(cache, first, q, &mut args.scores[first..=position], out);
            for (head, gate) in out.chunks_exact_mut(h.width).zip(gates) {
                let scale = (1.0 + (-*gate).exp()).recip();
                for value in head {
                    *value *= scale;
                }
            }
        }
        Ok(())
    }

    fn logits(
        &self,
        matrix: &Matrix,
        input: &Vec<f32>,
        _scratch: &mut (),
        host: &mut [f32],
    ) -> Result<()> {
        matrix.project(&input[..matrix.columns()], host);
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

fn row<T>(values: &[T], width: usize, index: usize) -> &[T] {
    &values[index * width..(index + 1) * width]
}

fn row_mut<T>(values: &mut [T], width: usize, index: usize) -> &mut [T] {
    &mut values[index * width..(index + 1) * width]
}
