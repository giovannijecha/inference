//! CPU placement for the shared causal batch recipe.

mod attention;
mod projection;
pub(crate) use attention::Prepared;
pub(crate) use projection::Projection;

use std::ops::Range;

use super::{self as cpu, CpuConfig, CpuKernel, KvCache, Matrix, ShortConv};
use crate::{
    Result,
    ops::{Attention, Heads, Ops, Sequence, TileSize, WeightType},
};

#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static TEST_PACKED_CONTEXT_64K: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) struct Cpu {
    kernel: CpuKernel,
    #[cfg(target_arch = "x86_64")]
    team: Option<std::sync::Arc<super::team::Team>>,
}

impl Cpu {
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn set_test_packed_context_64k(enabled: bool) {
        TEST_PACKED_CONTEXT_64K.with(|flag| flag.set(enabled));
    }

    pub(crate) fn kernel(&self) -> CpuKernel {
        self.kernel
    }
    pub(crate) fn serial(kernel: CpuKernel) -> Self {
        Self {
            kernel,
            #[cfg(target_arch = "x86_64")]
            team: None,
        }
    }

    pub(crate) fn configured(config: CpuConfig) -> Result<Self> {
        if !config.kernel.is_available() {
            return Err(crate::Error::unsupported(format!(
                "CPU kernel {:?} on this CPU",
                config.kernel
            )));
        }
        if config.threads == 1 {
            if config.affinity.is_some() {
                return Err(crate::Error::invalid(
                    "CPU affinity requires at least two threads; use process affinity for one thread",
                ));
            }
            return Ok(Self::serial(config.kernel));
        }
        if config.kernel != CpuKernel::Avx2Packed {
            return Err(crate::Error::unsupported(
                "multicore CPU requires the avx2-packed kernel",
            ));
        }
        #[cfg(target_arch = "x86_64")]
        {
            let team = super::team::Team::new(config.threads, config.affinity)?;
            Ok(Self {
                kernel: config.kernel,
                team: Some(std::sync::Arc::new(team)),
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Err(crate::Error::unsupported(
                "multicore CPU requires x86-64 AVX2 and F16C",
            ))
        }
    }
}

impl Ops for Cpu {
    type Matrix = Matrix;
    #[cfg(feature = "cuda")]
    type ExpertTable = ();
    type Vector = Vec<f32>;
    type Buffer = Vec<f32>;
    type Ids = ();
    type Rotations = Vec<(f32, f32)>;
    type Conv = ShortConv;
    type Kv = KvCache;
    type Logits = ();
    type Schedule = ();
    #[cfg(target_arch = "x86_64")]
    type Guard<'a> = Option<super::team::Evaluation<'a>>;
    #[cfg(not(target_arch = "x86_64"))]
    type Guard<'a> = ();

    fn enter(&self) -> Result<Self::Guard<'_>> {
        #[cfg(target_arch = "x86_64")]
        {
            self.team.as_ref().map(|team| team.enter()).transpose()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Ok(())
        }
    }

    #[cfg(all(test, feature = "cuda"))]
    fn probe_row(&self, source: &Vec<f32>, len: usize) -> Result<Vec<f32>> {
        Ok(source
            .get(..len)
            .ok_or_else(|| crate::Error::invalid("CPU diagnostic row exceeds buffer"))?
            .to_vec())
    }

    fn verified_context_limit(&self) -> usize {
        if self.kernel == CpuKernel::Avx2Packed {
            #[cfg(all(test, feature = "cuda"))]
            if TEST_PACKED_CONTEXT_64K.with(std::cell::Cell::get) {
                return 65_536;
            }
            32_768
        } else {
            4096
        }
    }

    fn tile_size(&self, context: usize) -> TileSize {
        let partial = self.kernel.partial_tiles();
        let size = self.kernel.tile_size().unwrap_or(1);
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
        Matrix::new_with_team(kind, columns, bytes, self.kernel, {
            #[cfg(target_arch = "x86_64")]
            {
                self.team.clone()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                None
            }
        })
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
        KvCache::for_kernel(context, heads, self.kernel)
    }

    fn kv_state_window(
        &self,
        context: usize,
        heads: Heads,
        window: Option<usize>,
    ) -> Result<KvCache> {
        self.kv_state(context.min(window.unwrap_or(context)), heads)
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
                *value = super::math::rotary_pair((batch.start + i) as f32 * frequency);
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
        matrix.project_checked(x, y, count)
    }

    fn project_group<const N: usize>(
        &self,
        matrices: [&Matrix; N],
        input: &Vec<f32>,
        outputs: [&mut Vec<f32>; N],
        count: usize,
    ) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if let (Some(team), Some(first)) = (&self.team, matrices.first())
            && matrices.iter().all(|m| m.columns() == first.columns())
        {
            let active = count
                .checked_mul(first.columns())
                .and_then(|len| input.get(..len))
                .ok_or_else(|| crate::Error::invalid("CPU grouped projection input width"))?;
            return team.project_group(
                matrices,
                [active; N],
                outputs.map(Vec::as_mut_slice),
                count,
            );
        }
        for (matrix, out) in matrices.into_iter().zip(outputs) {
            self.project(matrix, input, out, count)?;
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
        #[cfg(feature = "cpu-timing")]
        let started = std::time::Instant::now();
        let h = args.heads;
        let batch = args.sequence.batch;
        for i in 0..batch.count {
            let q = row_mut(args.q, h.query_width(), i);
            let k = row_mut(args.k, h.kv_width(), i);
            let rotations = row(args.rotations, h.width / 2, i);
            cpu::rms_norm_heads(q, args.q_norm, args.epsilon);
            cpu::rms_norm_heads(k, args.k_norm, args.epsilon);
            cpu::rope(q, rotations);
            cpu::rope(k, rotations);
        }
        self.attend_prepared(
            cache,
            Prepared {
                batch,
                heads: h,
                window: args.window,
                query: args.q,
                key: args.k,
                value: args.v,
                gates: Some(args.gates),
                scores: args.scores,
                output: args.output,
            },
        )?;
        #[cfg(feature = "cpu-timing")]
        crate::cpu_timing::record_attention(started.elapsed());
        Ok(())
    }

    fn logits(
        &self,
        matrix: &Matrix,
        input: &Vec<f32>,
        _scratch: &mut (),
        host: &mut [f32],
    ) -> Result<()> {
        matrix.project_checked(&input[..matrix.columns()], host, 1)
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
