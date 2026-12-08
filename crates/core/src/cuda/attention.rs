//! Shared CUDA attention after architecture-specific Q/K preparation.

#[cfg(test)]
mod host_diagnostic;

use super::{
    Cuda, Kv,
    buffer::Buffer,
    context::Kernel,
    dispatch::{dim, launch, require},
};
use crate::{
    Result,
    limits::MAX_CONTEXT_TOKENS,
    ops::{Batch, Heads},
};

#[cfg(test)]
thread_local! {
    static CPU_ORDER_LONG_ATTENTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CPU_ORDER_ATTENTION_STATS: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
    static GPU_ORDER_LONG_ATTENTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GPU_ORDER_ATTENTION_STATS: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
    static GPU_SCORE_MODE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static GPU_PHASE_TIMING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GPU_PARALLEL_EXP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GPU_CERTIFIED_SUM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ATTENTION_PAIR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct PreparedAttention<'a> {
    pub batch: Batch,
    pub heads: Heads,
    pub window: Option<usize>,
    pub ids: &'a Buffer,
    pub q: &'a Buffer,
    pub k: &'a Buffer,
    pub v: &'a Buffer,
    /// None selects ungated attention for architectures without LFM gates.
    pub gates: Option<&'a Buffer>,
    pub output: &'a mut Buffer,
    pub scores: &'a mut Buffer,
}

impl Cuda {
    #[cfg(test)]
    pub(crate) fn set_attention_pair_probe(active: bool) {
        ATTENTION_PAIR.with(|flag| flag.set(Some(active)));
    }
    #[cfg(test)]
    pub(crate) fn reset_attention_pair_probe() {
        ATTENTION_PAIR.with(|flag| flag.set(None));
    }
    #[cfg(test)]
    pub(crate) fn set_cpu_order_long_attention(enabled: bool) {
        CPU_ORDER_LONG_ATTENTION.with(|flag| flag.set(enabled));
        if enabled {
            CPU_ORDER_ATTENTION_STATS.with(|stats| stats.set((0, 0, 0)));
        }
    }

    #[cfg(test)]
    pub(crate) fn cpu_order_long_attention_active() -> bool {
        CPU_ORDER_LONG_ATTENTION.with(std::cell::Cell::get)
    }

    #[cfg(test)]
    pub(crate) fn cpu_order_attention_stats() -> (usize, usize, usize) {
        CPU_ORDER_ATTENTION_STATS.with(std::cell::Cell::get)
    }

    #[cfg(test)]
    pub(crate) fn set_gpu_order_long_attention(enabled: bool) {
        GPU_ORDER_LONG_ATTENTION.with(|flag| flag.set(enabled));
        if enabled {
            GPU_ORDER_ATTENTION_STATS.with(|stats| stats.set((0, 0, 0)));
        }
    }

    #[cfg(test)]
    pub(crate) fn gpu_order_long_attention_active() -> bool {
        GPU_ORDER_LONG_ATTENTION.with(std::cell::Cell::get)
    }

    #[cfg(test)]
    pub(crate) fn gpu_order_attention_stats() -> (usize, usize, usize) {
        GPU_ORDER_ATTENTION_STATS.with(std::cell::Cell::get)
    }

    #[cfg(test)]
    pub(crate) fn set_gpu_score_mode(mode: u8) {
        assert!(mode <= 4);
        GPU_SCORE_MODE.with(|selected| selected.set(mode));
    }

    #[cfg(test)]
    pub(crate) fn set_gpu_phase_timing(enabled: bool) {
        GPU_PHASE_TIMING.with(|selected| selected.set(enabled));
    }

    #[cfg(test)]
    pub(crate) fn set_gpu_parallel_exp(enabled: bool) {
        GPU_PARALLEL_EXP.with(|selected| selected.set(enabled));
    }

    #[cfg(test)]
    pub(crate) fn set_gpu_certified_sum(enabled: bool) {
        GPU_CERTIFIED_SUM.with(|selected| selected.set(enabled));
    }

    #[cfg(test)]
    fn gpu_softmax_kernel() -> (Kernel, u32) {
        if GPU_PARALLEL_EXP.with(std::cell::Cell::get) {
            let kernel = if GPU_CERTIFIED_SUM.with(std::cell::Cell::get) {
                Kernel::StrictSoftmaxCertified
            } else {
                Kernel::StrictSoftmaxParallelExp
            };
            (kernel, 128)
        } else {
            (Kernel::StrictSoftmax, 32)
        }
    }

    #[cfg(test)]
    fn gpu_score_kernel() -> Kernel {
        match GPU_SCORE_MODE.with(std::cell::Cell::get) {
            0 => Kernel::StrictScores,
            1 => Kernel::StrictScoresFast,
            2 => Kernel::StrictScoresShared,
            3 => Kernel::StrictScoresShared4,
            _ => Kernel::StrictScoresKeyRows,
        }
    }

    #[cfg(test)]
    fn gpu_shared_tokens() -> usize {
        match GPU_SCORE_MODE.with(std::cell::Cell::get) {
            2 => 2,
            3 | 4 => 4,
            _ => 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn probe_kv_prefix(
        &self,
        cache: &Kv,
        positions: usize,
        heads: Heads,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        require(positions <= cache.capacity)?;
        let len = positions * heads.kv_width();
        let mut keys = vec![0.0; len];
        let mut values = vec![0.0; len];
        self.probe_download(&cache.keys.view(0, len)?, &mut keys)?;
        self.probe_download(&cache.values.view(0, len)?, &mut values)?;
        Ok((keys, values))
    }

    pub(crate) fn attend_prepared(
        &self,
        cache: &mut Kv,
        args: PreparedAttention<'_>,
    ) -> Result<()> {
        let PreparedAttention {
            batch,
            heads: h,
            window,
            ids,
            q,
            k,
            v,
            gates,
            output,
            scores,
        } = args;
        let width = h.width;
        require(
            batch.count > 0
                && batch
                    .start
                    .checked_add(batch.count)
                    .is_some_and(|end| end <= cache.context && end <= MAX_CONTEXT_TOKENS)
                && width.is_multiple_of(2)
                && width <= 512
                && (cache.capacity <= 4096 || width == 128)
                && h.kv > 0
                && h.query.is_multiple_of(h.kv)
                && window != Some(0)
                && cache.capacity > 0
                && cache.capacity == window.map_or(cache.context, |size| cache.context.min(size))
                && q.len() >= h.query_width() * batch.count
                && k.len() >= h.kv_width() * batch.count
                && v.len() >= h.kv_width() * batch.count
                && gates.is_none_or(|g| g.len() >= h.query * batch.count)
                && output.len() >= h.query_width() * batch.count
                && cache.keys.len() >= h.kv_width() * cache.capacity
                && cache.values.len() >= h.kv_width() * cache.capacity,
        )?;
        #[cfg(test)]
        if Self::gpu_order_long_attention_active() {
            return self
                .gpu_order_long_attention(cache, batch, h, window, ids, q, k, v, gates, output);
        }
        let ring_mask = if cache.capacity.is_power_of_two() {
            dim(cache.capacity - 1)
        } else {
            u32::MAX
        };
        let gate = gates.map_or(0, Buffer::pointer);
        let [digits, scales, flags] =
            self.producer_encoding(output, h.query_width(), batch.count)?;
        if batch.count == 1 && cache.context >= 128 {
            let chunks = cache.capacity.div_ceil(64);
            require(scores.len() >= h.query * chunks * (width + 2))?;
            let partial = if width == 128 {
                Kernel::AttentionPartial128
            } else {
                Kernel::AttentionPartial
            };
            let threads = if width == 128 { 256 } else { 128 };
            launch!(self, (partial), [dim(h.query * chunks), 1, 1], threads;
                q.pointer(), cache.keys.pointer(), cache.values.pointer(), scores.pointer(),
                ids.pointer(), dim(h.query), dim(h.kv), dim(width), dim(window.unwrap_or(0)),
                dim(cache.capacity), ring_mask, dim(chunks))?;
            let merge = if chunks <= 16 {
                Kernel::AttentionMerge
            } else {
                Kernel::AttentionMergeLong
            };
            launch!(self, (merge), [dim(h.query), 1, 1], 128;
                scores.pointer(), gate, output.pointer(), dim(width), dim(chunks), digits, scales, flags)?;
        } else if width == 128 && (batch.count >= 32 || cache.capacity > 4096) {
            let sharing = h.query / h.kv;
            let (head_shift, threads) = if sharing.is_multiple_of(4) {
                (2u32, 512u32)
            } else {
                (0, 256)
            };
            let pair = sharing == 8 && gates.is_none();
            #[cfg(test)]
            let pair = pair && ATTENTION_PAIR.with(|flag| flag.get().unwrap_or(true));
            let (kernel, head_shift, queries_per_warp) = if pair {
                (Kernel::AttentionPair128, 3, 2)
            } else {
                (Kernel::AttentionBatch128, head_shift, 1)
            };
            let heads = 1 << head_shift;
            let tokens = threads as usize / 32 / heads * queries_per_warp;
            launch!(self, (kernel), [dim(h.query / heads), dim(batch.count.div_ceil(tokens)), 1], threads;
                q.pointer(), k.pointer(), v.pointer(), cache.keys.pointer(), cache.values.pointer(),
                gate, output.pointer(), ids.pointer(), dim(h.query), dim(h.kv), dim(width),
                dim(window.unwrap_or(0)), dim(cache.capacity), ring_mask, dim(batch.count), head_shift)?;
        } else {
            let attention = if cache.capacity <= 1024 {
                Kernel::Attention
            } else {
                Kernel::AttentionLong
            };
            launch!(self, (attention), [dim(batch.count * h.query), 1, 1], 128;
                q.pointer(), k.pointer(), v.pointer(), cache.keys.pointer(), cache.values.pointer(),
                gate, output.pointer(), ids.pointer(), dim(h.query), dim(h.kv), dim(width),
                dim(window.unwrap_or(0)), dim(cache.capacity), ring_mask, digits, scales, flags)?;
        }
        if window.is_some() && batch.count > 1 {
            launch!(self, CommitAttention, [dim(batch.count.min(cache.capacity) * h.kv), 1, 1], 128;
                k.pointer(), v.pointer(), cache.keys.pointer(), cache.values.pointer(), ids.pointer(),
                dim(h.kv), dim(width), dim(cache.capacity), dim(batch.count), ring_mask)?;
        }
        #[cfg(test)]
        if window.is_none() && Self::cpu_order_long_attention_active() {
            self.cpu_order_long_attention(cache, batch, h, q, gates, output)?;
        }
        Ok(())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn gpu_order_long_attention(
        &self,
        cache: &Kv,
        batch: Batch,
        heads: Heads,
        window: Option<usize>,
        cursor: &Buffer,
        query: &Buffer,
        key: &Buffer,
        value: &Buffer,
        gates: Option<&Buffer>,
        output: &Buffer,
    ) -> Result<()> {
        require(heads.width == 128 && self.quant_planes() == 0)?;
        let shared_tokens = Self::gpu_shared_tokens();
        require(shared_tokens == 0 || (heads.query / heads.kv).is_multiple_of(4))?;
        // Four-token blocks need a wider query tile to keep enough CTAs in flight.
        let tile = if shared_tokens == 4 { 32 } else { 16 };
        let len = tile * heads.query * (cache.capacity + 2);
        let mut scratch = self
            .strict_scores
            .lock()
            .map_err(|_| crate::Error::device("CUDA strict attention scratch lock"))?;
        if scratch.as_ref().is_none_or(|scores| scores.len() < len) {
            *scratch = Some(self.allocate(len, false)?);
        }
        let scores = scratch
            .as_ref()
            .expect("allocated strict attention scratch");
        let gate = gates.map_or(0, Buffer::pointer);
        let ring_mask = if cache.capacity.is_power_of_two() {
            dim(cache.capacity - 1)
        } else {
            u32::MAX
        };
        let window_size = dim(window.unwrap_or(0));
        let score_kernel = Self::gpu_score_kernel();
        let (softmax_kernel, softmax_threads) = Self::gpu_softmax_kernel();
        let profile = GPU_PHASE_TIMING.with(std::cell::Cell::get)
            && batch.count > 1
            && batch.start + batch.count >= cache.context.saturating_sub(65);
        let mut phase_ms = [0.0_f64; 3];
        for token_base in (0..batch.count).step_by(tile) {
            let subcount = (batch.count - token_base).min(tile);
            let rows = subcount * heads.query;
            let score_grid = if shared_tokens > 0 {
                [
                    dim(heads.query / 4),
                    dim(subcount.div_ceil(shared_tokens)),
                    1,
                ]
            } else {
                [dim(rows), 1, 1]
            };
            let score_threads = if shared_tokens > 0 {
                dim(shared_tokens * 128)
            } else {
                32
            };
            let value_kernel = match shared_tokens {
                2 => Kernel::StrictValuesShared,
                4 => Kernel::StrictValuesShared4,
                _ => Kernel::StrictValues,
            };
            let value_threads = if shared_tokens > 0 {
                dim(shared_tokens * 128)
            } else {
                128
            };
            let started = profile.then(std::time::Instant::now);
            launch!(self, (score_kernel), score_grid, score_threads;
                query.pointer(), key.pointer(), cache.keys.pointer(), scores.pointer(), cursor.pointer(),
                dim(heads.query), dim(heads.kv), dim(heads.width), window_size,
                dim(cache.capacity), ring_mask, dim(token_base), dim(subcount))?;
            if let Some(started) = started {
                self.context.synchronize()?;
                phase_ms[0] += started.elapsed().as_secs_f64() * 1000.0;
            }
            let started = profile.then(std::time::Instant::now);
            launch!(self, (softmax_kernel), [dim(rows), 1, 1], softmax_threads;
                scores.pointer(), cursor.pointer(), dim(heads.query), window_size, dim(cache.capacity),
                dim(token_base), dim(subcount))?;
            if let Some(started) = started {
                self.context.synchronize()?;
                phase_ms[1] += started.elapsed().as_secs_f64() * 1000.0;
            }
            let started = profile.then(std::time::Instant::now);
            launch!(self, (value_kernel), score_grid, value_threads;
                scores.pointer(), value.pointer(), cache.values.pointer(), gate, output.pointer(), cursor.pointer(),
                dim(heads.query), dim(heads.kv), dim(heads.width), window_size,
                dim(cache.capacity), ring_mask, dim(token_base), dim(subcount))?;
            if let Some(started) = started {
                self.context.synchronize()?;
                phase_ms[2] += started.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if profile {
            eprintln!(
                "gpu_strict_phase start={} count={} score_ms={:.3} softmax_ms={:.3} value_ms={:.3}",
                batch.start, batch.count, phase_ms[0], phase_ms[1], phase_ms[2]
            );
        }
        if window.is_some() && batch.count > 1 {
            launch!(self, CommitAttention, [dim(batch.count.min(cache.capacity) * heads.kv), 1, 1], 128;
                key.pointer(), value.pointer(), cache.keys.pointer(), cache.values.pointer(), cursor.pointer(),
                dim(heads.kv), dim(heads.width), dim(cache.capacity), dim(batch.count), ring_mask)?;
        }
        GPU_ORDER_ATTENTION_STATS.with(|stats| {
            let (calls, tokens, maximum) = stats.get();
            stats.set((
                calls + 1,
                tokens + batch.count,
                maximum.max(batch.start + batch.count - 1),
            ));
        });
        if batch.start.is_multiple_of(1024) || batch.count == 1 {
            eprintln!(
                "gpu_strict_global start={} count={} heads={}",
                batch.start, batch.count, heads.query
            );
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn probe_strict_attention_stages(
        &self,
        cache: &Kv,
        position: usize,
        heads: Heads,
        query: &[f32],
        gates: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        use crate::ops::Ops;

        require(
            heads.width == 128
                && position < cache.capacity
                && query.len() == heads.query_width()
                && gates.len() == heads.query,
        )?;
        let batch = Batch {
            start: position,
            count: 1,
        };
        let mut cursor = self.ids(1)?;
        self.prepare_batch(batch, &[0], &mut cursor)?;
        let query = self.vector(query.to_vec())?;
        let gates = self.vector(gates.to_vec())?;
        let output = self.scratch(heads.query_width())?;
        let scores = self.allocate(heads.query * (cache.capacity + 2), false)?;
        let mut raw = vec![0.0; scores.len()];
        let score_kernel = Self::gpu_score_kernel();
        let (softmax_kernel, softmax_threads) = Self::gpu_softmax_kernel();
        let shared_tokens = Self::gpu_shared_tokens();
        require(shared_tokens == 0 || (heads.query / heads.kv).is_multiple_of(4))?;
        let grid = if shared_tokens > 0 {
            [dim(heads.query / 4), 1, 1]
        } else {
            [dim(heads.query), 1, 1]
        };
        let score_threads = if shared_tokens > 0 {
            dim(shared_tokens * 128)
        } else {
            32
        };
        let value_threads = if shared_tokens > 0 {
            dim(shared_tokens * 128)
        } else {
            128
        };
        let value_kernel = match shared_tokens {
            2 => Kernel::StrictValuesShared,
            4 => Kernel::StrictValuesShared4,
            _ => Kernel::StrictValues,
        };
        launch!(self, (score_kernel), grid, score_threads;
            query.pointer(), cache.keys.pointer(), cache.keys.pointer(), scores.pointer(), cursor.pointer(),
            dim(heads.query), dim(heads.kv), dim(heads.width), 0u32,
            dim(cache.capacity), 0u32, 0u32, 1u32)?;
        self.probe_download(&scores, &mut raw)?;
        launch!(self, (softmax_kernel), [dim(heads.query), 1, 1], softmax_threads;
            scores.pointer(), cursor.pointer(), dim(heads.query), 0u32, dim(cache.capacity), 0u32, 1u32)?;
        let mut probabilities = vec![0.0; scores.len()];
        self.probe_download(&scores, &mut probabilities)?;
        launch!(self, (value_kernel), grid, value_threads;
            scores.pointer(), cache.values.pointer(), cache.values.pointer(), gates.pointer(), output.pointer(),
            cursor.pointer(), dim(heads.query), dim(heads.kv), dim(heads.width),
            0u32, dim(cache.capacity), 0u32, 0u32, 1u32)?;
        let mut attended = vec![0.0; output.len()];
        self.probe_download(&output, &mut attended)?;
        Ok((raw, probabilities, attended))
    }
}
