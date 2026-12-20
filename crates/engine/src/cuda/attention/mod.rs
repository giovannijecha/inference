//! Shared CUDA attention after architecture-specific Q/K preparation.

pub(crate) mod paged;
mod paged_d128;
pub(crate) mod rel_paged;
pub(crate) mod sparse_indexer;
pub(crate) mod tiered_sparse;
mod tiered_staging_dma;
mod tiered_store;

use crate::{
    Result,
    cuda::{
        Cuda, Kv,
        device::{
            buffer::Buffer,
            context::Kernel,
            dispatch::{dim, launch, require},
        },
    },
    format::limits::MAX_CONTEXT_TOKENS,
    ops::{Batch, Heads},
};

#[cfg(test)]
thread_local! {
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
        let ring_mask = if cache.capacity.is_power_of_two() {
            dim(cache.capacity - 1)
        } else {
            u32::MAX
        };
        let gate = gates.map_or(0, Buffer::pointer);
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
                scores.pointer(), gate, output.pointer(), dim(width), dim(chunks))?;
        } else if (2..=4).contains(&batch.count)
            && width == 128
            && cache.context >= 128
            && scores.len() >= batch.count * h.query * cache.capacity.div_ceil(64) * (width + 2)
        {
            let chunks = cache.capacity.div_ceil(64);
            launch!(self, AttentionPartial128Multi, [dim(h.query * chunks), dim(batch.count), 1], 256;
                q.pointer(), k.pointer(), v.pointer(), cache.keys.pointer(), cache.values.pointer(),
                scores.pointer(), ids.pointer(), dim(h.query), dim(h.kv), dim(width),
                dim(window.unwrap_or(0)), dim(cache.capacity), ring_mask, dim(chunks))?;
            launch!(self, AttentionMergeMulti, [dim(h.query), dim(batch.count), 1], 128;
                scores.pointer(), gate, output.pointer(), dim(h.query), dim(width), dim(chunks))?;
        } else if self.compute == crate::CudaCompute::Balanced && width == 128 && batch.count >= 32
        {
            launch!(self, AttentionTcWidth128, [dim(h.query), dim(batch.count).div_ceil(16), 1], 128;
                q.pointer(), k.pointer(), v.pointer(), cache.keys.pointer(), cache.values.pointer(),
                gate, output.pointer(), ids.pointer(), dim(h.query), dim(h.kv),
                dim(window.unwrap_or(0)), dim(cache.capacity), ring_mask, dim(batch.count))?;
        } else if width == 128 && (batch.count >= 2 || cache.capacity > 4096) {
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
                dim(window.unwrap_or(0)), dim(cache.capacity), ring_mask)?;
        }
        if window.is_some() && batch.count > 1 {
            launch!(self, CommitAttention, [dim(batch.count.min(cache.capacity) * h.kv), 1, 1], 128;
                k.pointer(), v.pointer(), cache.keys.pointer(), cache.values.pointer(), ids.pointer(),
                dim(h.kv), dim(width), dim(cache.capacity), dim(batch.count), ring_mask)?;
        }
        Ok(())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn amplitude_attention(
        &self,
        cache: &mut Kv,
        heads: Heads,
        batch: Batch,
        window: Option<usize>,
        epsilon: f32,
        amplitude: f32,
        query_norm: &Buffer,
        key_norm: &Buffer,
        rotations: &Buffer,
        ids: &Buffer,
        query: &mut Buffer,
        key: &mut Buffer,
        value: &Buffer,
        scores: &mut Buffer,
        output: &mut Buffer,
    ) -> Result<()> {
        require(
            heads.query == 32
                && heads.kv == 4
                && heads.width == 128
                && batch.count > 0
                && batch
                    .start
                    .checked_add(batch.count)
                    .is_some_and(|end| end <= cache.context)
                && cache.capacity > 0
                && window != Some(0)
                && cache.capacity == window.map_or(cache.context, |size| cache.context.min(size))
                && query_norm.len() == heads.width
                && key_norm.len() == heads.width
                && rotations.len() >= batch.count * heads.width
                && ids.len() > batch.count
                && query.len() >= batch.count * heads.query_width()
                && key.len() >= batch.count * heads.kv_width()
                && value.len() >= batch.count * heads.kv_width()
                && output.len() >= batch.count * heads.query_width()
                && epsilon.is_finite()
                && epsilon > 0.0
                && amplitude.is_finite()
                && amplitude > 0.0,
        )?;
        launch!(self, AmplitudePrepare, [dim(heads.query + heads.kv), dim(batch.count), 1], 128;
            query.pointer(), key.pointer(), value.pointer(),
            query_norm.pointer(), key_norm.pointer(), rotations.pointer(),
            cache.keys.pointer(), cache.values.pointer(), dim(heads.query),
            dim(heads.kv), dim(heads.width), epsilon, amplitude,
            ids.pointer(), dim(cache.capacity), u32::from(window.is_none() || batch.count == 1))?;
        self.attend_prepared(
            cache,
            PreparedAttention {
                batch,
                heads,
                window,
                ids,
                q: query,
                k: key,
                v: value,
                gates: None,
                output,
                scores,
            },
        )
    }

    /// Applies NeoX (`!interleaved`) or Llama (`interleaved`) RoPE in-place to Q and K.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_rope_qk_inplace(
        &self,
        q: &mut Buffer,
        k: &mut Buffer,
        rotations: &Buffer,
        heads: Heads,
        rotary_dim: usize,
        count: usize,
        interleaved: bool,
    ) -> Result<()> {
        require(
            count > 0
                && rotary_dim > 0
                && rotary_dim <= heads.width
                && rotary_dim.is_multiple_of(2)
                && q.len() >= count * heads.query_width()
                && k.len() >= count * heads.kv_width()
                && rotations.len() >= count * rotary_dim,
        )?;
        let blocks = dim(count * (heads.query + heads.kv));
        launch!(self, RopeQkInplace, [blocks, 1, 1], 128;
            q.pointer(), k.pointer(), rotations.pointer(),
            dim(count), dim(heads.query), dim(heads.kv),
            dim(heads.width), dim(rotary_dim), u32::from(interleaved))
    }
}
