//! CUDA implementation of Mellum preparation, routing and expert accumulation.

use super::{
    Cuda, Kv,
    attention::PreparedAttention,
    buffer::Buffer,
    dispatch::{dim, grid, launch, require},
};
use crate::{
    Error, Result,
    ops::{Batch, Heads},
};

impl Cuda {
    #[cfg(test)]
    pub(crate) fn set_warp_route_probe(&self, active: bool) {
        self.warp_routes
            .store(active, std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn select_mellum_routes(&self, router: &Buffer, count: usize) -> Result<()> {
        require(count > 0 && router.len() >= count * 64)?;
        #[cfg(test)]
        if self.warp_routes.load(std::sync::atomic::Ordering::Relaxed) {
            return launch!(self, MellumRoutesWarp, [dim(count),1,1],32; router.pointer());
        }
        launch!(self, MellumRoutes, [dim(count),1,1],32; router.pointer())
    }

    #[cfg(test)]
    pub(crate) fn upload_route_probe(&self, router: &Buffer, routes: &[f32]) -> Result<()> {
        router.upload_f32(routes)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mellum_attention(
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
        launch!(self, MellumPrepare, [dim(heads.query + heads.kv), dim(batch.count), 1], 128;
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

    pub(crate) fn mellum_routes(&self, scores: &mut Buffer) -> Result<[(usize, f32); 8]> {
        require(scores.len() >= 64)?;
        self.select_mellum_routes(scores, 1)?;
        let mut compact = [0.0_f32; 16];
        scores.download_f32(&mut compact)?;
        if compact[0] < 0.0 {
            return Err(Error::invalid("invalid Mellum router scores"));
        }
        let mut selected = [(0, 0.0); 8];
        for i in 0..8 {
            let id = compact[i] as usize;
            let weight = compact[8 + i];
            if id >= 64 || compact[i] != id as f32 || !weight.is_finite() || weight < 0.0 {
                return Err(Error::device("invalid Mellum CUDA route"));
            }
            selected[i] = (id, weight);
        }
        Ok(selected)
    }

    pub(crate) fn mellum_accumulate(
        &self,
        dst: &mut Buffer,
        src: &Buffer,
        weight: f32,
        first: bool,
        len: usize,
    ) -> Result<()> {
        require(len > 0 && src.len() >= len && dst.len() >= len && weight.is_finite())?;
        launch!(self, MellumAccumulate, grid(len, 256), 256;
            dst.pointer(), src.pointer(), weight, dim(len), u32::from(first))
    }

    pub(crate) fn mellum_concat(
        &self,
        embedding: &Buffer,
        hidden: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        require(
            embedding.len() > 0
                && embedding.len() == hidden.len()
                && out.len() >= 2 * embedding.len(),
        )?;
        launch!(self, MellumConcat, grid(2 * embedding.len(), 256), 256;
            embedding.pointer(), hidden.pointer(), out.pointer(), dim(embedding.len()))
    }

    pub(crate) fn mellum_zero(&self, output: &mut Buffer) -> Result<()> {
        output.clear()
    }

    #[cfg(test)]
    pub(crate) fn probe_download(&self, source: &Buffer, output: &mut [f32]) -> Result<()> {
        source.download_f32(output)
    }
}

#[cfg(test)]
mod tests;
