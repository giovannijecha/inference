//! Mellum's explicit CUDA device operations.

#[cfg(test)]
use super::routing::SelectedRoutes;
use super::{
    config::{ACTIVE, HEADS},
    routing::{Attention, RoutedOps},
};
use crate::{Result, cuda::Cuda, ops::Ops};

impl RoutedOps for Cuda {
    #[cfg(test)]
    fn diagnostic_router_scores(&self, router: &Self::Buffer, len: usize) -> Result<Vec<f32>> {
        let mut scores = vec![0.0; len];
        self.probe_download(router, &mut scores)?;
        Ok(scores)
    }
    #[cfg(test)]
    fn diagnostic_selected_routes(
        &self,
        router: &Self::Buffer,
        count: usize,
    ) -> Result<SelectedRoutes> {
        let mut scores = vec![0.0; count * 64];
        self.probe_download(router, &mut scores)?;
        let mut selected = Vec::with_capacity(count);
        for row in scores.chunks_exact(64) {
            let mut ids = [0; 8];
            for (id, &value) in ids.iter_mut().zip(row) {
                if !value.is_finite() || !(0.0..64.0).contains(&value) || value.fract() != 0.0 {
                    return Err(crate::Error::invalid("invalid selected CUDA expert ID"));
                }
                *id = value as u8;
            }
            let mut weights = [0.0; 8];
            weights.copy_from_slice(&row[8..16]);
            if weights
                .iter()
                .any(|&value| !value.is_finite() || !(0.0..=1.0).contains(&value))
            {
                return Err(crate::Error::invalid("invalid selected CUDA expert weight"));
            }
            selected.push((ids, weights));
        }
        Ok(Some(selected))
    }
    #[cfg(test)]
    fn diagnostic_override_routes(&self, router: &mut Self::Buffer, routes: &[f32]) -> Result<()> {
        self.upload_route_probe(router, routes)
    }
    fn project_rows(
        &self,
        matrix: &Self::Matrix,
        input: &Self::Buffer,
        out: &mut Self::Buffer,
        count: usize,
    ) -> Result<()> {
        if (2..8).contains(&count) {
            self.project_small_rows(matrix, input, out, count)
        } else {
            self.project(matrix, input, out, count)
        }
    }
    fn target_context_limit(&self, _file_type: u32) -> usize {
        65_536
    }
    fn routed_tile(&self, context: usize) -> usize {
        #[cfg(test)]
        let tile = self
            .routed_probe_tile
            .load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let tile = 32;
        context.clamp(2, tile)
    }
    fn device_routes(&self) -> bool {
        true
    }
    fn mix_experts(
        &self,
        layer: &super::Layer<Self>,
        input: &Self::Buffer,
        out: &mut Self::Buffer,
        b: &mut super::experts::ExpertBuffers<Self>,
        count: usize,
    ) -> Result<()> {
        self.routed_ffn(
            &layer.table,
            [&layer.gate, &layer.up, &layer.down],
            input,
            out,
            &mut b.router,
            &mut b.gate,
            &mut b.up,
            &mut b.projected,
            b.group_plan.as_ref().expect("CUDA grouped route scratch"),
            count,
        )
    }
    fn attend_row(&self, cache: &mut Self::Kv, a: Attention<'_, Self>) -> Result<()> {
        self.mellum_attention(
            cache,
            HEADS,
            a.sequence.batch,
            a.window,
            a.epsilon,
            a.amplitude,
            a.query_norm,
            a.key_norm,
            a.rotations,
            a.sequence.ids,
            a.query,
            a.key,
            a.value,
            a.scores,
            a.output,
        )
    }

    fn routes(&self, scores: &mut Self::Buffer) -> Result<[(usize, f32); ACTIVE]> {
        self.mellum_routes(scores)
    }

    fn accumulate(
        &self,
        dst: &mut Self::Buffer,
        src: &Self::Buffer,
        weight: f32,
        first: bool,
        len: usize,
    ) -> Result<()> {
        self.mellum_accumulate(dst, src, weight, first, len)
    }
}
