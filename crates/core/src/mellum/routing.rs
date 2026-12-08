//! Device operations specific to an ungated attention and routed expert layer.

use super::config::{ACTIVE, EXPERTS, HEADS};
use super::{
    Layer,
    experts::{self, ExpertBuffers},
};
use crate::{
    Error, Result,
    cpu::{self, Cpu, KvCache},
    ops::Ops,
};

#[cfg(test)]
std::thread_local! {
    static CPU_TILE_PROBE: std::cell::Cell<usize> = const { std::cell::Cell::new(128) };
}

#[cfg(test)]
pub(super) fn set_cpu_tile_probe(tile: usize) {
    assert!(matches!(tile, 128 | 256));
    CPU_TILE_PROBE.with(|probe| probe.set(tile));
}

pub(crate) struct Attention<'a, D: Ops> {
    pub(super) sequence: crate::ops::Sequence<'a, D>,
    pub(super) window: Option<usize>,
    pub(super) epsilon: f32,
    pub(super) amplitude: f32,
    pub(super) query_norm: &'a D::Vector,
    pub(super) key_norm: &'a D::Vector,
    pub(super) rotations: &'a D::Rotations,
    pub(super) query: &'a mut D::Buffer,
    pub(super) key: &'a mut D::Buffer,
    pub(super) value: &'a D::Buffer,
    pub(super) scores: &'a mut D::Buffer,
    pub(super) output: &'a mut D::Buffer,
}

#[cfg(all(test, feature = "cuda"))]
pub(super) type SelectedRoutes = Option<Vec<([u8; ACTIVE], [f32; ACTIVE])>>;

pub(crate) trait RoutedOps: Ops {
    #[cfg(all(test, feature = "cuda"))]
    fn diagnostic_router_scores(&self, router: &Self::Buffer, len: usize) -> Result<Vec<f32>>;
    #[cfg(all(test, feature = "cuda"))]
    fn diagnostic_selected_routes(
        &self,
        router: &Self::Buffer,
        count: usize,
    ) -> Result<SelectedRoutes>;
    #[cfg(all(test, feature = "cuda"))]
    fn diagnostic_override_routes(&self, router: &mut Self::Buffer, routes: &[f32]) -> Result<()>;
    fn project_rows(
        &self,
        matrix: &Self::Matrix,
        input: &Self::Buffer,
        out: &mut Self::Buffer,
        count: usize,
    ) -> Result<()> {
        self.project(matrix, input, out, count)
    }
    fn target_context_limit(&self, file_type: u32) -> usize;
    fn device_routes(&self) -> bool {
        false
    }
    fn routed_tile(&self, _context: usize) -> usize {
        1
    }
    fn mix_experts(
        &self,
        layer: &Layer<Self>,
        input: &Self::Buffer,
        out: &mut Self::Buffer,
        scratch: &mut ExpertBuffers<Self>,
        count: usize,
    ) -> Result<()> {
        if count != 1 {
            return Err(Error::unsupported(
                "multi-row expert dispatch on this placement",
            ));
        }
        experts::one(self, layer, input, out, scratch)
    }
    fn attend_row(&self, cache: &mut Self::Kv, args: Attention<'_, Self>) -> Result<()>;
    fn routes(&self, scores: &mut Self::Buffer) -> Result<[(usize, f32); ACTIVE]>;
    fn accumulate(
        &self,
        dst: &mut Self::Buffer,
        src: &Self::Buffer,
        weight: f32,
        first: bool,
        len: usize,
    ) -> Result<()>;
}

pub(super) fn select(logits: &mut [f32]) -> Result<[(usize, f32); ACTIVE]> {
    if logits.len() != EXPERTS || logits.iter().any(|x| !x.is_finite()) {
        return Err(Error::invalid("invalid Mellum router scores"));
    }
    cpu::softmax(logits);
    let mut ranked = [(usize::MAX, f32::NEG_INFINITY); ACTIVE];
    for (id, &prob) in logits.iter().enumerate() {
        // Earlier expert IDs win exact ties. Keep the same descending order
        // for renormalization and the residual reduction on every device.
        if let Some(i) = ranked.iter().position(|&(_, p)| prob > p) {
            ranked.copy_within(i..ACTIVE - 1, i + 1);
            ranked[i] = (id, prob);
        }
    }
    let mass: f32 = ranked.iter().map(|&(_, p)| p).sum();
    for (_, p) in &mut ranked {
        *p /= mass;
    }
    Ok(ranked)
}

impl RoutedOps for Cpu {
    #[cfg(all(test, feature = "cuda"))]
    fn diagnostic_router_scores(&self, router: &Self::Buffer, len: usize) -> Result<Vec<f32>> {
        Ok(router[..len].to_vec())
    }
    #[cfg(all(test, feature = "cuda"))]
    fn diagnostic_selected_routes(
        &self,
        _router: &Self::Buffer,
        _count: usize,
    ) -> Result<SelectedRoutes> {
        Ok(None)
    }
    #[cfg(all(test, feature = "cuda"))]
    fn diagnostic_override_routes(&self, router: &mut Self::Buffer, routes: &[f32]) -> Result<()> {
        router[..routes.len()].copy_from_slice(routes);
        Ok(())
    }
    fn target_context_limit(&self, file_type: u32) -> usize {
        match (self.kernel(), file_type) {
            (crate::CpuKernel::Avx2Packed, 7) => 16_384,
            (crate::CpuKernel::Avx2Packed, 15 | 18) => 32_768,
            _ => 512,
        }
    }

    fn routed_tile(&self, context: usize) -> usize {
        if self.kernel() == crate::CpuKernel::Avx2Packed {
            #[cfg(test)]
            let tile = CPU_TILE_PROBE.with(std::cell::Cell::get);
            #[cfg(not(test))]
            let tile = 128;
            context.min(tile)
        } else {
            1
        }
    }

    fn attend_row(&self, cache: &mut KvCache, a: Attention<'_, Self>) -> Result<()> {
        let q_width = HEADS.query_width();
        let kv_width = HEADS.kv_width();
        let pairs = HEADS.width / 2;
        for i in 0..a.sequence.batch.count {
            let query = &mut a.query[i * q_width..][..q_width];
            let key = &mut a.key[i * kv_width..][..kv_width];
            let rotations = &a.rotations[i * pairs..][..pairs];
            cpu::rms_norm_heads(query, a.query_norm, a.epsilon);
            cpu::rms_norm_heads(key, a.key_norm, a.epsilon);
            if a.amplitude == 1.0 {
                cpu::rope(query, rotations);
                cpu::rope(key, rotations);
            } else {
                let mut scaled = [(0.0, 0.0); HEADS.width / 2];
                for (dst, &(sin, cos)) in scaled.iter_mut().zip(rotations) {
                    *dst = (sin * a.amplitude, cos * a.amplitude);
                }
                cpu::rope(query, &scaled);
                cpu::rope(key, &scaled);
            }
        }
        self.attend_prepared(
            cache,
            cpu::Prepared {
                batch: a.sequence.batch,
                heads: HEADS,
                window: a.window,
                query: a.query,
                key: a.key,
                value: a.value,
                gates: None,
                scores: a.scores,
                output: a.output,
            },
        )
    }
    fn routes(&self, scores: &mut Vec<f32>) -> Result<[(usize, f32); ACTIVE]> {
        select(&mut scores[..EXPERTS])
    }

    fn mix_experts(
        &self,
        layer: &Layer<Self>,
        input: &Vec<f32>,
        out: &mut Vec<f32>,
        scratch: &mut ExpertBuffers<Self>,
        count: usize,
    ) -> Result<()> {
        if count == 1
            && self.kernel() == crate::CpuKernel::Avx2Packed
            && scratch.gate.len() >= ACTIVE * super::config::INNER
        {
            experts::cpu_decode(self, layer, input, out, scratch)
        } else if count == 1 {
            experts::one(self, layer, input, out, scratch)
        } else {
            experts::cpu_tile(self, layer, input, out, scratch, count)
        }
    }

    fn accumulate(
        &self,
        dst: &mut Vec<f32>,
        src: &Vec<f32>,
        weight: f32,
        first: bool,
        len: usize,
    ) -> Result<()> {
        experts::weighted(&mut dst[..len], &src[..len], weight, first);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_mass_ties_extremes_and_non_finite_scores() {
        let mut logits = [0.0; EXPERTS];
        let routes = select(&mut logits).unwrap();
        assert_eq!(routes, std::array::from_fn(|i| (i, 0.125)));
        logits.fill(-1000.0);
        logits[41] = 100.0;
        logits[63] = 100.0;
        let routes = select(&mut logits).unwrap();
        assert_eq!(&routes[..2], &[(41, 0.5), (63, 0.5)]);
        assert_eq!(routes[2], (0, 0.0));
        logits[0] = f32::NAN;
        assert!(select(&mut logits).is_err());
    }
}
