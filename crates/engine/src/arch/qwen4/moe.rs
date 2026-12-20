//! Routed MoE execution for Qwen4 across CPU scalar/SIMD and CUDA
//! `DisjointExpertCache` (`strict` F32 and `balanced` `dp4a`).

use super::{
    ops::Qwen4Ops,
    weights::{ExpertStore, Network},
    workspace::Scratch,
};
use crate::{Error, Result, cpu};

impl<D: Qwen4Ops + 'static> Network<D>
where
    D::Buffer: 'static,
{
    pub(super) fn is_layer_full_gpu_fast(&self, layer_idx: usize) -> bool {
        match &self.experts {
            ExpertStore::Cpu(_) => {
                let _ = layer_idx;
                false
            }
            #[cfg(feature = "cuda")]
            ExpertStore::Cuda(mutex) => {
                let Ok(cuda) = cuda_ref(&self.device) else {
                    return false;
                };
                mutex
                    .lock()
                    .map(|g| g.cache.is_layer_full_gpu_fast(cuda, layer_idx))
                    .unwrap_or(false)
            }
        }
    }

    pub(super) fn run_routed_moe(
        &self,
        layer_idx: usize,
        count: usize,
        s: &mut Scratch<D>,
    ) -> Result<()> {
        let cfg = &self.config;
        let w = cfg.width;
        let inner = cfg.expert_ffn;
        let ne = cfg.expert_count;
        let top_k = cfg.expert_used_count;

        match &self.experts {
            ExpertStore::Cpu(layers) => {
                let router_f: &[f32] = cpu_as_slice(&s.router)?;
                let input_f: &[f32] = cpu_as_slice(&s.mixed)?;
                let out_f: &mut [f32] = cpu_as_mut_slice(&mut s.branch)?;
                let exp = &layers[layer_idx];

                let mut g = vec![0.0_f32; inner];
                let mut u = vec![0.0_f32; inner];
                let mut p = vec![0.0_f32; w];
                for t in 0..count {
                    let mut probs = router_f[t * ne..(t + 1) * ne].to_vec();
                    cpu::softmax(&mut probs);
                    let mut ranked: Vec<(f32, usize)> =
                        probs.iter().enumerate().map(|(i, &pr)| (pr, i)).collect();
                    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let top = &ranked[..top_k];
                    let sum_w: f32 = top.iter().map(|(pr, _)| *pr).sum();
                    let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
                    let dst = &mut out_f[t * w..(t + 1) * w];
                    dst.fill(0.0);
                    let x = &input_f[t * w..(t + 1) * w];
                    for &(pr, e) in top {
                        let wt = pr * inv;
                        exp.gate[e].project(x, &mut g);
                        exp.up[e].project(x, &mut u);
                        cpu::swiglu(&mut g, &u);
                        exp.down[e].project(&g, &mut p);
                        for (o, &v) in dst.iter_mut().zip(&p) {
                            *o += v * wt;
                        }
                    }
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            ExpertStore::Cuda(mutex) => {
                let cuda = cuda_ref(&self.device)?;
                let router_b = cuda_buf(&s.router)?;
                let input_b = cuda_buf(&s.mixed)?;
                let out_b = cuda_buf_mut(&mut s.branch)?;
                let gates_b = cuda_buf_mut(&mut s.moe_gates)?;
                let up_b = cuda_buf_mut(&mut s.moe_up)?;
                let proj_b = cuda_buf_mut(&mut s.moe_proj)?;

                self.cuda_meta
                    .admission
                    .verify_stream_slabs_pre(cuda, count)?;
                let mut guard = mutex
                    .lock()
                    .map_err(|_| Error::invalid("Qwen4 expert cache lock poisoned"))?;
                let res = guard.cache.run_layer_moe(
                    cuda,
                    crate::cuda::moe::stream::OffloadMoeArgs {
                        layer_idx,
                        router_logits: router_b,
                        input: input_b,
                        output: out_b,
                        gates: gates_b,
                        up: up_b,
                        projected: proj_b,
                        count,
                        top_k,
                        renorm: true,
                    },
                );
                if res.is_ok() && count >= 8 {
                    self.cuda_meta.admission.mark_slabs_materialized();
                }
                res
            }
        }
    }
}

fn cpu_as_slice<B: 'static>(buf: &B) -> Result<&[f32]> {
    (buf as &dyn std::any::Any)
        .downcast_ref::<Vec<f32>>()
        .map(Vec::as_slice)
        .ok_or_else(|| Error::invalid("expected CPU buffer"))
}

fn cpu_as_mut_slice<B: 'static>(buf: &mut B) -> Result<&mut [f32]> {
    (buf as &mut dyn std::any::Any)
        .downcast_mut::<Vec<f32>>()
        .map(Vec::as_mut_slice)
        .ok_or_else(|| Error::invalid("expected CPU buffer"))
}

#[cfg(feature = "cuda")]
fn cuda_ref<D: 'static>(dev: &D) -> Result<&crate::cuda::Cuda> {
    (dev as &dyn std::any::Any)
        .downcast_ref::<crate::cuda::Cuda>()
        .ok_or_else(|| Error::invalid("expected CUDA device"))
}

#[cfg(feature = "cuda")]
fn cuda_buf<B: 'static>(buf: &B) -> Result<&crate::cuda::device::buffer::Buffer> {
    (buf as &dyn std::any::Any)
        .downcast_ref::<crate::cuda::device::buffer::Buffer>()
        .ok_or_else(|| Error::invalid("expected CUDA buffer"))
}

#[cfg(feature = "cuda")]
fn cuda_buf_mut<B: 'static>(buf: &mut B) -> Result<&mut crate::cuda::device::buffer::Buffer> {
    (buf as &mut dyn std::any::Any)
        .downcast_mut::<crate::cuda::device::buffer::Buffer>()
        .ok_or_else(|| Error::invalid("expected CUDA buffer"))
}
