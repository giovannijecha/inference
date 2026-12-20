//! CPU and shared weight containers for `inkling2_loop`.

use super::config::Config;
use crate::{
    Error, Result,
    cpu::Cpu,
    format::{gguf::Gguf, weights::WeightType},
    ops::DeviceBackend,
    ops::Ops,
};

#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "cuda")]
use crate::cuda::moe::cache::DisjointExpertCache;

/// Attention input norms: shared `attn_norm` on window layers, separate Q/K/V on global layers.
pub(crate) enum AttnNorms<D: DeviceBackend> {
    Shared(D::Vector),
    Separate {
        q: D::Vector,
        k: D::Vector,
        v: D::Vector,
    },
}

/// Low-rank gated message-passing controller for one sub-input (`q`, `k`, `v`, or `ffn`).
pub(crate) struct LoopCtrlSub<D: DeviceBackend> {
    pub(crate) down: D::Matrix,
    pub(crate) forget: D::Matrix,
    pub(crate) gain: D::Matrix,
}

/// Loop controller weights for physical layers inside `loop.start..loop.end`.
pub(crate) struct LoopCtrl<D: DeviceBackend> {
    pub(crate) msg_query: D::Vector,
    pub(crate) q: LoopCtrlSub<D>,
    pub(crate) k: LoopCtrlSub<D>,
    pub(crate) v: LoopCtrlSub<D>,
    pub(crate) ffn: LoopCtrlSub<D>,
}

/// CPU-resident per-layer MoE expert matrices (scalar reference path).
pub(crate) struct CpuExperts {
    pub(crate) gate: Vec<<Cpu as Ops>::Matrix>,
    pub(crate) up: Vec<<Cpu as Ops>::Matrix>,
    pub(crate) down: Vec<<Cpu as Ops>::Matrix>,
}

/// Shared per-physical-layer weights parameterized by backend `D`.
pub(crate) struct Layer<D: DeviceBackend> {
    pub(crate) is_global: bool,
    pub(crate) attn_res_query: Option<D::Vector>,
    pub(crate) attn_norms: AttnNorms<D>,
    pub(crate) wq: D::Matrix,
    pub(crate) wk: D::Matrix,
    pub(crate) wv: D::Matrix,
    pub(crate) wrel: D::Matrix,
    pub(crate) wgate: D::Matrix,
    pub(crate) wsink: D::Matrix,
    pub(crate) wo: D::Matrix,
    pub(crate) k_conv: D::Vector,
    pub(crate) v_conv: D::Vector,
    pub(crate) k_conv_proj: Option<D::Matrix>,
    pub(crate) v_conv_proj: Option<D::Matrix>,
    pub(crate) q_clip: D::Vector,
    pub(crate) rel_clip: D::Vector,
    pub(crate) rel_bias: D::Vector,
    pub(crate) attn_post_conv: D::Vector,
    pub(crate) ffn_res_query: D::Vector,
    pub(crate) ffn_norm: D::Vector,
    pub(crate) ffn_gate_inp: D::Matrix,
    pub(crate) exp_probs_b: D::Vector,
    pub(crate) gu_scales_host: Option<Vec<f32>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) gu_scales_dev: Option<D::Vector>,
    pub(crate) dn_scales_host: Option<Vec<f32>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) dn_scales_dev: Option<D::Vector>,
    pub(crate) ffn_post_conv: D::Vector,
    pub(crate) loop_ctrl: Option<LoopCtrl<D>>,
}

/// Backend-specific MoE expert store (`Cpu` resident vs `Cuda` `DisjointExpertCache`).
pub(crate) enum ExpertStore {
    Cpu(Vec<CpuExperts>),
    #[cfg(feature = "cuda")]
    Cuda(Box<Mutex<DisjointExpertCache>>),
}

/// Complete loaded `inkling2_loop` model on backend `D`.
pub(crate) struct Network<D: DeviceBackend> {
    pub(crate) device: D,
    pub(crate) config: Config,
    pub(crate) embedding: D::Matrix,
    pub(crate) embedding_norm: D::Vector,
    pub(crate) layers: Vec<Layer<D>>,
    pub(crate) output_res_query: D::Vector,
    pub(crate) output_norm: D::Vector,
    pub(crate) output: D::Matrix,
    pub(crate) experts: ExpertStore,
    #[cfg(feature = "cuda")]
    pub(crate) options: crate::LoadOptions,
    #[cfg(feature = "cuda")]
    pub(crate) shared_pool: Mutex<Option<Arc<Mutex<super::cuda_pool::SharedInklingPool>>>>,
    #[cfg(feature = "cuda")]
    pub(crate) batch_aux: Mutex<Option<super::cuda_batch::BatchAux>>,
    #[cfg(feature = "cuda")]
    pub(crate) scratch_pool: Mutex<Option<super::workspace::CudaScratch>>,
    #[cfg(feature = "cuda")]
    pub(crate) graph_budget: std::sync::Arc<Mutex<super::cuda_graph::GraphBudget>>,
    #[cfg(feature = "cuda")]
    pub(crate) gpu_moe_bytes: usize,
    #[cfg(feature = "cuda")]
    pub(crate) host_moe_bytes: usize,
}

impl<D: DeviceBackend> Network<D> {
    pub(crate) fn config(&self) -> &Config {
        &self.config
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.config.context_limit
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn device(&self) -> &D {
        &self.device
    }
}

pub(super) fn load_matrix<D: DeviceBackend>(
    gguf: &mut Gguf,
    device: &D,
    name: &str,
    columns: usize,
    rows: usize,
) -> Result<D::Matrix> {
    let tensor = gguf.take_matrix(name, columns, rows)?;
    let kind = tensor.kind();
    check_supported_kind(name, kind)?;
    gguf.with_matrix_slice(&tensor, |bytes| {
        kind.validate(bytes)?;
        device.matrix_slice(kind, columns, rows, bytes)
    })
}

pub(super) fn load_vocab_matrix<D: DeviceBackend>(
    gguf: &mut Gguf,
    device: &D,
    name: &str,
    columns: usize,
    padded_rows: usize,
    active_rows: usize,
) -> Result<D::Matrix> {
    let tensor = gguf.take_matrix(name, columns, padded_rows)?;
    let kind = tensor.kind();
    check_supported_kind(name, kind)?;
    let rb = kind
        .row_bytes(columns)
        .ok_or_else(|| Error::invalid("vocab matrix width incompatible"))?;
    gguf.with_matrix_slice(&tensor, |bytes| {
        let active = &bytes[..active_rows * rb];
        kind.validate(active)?;
        device.matrix_slice(kind, columns, active_rows, active)
    })
}

fn check_supported_kind(name: &str, kind: WeightType) -> Result<()> {
    match kind {
        WeightType::F32
        | WeightType::F16
        | WeightType::Bf16
        | WeightType::Q8_0
        | WeightType::Q4K
        | WeightType::Q5K
        | WeightType::Q6K
        | WeightType::Iq4Nl
        | WeightType::Iq4Xs
        | WeightType::Iq3Xxs
        | WeightType::Iq3S
        | WeightType::Nvfp4 => Ok(()),
        other => Err(Error::unsupported(format!(
            "inkling2_loop tensor {name} encoding {other:?}"
        ))),
    }
}

pub(super) fn load_dense_layers<D: DeviceBackend>(
    gguf: &mut Gguf,
    device: &D,
    config: &Config,
) -> Result<Vec<Layer<D>>> {
    let d = config.width;
    let q_dim = config.heads.query_width();
    let kv_dim = config.heads.kv_width();
    let rel_dim = config.heads.query * config.d_rel;
    let nh = config.heads.query;
    let nkv = config.heads.kv;
    let lc = config.l_cache;
    let ne = config.expert_count;
    let rk = config.loop_gate_rank;

    let mut layers = Vec::with_capacity(config.physical_layers);
    for i in 0..config.physical_layers {
        let p = format!("blk.{i}");
        let is_global = config.is_global(i);
        let re = config.rel_extent_for(i);

        let attn_res_query = if is_global {
            Some(device.vector(gguf.floats(&format!("{p}.attn_res_query.weight"), &[d, 3])?)?)
        } else if i == 0 {
            None
        } else {
            Some(device.vector(gguf.floats(&format!("{p}.attn_res_query.weight"), &[d])?)?)
        };

        let attn_norms = if is_global {
            AttnNorms::Separate {
                q: device.vector(gguf.floats(&format!("{p}.attn_q_inp_norm.weight"), &[d])?)?,
                k: device.vector(gguf.floats(&format!("{p}.attn_k_inp_norm.weight"), &[d])?)?,
                v: device.vector(gguf.floats(&format!("{p}.attn_v_inp_norm.weight"), &[d])?)?,
            }
        } else {
            AttnNorms::Shared(device.vector(gguf.floats(&format!("{p}.attn_norm.weight"), &[d])?)?)
        };

        let wq = load_matrix(gguf, device, &format!("{p}.attn_q.weight"), d, q_dim)?;
        let wk = load_matrix(gguf, device, &format!("{p}.attn_k.weight"), d, kv_dim)?;
        let wv = load_matrix(gguf, device, &format!("{p}.attn_v.weight"), d, kv_dim)?;
        let wrel = load_matrix(gguf, device, &format!("{p}.attn_rel.weight"), d, rel_dim)?;
        let wgate = load_matrix(gguf, device, &format!("{p}.attn_gate.weight"), d, q_dim)?;
        let wsink = load_matrix(gguf, device, &format!("{p}.attn_sink_proj.weight"), d, nh)?;
        let wo = load_matrix(gguf, device, &format!("{p}.attn_output.weight"), q_dim, d)?;

        let k_conv =
            device.vector(gguf.floats(&format!("{p}.attn_k_conv.weight"), &[lc, kv_dim])?)?;
        let v_conv =
            device.vector(gguf.floats(&format!("{p}.attn_v_conv.weight"), &[lc, kv_dim])?)?;
        let (k_conv_proj, v_conv_proj) = if is_global {
            (
                Some(load_matrix(
                    gguf,
                    device,
                    &format!("{p}.attn_k_conv_proj.weight"),
                    d,
                    nkv * lc,
                )?),
                Some(load_matrix(
                    gguf,
                    device,
                    &format!("{p}.attn_v_conv_proj.weight"),
                    d,
                    nkv * lc,
                )?),
            )
        } else {
            (None, None)
        };

        let q_clip = device.vector(gguf.floats(
            &format!("{p}.attn_q_clip.weight"),
            &[config.heads.width, nh],
        )?)?;
        let rel_clip = device
            .vector(gguf.floats(&format!("{p}.attn_rel_clip.weight"), &[config.d_rel, nh])?)?;
        let rel_bias = device
            .vector(gguf.floats(&format!("{p}.attn_rel_bias.weight"), &[config.d_rel, re])?)?;
        let attn_post_conv =
            device.vector(gguf.floats(&format!("{p}.attn_post_conv.weight"), &[lc, d])?)?;

        let ffn_res_query =
            device.vector(gguf.floats(&format!("{p}.ffn_res_query.weight"), &[d])?)?;
        let ffn_norm = device.vector(gguf.floats(&format!("{p}.ffn_norm.weight"), &[d])?)?;
        let ffn_gate_inp = load_matrix(gguf, device, &format!("{p}.ffn_gate_inp.weight"), d, ne)?;
        let exp_probs_b = device.vector(gguf.floats(&format!("{p}.exp_probs_b.bias"), &[ne])?)?;
        let ffn_post_conv =
            device.vector(gguf.floats(&format!("{p}.ffn_post_conv.weight"), &[lc, d])?)?;

        let gu_scale_name = format!("{p}.ffn_gate_up_exps.scale");
        let (gu_scales_host, gu_scales_dev) = if gguf.has_tensor(&gu_scale_name) {
            let v = gguf.floats(&gu_scale_name, &[ne])?;
            let dev = device.vector(v.clone())?;
            (Some(v), Some(dev))
        } else {
            (None, None)
        };
        let dn_scale_name = format!("{p}.ffn_down_exps.scale");
        let (dn_scales_host, dn_scales_dev) = if gguf.has_tensor(&dn_scale_name) {
            let v = gguf.floats(&dn_scale_name, &[ne])?;
            let dev = device.vector(v.clone())?;
            (Some(v), Some(dev))
        } else {
            (None, None)
        };

        let loop_ctrl = if i >= config.loop_spec.start() && i < config.loop_spec.end() {
            let load_sub = |gguf: &mut Gguf, sub: &str| -> Result<LoopCtrlSub<D>> {
                Ok(LoopCtrlSub {
                    down: load_matrix(
                        gguf,
                        device,
                        &format!("{p}.loop_{sub}_ctrl_down.weight"),
                        2 * d,
                        rk,
                    )?,
                    forget: load_matrix(
                        gguf,
                        device,
                        &format!("{p}.loop_{sub}_ctrl_forget.weight"),
                        rk,
                        d,
                    )?,
                    gain: load_matrix(
                        gguf,
                        device,
                        &format!("{p}.loop_{sub}_ctrl_gain.weight"),
                        rk,
                        d,
                    )?,
                })
            };
            Some(LoopCtrl {
                msg_query: device
                    .vector(gguf.floats(&format!("{p}.loop_msg_query.weight"), &[d, 4])?)?,
                q: load_sub(gguf, "q")?,
                k: load_sub(gguf, "k")?,
                v: load_sub(gguf, "v")?,
                ffn: load_sub(gguf, "ffn")?,
            })
        } else {
            None
        };

        layers.push(Layer {
            is_global,
            attn_res_query,
            attn_norms,
            wq,
            wk,
            wv,
            wrel,
            wgate,
            wsink,
            wo,
            k_conv,
            v_conv,
            k_conv_proj,
            v_conv_proj,
            q_clip,
            rel_clip,
            rel_bias,
            attn_post_conv,
            ffn_res_query,
            ffn_norm,
            ffn_gate_inp,
            exp_probs_b,
            gu_scales_host,
            gu_scales_dev,
            dn_scales_host,
            dn_scales_dev,
            ffn_post_conv,
            loop_ctrl,
        });
    }
    Ok(layers)
}

impl Network<Cpu> {
    pub(crate) fn load_cpu(mut gguf: Gguf, vocab: usize, device: Cpu) -> Result<Self> {
        let config = Config::read(&gguf, vocab)?;
        let d = config.width;
        let ff = config.expert_ffn;
        let ne = config.expert_count;

        let embedding = load_vocab_matrix(
            &mut gguf,
            &device,
            "token_embd.weight",
            d,
            config.vocab_padded,
            config.vocab,
        )?;
        let embedding_norm = device.vector(gguf.floats("token_embd_norm.weight", &[d])?)?;
        let output_res_query = device.vector(gguf.floats("output_res_query.weight", &[d])?)?;
        let output_norm = device.vector(gguf.floats("output_norm.weight", &[d])?)?;
        let output = load_vocab_matrix(
            &mut gguf,
            &device,
            "output.weight",
            d,
            config.vocab_padded,
            config.vocab,
        )?;
        let layers = load_dense_layers(&mut gguf, &device, &config)?;

        let mut cpu_experts = Vec::with_capacity(config.physical_layers);
        for i in 0..config.physical_layers {
            let gu_lazy =
                gguf.take_lazy_experts(&format!("blk.{i}.ffn_gate_up_exps.weight"), d, 2 * ff, ne)?;
            let dn_lazy =
                gguf.take_lazy_experts(&format!("blk.{i}.ffn_down_exps.weight"), ff, d, ne)?;
            let (g_lazy, u_lazy) = gu_lazy.split_half_experts()?;
            let mut gate = Vec::with_capacity(ne);
            let mut up = Vec::with_capacity(ne);
            let mut down = Vec::with_capacity(ne);
            for e in 0..ne {
                let mut gb = vec![0u8; g_lazy.expert_bytes()];
                let mut ub = vec![0u8; u_lazy.expert_bytes()];
                let mut db = vec![0u8; dn_lazy.expert_bytes()];
                g_lazy.read_expert_bytes(e, &mut gb)?;
                u_lazy.read_expert_bytes(e, &mut ub)?;
                dn_lazy.read_expert_bytes(e, &mut db)?;
                gate.push(device.matrix(g_lazy.kind(), d, ff, gb)?);
                up.push(device.matrix(u_lazy.kind(), d, ff, ub)?);
                down.push(device.matrix(dn_lazy.kind(), ff, d, db)?);
            }
            cpu_experts.push(CpuExperts { gate, up, down });
        }
        gguf.finish()?;

        Ok(Self {
            device,
            config,
            embedding,
            embedding_norm,
            layers,
            output_res_query,
            output_norm,
            output,
            experts: ExpertStore::Cpu(cpu_experts),
            #[cfg(feature = "cuda")]
            options: crate::LoadOptions::default(),
            #[cfg(feature = "cuda")]
            shared_pool: Mutex::new(None),
            #[cfg(feature = "cuda")]
            batch_aux: Mutex::new(None),
            #[cfg(feature = "cuda")]
            scratch_pool: Mutex::new(None),
            #[cfg(feature = "cuda")]
            gpu_moe_bytes: 0,
            #[cfg(feature = "cuda")]
            host_moe_bytes: 0,
            #[cfg(feature = "cuda")]
            graph_budget: Arc::new(Mutex::new(super::cuda_graph::GraphBudget::default())),
        })
    }
}
