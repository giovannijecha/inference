//! Qwen4 (`qwen4exp`) weight structures and shared/CPU GGUF loading.

#[cfg(feature = "cuda")]
use std::sync::Mutex;

use super::{
    config::{Config, LayerKind},
    mtp::MtpWeights,
    ops::Qwen4Ops,
    ple::PleTable,
};
use crate::{
    Result,
    cpu::{Cpu, Matrix as CpuMatrix},
    format::gguf::Gguf,
    ops::{Ops, WeightType},
    runtime::kv::{KvPrecision, SparseKvTier},
};

#[cfg(feature = "cuda")]
use crate::cuda::moe::cache::DisjointExpertCache;

pub(super) struct HcWeights<D: Ops> {
    pub(super) norm: D::Vector,
    pub(super) down_inject: D::Matrix,
    pub(super) up: D::Matrix,
}

pub(super) struct DeltaWeights<D: Ops> {
    pub(super) qkv_gate: D::Matrix,
    pub(super) beta_alpha: D::Matrix,
    pub(super) conv1d: D::Vector,
    pub(super) ssm_a: D::Vector,
    pub(super) dt_bias: D::Vector,
    pub(super) norm: D::Vector,
    pub(super) out: D::Matrix,
}

pub(super) struct FullAttnWeights<D: Ops> {
    pub(super) q: D::Matrix,
    pub(super) k: D::Matrix,
    pub(super) v: D::Matrix,
    pub(super) q_norm: D::Vector,
    pub(super) k_norm: D::Vector,
    pub(super) output: D::Matrix,
    pub(super) idx_q_proj: D::Matrix,
    pub(super) idx_k_proj: D::Matrix,
    pub(super) idx_q_norm: D::Vector,
    pub(super) idx_k_norm: D::Vector,
}

pub(super) enum MixerWeights<D: Ops> {
    DeltaNet(DeltaWeights<D>),
    FullSparseGqa(FullAttnWeights<D>),
}

pub(super) struct PleLayerWeights<D: Ops> {
    pub(super) key: D::Matrix,
    pub(super) value: D::Matrix,
    pub(super) norm_key: D::Vector,
    pub(super) norm_query: D::Vector,
    pub(super) norm_conv: D::Vector,
    pub(super) conv1d: D::Vector,
}

pub(super) struct SharedExpertWeights<D: Ops> {
    pub(super) gate_inp: D::Matrix,
    pub(super) gate: D::Matrix,
    pub(super) up: D::Matrix,
    pub(super) down: D::Matrix,
}

pub(super) struct Layer<D: Ops> {
    pub(super) hc_attn: HcWeights<D>,
    pub(super) mixer: MixerWeights<D>,
    pub(super) ple: Option<PleLayerWeights<D>>,
    pub(super) hc_ffn: HcWeights<D>,
    pub(super) router: D::Matrix,
    pub(super) shared: SharedExpertWeights<D>,
}

pub(super) struct CpuLayerExperts {
    pub(super) gate: Vec<CpuMatrix>,
    pub(super) up: Vec<CpuMatrix>,
    pub(super) down: Vec<CpuMatrix>,
}

#[cfg(feature = "cuda")]
pub(super) struct CudaMoeInner {
    pub(super) cache: DisjointExpertCache,
}

pub(super) enum ExpertStore {
    Cpu(Vec<CpuLayerExperts>),
    #[cfg(feature = "cuda")]
    Cuda(Box<Mutex<CudaMoeInner>>),
}

pub(crate) struct Network<D: Qwen4Ops> {
    pub(super) device: D,
    pub(super) config: Config,
    pub(super) kv_precision: KvPrecision,
    pub(super) kv_tier: SparseKvTier,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) placement_summary: Option<String>,
    #[cfg(feature = "cuda")]
    pub(super) cuda_meta: super::admission::CudaMeta,
    pub(super) rotary_freqs: D::Vector,
    pub(super) embedding: D::Matrix,
    pub(super) ple_table: Option<PleTable>,
    pub(super) layers: Vec<Layer<D>>,
    pub(super) mtp: Option<MtpWeights<D>>,
    pub(super) mtp_draft_depth: usize,
    pub(super) experts: ExpertStore,
    pub(super) output_hc_norm: D::Vector,
    pub(super) output_hc_down: D::Matrix,
    pub(super) output_hc_up: D::Matrix,
    pub(super) output: D::Matrix,
}

pub(super) fn load_matrix<D: Ops>(
    gguf: &mut Gguf,
    device: &D,
    name: &str,
    columns: usize,
    rows: usize,
) -> Result<D::Matrix> {
    let tensor = gguf.take_matrix(name, columns, rows)?;
    let kind = tensor.kind();
    gguf.with_matrix_slice(&tensor, |bytes| {
        if matches!(kind, WeightType::F32 | WeightType::Q8_0) {
            kind.validate(bytes)?;
        }
        device.matrix_slice(kind, columns, rows, bytes)
    })
}

fn load_scalar_gate<D: Ops>(
    gguf: &mut Gguf,
    device: &D,
    name: &str,
    width: usize,
) -> Result<D::Matrix> {
    let vals = gguf.floats(name, &[width])?;
    let mut bytes = Vec::with_capacity(width * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    device.matrix_slice(WeightType::F32, width, 1, &bytes)
}

pub(super) fn load_one_layer<D: Qwen4Ops>(
    gguf: &mut Gguf,
    device: &D,
    config: &Config,
    idx: usize,
    kind: LayerKind,
    has_ple: bool,
) -> Result<Layer<D>> {
    let w = config.width;
    let sw = config.stream_width();
    let lr = config.hc_low_rank;
    let inj_rows = lr + config.hc_count;
    let n = |s: &str| format!("blk.{idx}.{s}");
    let hc_attn = HcWeights {
        norm: device.vector(gguf.floats(&n("hc_attn_norm.weight"), &[sw])?)?,
        down_inject: load_matrix(gguf, device, &n("hc_attn_down_inject.weight"), sw, inj_rows)?,
        up: load_matrix(gguf, device, &n("hc_attn_up.weight"), lr, sw)?,
    };

    let mixer = match kind {
        LayerKind::DeltaNet => MixerWeights::DeltaNet(DeltaWeights {
            qkv_gate: load_matrix(
                gguf,
                device,
                &n("attn_qkv_gate.weight"),
                w,
                config.ssm_qkv_gate_dim(),
            )?,
            beta_alpha: load_matrix(
                gguf,
                device,
                &n("ssm_beta_alpha.weight"),
                w,
                2 * config.ssm_num_v_heads,
            )?,
            conv1d: device.vector(gguf.floats_or_f16(
                &n("ssm_conv1d.weight"),
                &[config.ssm_conv_kernel, config.ssm_qkv_dim()],
            )?)?,
            ssm_a: device.vector(gguf.floats(&n("ssm_a"), &[config.ssm_num_v_heads])?)?,
            dt_bias: device.vector(gguf.floats(&n("ssm_dt.bias"), &[config.ssm_num_v_heads])?)?,
            norm: device
                .vector(gguf.floats(&n("ssm_norm.weight"), &[config.ssm_value_head_dim])?)?,
            out: load_matrix(
                gguf,
                device,
                &n("ssm_out.weight"),
                config.ssm_value_dim(),
                w,
            )?,
        }),
        LayerKind::FullSparseGqa { .. } => MixerWeights::FullSparseGqa(FullAttnWeights {
            q: load_matrix(
                gguf,
                device,
                &n("attn_q.weight"),
                w,
                2 * config.heads.query_width(),
            )?,
            k: load_matrix(
                gguf,
                device,
                &n("attn_k.weight"),
                w,
                config.heads.kv_width(),
            )?,
            v: load_matrix(
                gguf,
                device,
                &n("attn_v.weight"),
                w,
                config.heads.kv_width(),
            )?,
            q_norm: device.vector(gguf.floats(&n("attn_q_norm.weight"), &[config.heads.width])?)?,
            k_norm: device.vector(gguf.floats(&n("attn_k_norm.weight"), &[config.heads.width])?)?,
            output: load_matrix(
                gguf,
                device,
                &n("attn_output.weight"),
                config.heads.query_width(),
                w,
            )?,
            idx_q_proj: load_matrix(
                gguf,
                device,
                &n("indexer.q_proj.weight"),
                w,
                config.indexer.num_q_heads * config.indexer.head_dim,
            )?,
            idx_k_proj: load_matrix(
                gguf,
                device,
                &n("indexer.k_proj.weight"),
                w,
                config.indexer.head_dim,
            )?,
            idx_q_norm: device
                .vector(gguf.floats(&n("indexer.q_norm.weight"), &[config.indexer.head_dim])?)?,
            idx_k_norm: device
                .vector(gguf.floats(&n("indexer.k_norm.weight"), &[config.indexer.head_dim])?)?,
        }),
    };

    let ple = if has_ple {
        let ple_cfg = config.ple.as_ref().expect("ple config present");
        Some(PleLayerWeights {
            key: load_matrix(
                gguf,
                device,
                &n("ple_key.weight"),
                ple_cfg.embed_width(),
                sw,
            )?,
            value: load_matrix(
                gguf,
                device,
                &n("ple_value.weight"),
                ple_cfg.embed_width(),
                w,
            )?,
            norm_key: device.vector(gguf.floats(&n("ple_norm_key.weight"), &[sw])?)?,
            norm_query: device.vector(gguf.floats(&n("ple_norm_query.weight"), &[sw])?)?,
            norm_conv: device.vector(gguf.floats(&n("ple_norm_conv.weight"), &[sw])?)?,
            conv1d: device
                .vector(gguf.floats_or_f16(&n("ple_conv1d.weight"), &[ple_cfg.conv_kernel, sw])?)?,
        })
    } else {
        None
    };

    let hc_ffn = HcWeights {
        norm: device.vector(gguf.floats(&n("hc_ffn_norm.weight"), &[sw])?)?,
        down_inject: load_matrix(gguf, device, &n("hc_ffn_down_inject.weight"), sw, inj_rows)?,
        up: load_matrix(gguf, device, &n("hc_ffn_up.weight"), lr, sw)?,
    };

    let router = load_matrix(
        gguf,
        device,
        &n("ffn_gate_inp.weight"),
        w,
        config.expert_count,
    )?;
    let shared = SharedExpertWeights {
        gate_inp: load_scalar_gate(gguf, device, &n("ffn_gate_inp_shexp.weight"), w)?,
        gate: load_matrix(
            gguf,
            device,
            &n("ffn_gate_shexp.weight"),
            w,
            config.shared_ffn,
        )?,
        up: load_matrix(
            gguf,
            device,
            &n("ffn_up_shexp.weight"),
            w,
            config.shared_ffn,
        )?,
        down: load_matrix(
            gguf,
            device,
            &n("ffn_down_shexp.weight"),
            config.shared_ffn,
            w,
        )?,
    };

    Ok(Layer {
        hc_attn,
        mixer,
        ple,
        hc_ffn,
        router,
        shared,
    })
}

pub(super) fn load_shared_layers<D: Qwen4Ops>(
    gguf: &mut Gguf,
    device: &D,
    config: &Config,
) -> Result<Vec<Layer<D>>> {
    let ple_layers = config
        .ple
        .as_ref()
        .map(|p| p.layers.as_slice())
        .unwrap_or(&[]);
    let mut layers = Vec::with_capacity(config.main_layers);
    for idx in 0..config.main_layers {
        layers.push(load_one_layer(
            gguf,
            device,
            config,
            idx,
            config.layers[idx],
            ple_layers.contains(&idx),
        )?);
    }
    Ok(layers)
}

pub(super) fn load_ple_table(gguf: &mut Gguf, config: &Config) -> Result<Option<PleTable>> {
    let Some(ple_cfg) = config.ple.clone() else {
        return Ok(None);
    };
    let rows = match gguf.tensor_shape("per_layer_token_embd.weight") {
        Some([cols, rows]) if *cols == ple_cfg.head_dim && *rows >= ple_cfg.total_rows() => *rows,
        _ => ple_cfg.total_rows(),
    };
    let lazy = gguf.take_lazy_matrix("per_layer_token_embd.weight", ple_cfg.head_dim, rows)?;
    Ok(Some(PleTable::from_lazy(ple_cfg, lazy)?))
}

impl Network<Cpu> {
    pub(crate) fn load_cpu(mut gguf: Gguf, vocab: usize, device: Cpu) -> Result<Self> {
        let config = Config::read(&gguf, vocab)?;
        let ple_table = load_ple_table(&mut gguf, &config)?;
        let embedding = load_matrix(&mut gguf, &device, "token_embd.weight", config.width, vocab)?;
        let sw = config.stream_width();
        let output_hc_norm = device.vector(gguf.floats("output_hc_norm.weight", &[sw])?)?;
        let output_hc_down = load_matrix(
            &mut gguf,
            &device,
            "output_hc_down.weight",
            sw,
            config.hc_low_rank,
        )?;
        let output_hc_up = load_matrix(
            &mut gguf,
            &device,
            "output_hc_up.weight",
            config.hc_low_rank,
            sw,
        )?;
        let output = load_matrix(&mut gguf, &device, "output.weight", config.width, vocab)?;
        let layers = load_shared_layers(&mut gguf, &device, &config)?;
        let mtp = if config.nextn_layers >= 1 {
            Some(MtpWeights::load(&mut gguf, &device, &config)?)
        } else {
            None
        };
        let expert_layers = config.main_layers + usize::from(mtp.is_some());

        let mut cpu_experts = Vec::with_capacity(expert_layers);
        for idx in 0..expert_layers {
            let load_exp = |gguf: &mut Gguf,
                            suffix: &str,
                            cols: usize,
                            rows: usize|
             -> Result<Vec<CpuMatrix>> {
                let t = gguf.take_experts(
                    &format!("blk.{idx}.{suffix}"),
                    cols,
                    rows,
                    config.expert_count,
                )?;
                let kind = t.kind();
                let mut mats = Vec::with_capacity(config.expert_count);
                gguf.for_each_expert_slice(&t, |bytes| {
                    mats.push(device.matrix_slice(kind, cols, rows, bytes)?);
                    Ok(())
                })?;
                Ok(mats)
            };
            let gate = load_exp(
                &mut gguf,
                "ffn_gate_exps.weight",
                config.width,
                config.expert_ffn,
            )?;
            let up = load_exp(
                &mut gguf,
                "ffn_up_exps.weight",
                config.width,
                config.expert_ffn,
            )?;
            let down = load_exp(
                &mut gguf,
                "ffn_down_exps.weight",
                config.expert_ffn,
                config.width,
            )?;
            cpu_experts.push(CpuLayerExperts { gate, up, down });
        }
        for n in 1..config.nextn_layers {
            gguf.discard_prefix(&format!("blk.{}.", config.main_layers + n));
        }
        gguf.finish()?;
        let rotary_freqs = device.rotary_frequencies(config.rotary_freqs.clone())?;
        // Native MTP stays opt-in (default 0) until it beats no-MTP by >= 1.3x.
        let mtp_draft_depth = 0;
        Ok(Self {
            device,
            config,
            kv_precision: KvPrecision::F32,
            kv_tier: SparseKvTier::Vram,
            placement_summary: None,
            #[cfg(feature = "cuda")]
            cuda_meta: super::admission::CudaMeta::empty(),
            rotary_freqs,
            embedding,
            ple_table,
            layers,
            mtp,
            mtp_draft_depth,
            experts: ExpertStore::Cpu(cpu_experts),
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            output,
        })
    }
}

impl<D: Qwen4Ops> Network<D> {
    #[cfg(feature = "cuda")]
    pub(crate) fn device(&self) -> &D {
        &self.device
    }

    pub(crate) fn config(&self) -> &Config {
        &self.config
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.config.context_limit
    }

    pub(crate) fn kv_precision(&self) -> KvPrecision {
        self.kv_precision
    }

    pub(crate) fn kv_tier(&self) -> SparseKvTier {
        self.kv_tier
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn placement_summary(&self) -> Option<&str> {
        self.placement_summary.as_deref()
    }

    pub(crate) fn set_mtp_draft_depth(&mut self, depth: usize) {
        self.mtp_draft_depth = if self.mtp.is_some() { depth.min(2) } else { 0 };
    }
}
