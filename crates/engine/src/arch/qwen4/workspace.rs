//! Per-session state and tile scratch buffers for Qwen4 (`qwen4exp`).

use super::{
    config::{Config, LayerKind},
    graph::Qwen4Graphs,
    mtp::MtpWorkspace,
    ops::Qwen4Ops,
    ple::PleTokenHistory,
    weights::Network,
};
use crate::{Error, Result};

pub(super) enum LayerState<D: Qwen4Ops> {
    DeltaNet(D::DeltaState),
    FullSparseGqa(D::SparseAttnState),
}

pub(super) struct Scratch<D: Qwen4Ops> {
    pub(super) cap: usize,
    pub(super) ids: D::Ids,
    pub(super) rotations: D::Rotations,
    pub(super) sparse_scratch: D::SparseScratch,
    pub(super) embed: D::Buffer,        // [cap, width]
    pub(super) hyper: D::Buffer,        // [cap, stream_width]
    pub(super) hyper_normed: D::Buffer, // [cap, stream_width]
    pub(super) hc_proj: D::Buffer,      // [cap, low_rank + hc_count]
    pub(super) hc_low: D::Buffer,       // [cap, low_rank]
    pub(super) hc_inject: D::Buffer,    // [cap, hc_count]
    pub(super) hc_up: D::Buffer,        // [cap, stream_width]
    pub(super) mixed: D::Buffer,        // [cap, width]
    pub(super) branch: D::Buffer,       // [cap, width]
    // DeltaNet buffers
    pub(super) qkv_gate: D::Buffer,     // [cap, ssm_qkv_gate_dim]
    pub(super) beta_alpha: D::Buffer,   // [cap, 2 * num_v_heads]
    pub(super) conv_scratch: D::Buffer, // [cap, ssm_qkv_dim]
    pub(super) delta_out: D::Buffer,    // [cap, ssm_value_dim]
    // Full GQA + Sparse Indexer buffers
    pub(super) q_and_gate: D::Buffer,   // [cap, 2 * query_width]
    pub(super) q_scratch: D::Buffer,    // [cap, query_width]
    pub(super) gate_scratch: D::Buffer, // [cap, query_width]
    pub(super) k_in: D::Buffer,         // [cap, kv_width]
    pub(super) k_scratch: D::Buffer,    // [cap, kv_width]
    pub(super) v_in: D::Buffer,         // [cap, kv_width]
    pub(super) attn_out: D::Buffer,     // [cap, query_width]
    pub(super) idx_q: D::Buffer,        // [cap, idx_heads * idx_dim]
    pub(super) idx_k: D::Buffer,        // [cap, idx_dim]
    // PLE buffers (when enabled)
    pub(super) ple_emb: D::Buffer,   // [cap, width]
    pub(super) ple_key: D::Buffer,   // [cap, stream_width]
    pub(super) ple_val: D::Buffer,   // [cap, width]
    pub(super) ple_gated: D::Buffer, // [cap, stream_width]
    pub(super) ple_out: D::Buffer,   // [cap, stream_width]
    // MoE + shared expert buffers
    pub(super) router: D::Buffer, // [cap, expert_count]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) moe_gates: D::Buffer, // [cap * top_k, expert_ffn]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) moe_up: D::Buffer, // [cap * top_k, expert_ffn]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) moe_proj: D::Buffer, // [cap * top_k, width]
    pub(super) sh_scalar: D::Buffer, // [cap, 1]
    pub(super) sh_gate: D::Buffer, // [cap, shared_ffn]
    pub(super) sh_up: D::Buffer,  // [cap, shared_ffn]
    pub(super) sh_out: D::Buffer, // [cap, width]
}

impl<D: Qwen4Ops> Scratch<D> {
    pub(super) fn allocate(d: &D, cfg: &Config, cap: usize) -> Result<Self> {
        let w = cfg.width;
        let sw = cfg.stream_width();
        let routes = cap * cfg.expert_used_count;
        Ok(Self {
            cap,
            ids: d.ids(cap)?,
            rotations: d.rotation_buffer(cap * (cfg.rotary_dim / 2))?,
            sparse_scratch: d.alloc_sparse_scratch(cfg.indexer, cap)?,
            embed: d.scratch(cap * w)?,
            hyper: d.scratch(cap * sw)?,
            hyper_normed: d.scratch(cap * sw)?,
            hc_proj: d.scratch(cap * (cfg.hc_low_rank + cfg.hc_count))?,
            hc_low: d.scratch(cap * cfg.hc_low_rank)?,
            hc_inject: d.scratch(cap * cfg.hc_count)?,
            hc_up: d.scratch(cap * sw)?,
            mixed: d.scratch(cap * w)?,
            branch: d.scratch(cap * w)?,
            qkv_gate: d.scratch(cap * cfg.ssm_qkv_gate_dim())?,
            beta_alpha: d.scratch(cap * 2 * cfg.ssm_num_v_heads)?,
            conv_scratch: d.scratch(cap * cfg.ssm_qkv_dim())?,
            delta_out: d.scratch(cap * cfg.ssm_value_dim())?,
            q_and_gate: d.scratch(cap * 2 * cfg.heads.query_width())?,
            q_scratch: d.scratch(cap * cfg.heads.query_width())?,
            gate_scratch: d.scratch(cap * cfg.heads.query_width())?,
            k_in: d.scratch(cap * cfg.heads.kv_width())?,
            k_scratch: d.scratch(cap * cfg.heads.kv_width())?,
            v_in: d.scratch(cap * cfg.heads.kv_width())?,
            attn_out: d.scratch(cap * cfg.heads.query_width())?,
            idx_q: d.scratch(cap * cfg.indexer.num_q_heads * cfg.indexer.head_dim)?,
            idx_k: d.scratch(cap * cfg.indexer.head_dim)?,
            ple_emb: d.scratch(cap * w)?,
            ple_key: d.scratch(cap * sw)?,
            ple_val: d.scratch(cap * w)?,
            ple_gated: d.scratch(cap * sw)?,
            ple_out: d.scratch(cap * sw)?,
            router: d.scratch(cap * cfg.expert_count)?,
            moe_gates: d.scratch(routes * cfg.expert_ffn)?,
            moe_up: d.scratch(routes * cfg.expert_ffn)?,
            moe_proj: d.scratch(routes * w)?,
            sh_scalar: d.scratch(cap)?,
            sh_gate: d.scratch(cap * cfg.shared_ffn)?,
            sh_up: d.scratch(cap * cfg.shared_ffn)?,
            sh_out: d.scratch(cap * w)?,
        })
    }
}

pub(crate) struct Workspace<D: Qwen4Ops> {
    pub(super) context: usize,
    pub(super) states: Vec<LayerState<D>>,
    pub(super) ple_conv_states: Vec<Option<D::DilatedState>>,
    pub(super) ple_history: Option<PleTokenHistory>,
    pub(super) mtp: Option<MtpWorkspace<D>>,
    pub(super) graphs: Qwen4Graphs<D>,
    pub(super) scratch: Scratch<D>,
    pub(super) logits: D::Logits,
}

impl<D: Qwen4Ops> Workspace<D> {
    pub(crate) fn tile_capacity(&self) -> usize {
        self.scratch.cap
    }

    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub(crate) fn draft_counts(&self) -> Option<(usize, usize)> {
        self.mtp
            .as_ref()
            .map(|m| (m.progress.total.proposed, m.progress.total.accepted))
    }
}

impl<D: Qwen4Ops + 'static> Network<D>
where
    D::Buffer: 'static,
{
    pub(crate) fn workspace(&self, context: usize) -> Result<Box<Workspace<D>>> {
        if !(1..=self.config.context_limit).contains(&context) {
            return Err(Error::invalid("Qwen4 context exceeds limit"));
        }
        let has_mtp = self.mtp.is_some() && self.mtp_draft_depth > 0;
        let base_tile = self.device.tile_size(context).capacity;
        let tile = crate::execution::workspace::stable_tile_capacity(
            context,
            base_tile,
            self.device.supports_cuda_graphs(),
            256,
            super::PREFILL_TILE,
            if has_mtp { 3 } else { 1 },
            64,
        );
        let _guard = self.device.enter()?;
        #[cfg(feature = "cuda")]
        if let Some(cuda) = (&self.device as &dyn std::any::Any).downcast_ref::<crate::cuda::Cuda>()
        {
            self.cuda_meta.admission.verify_workspace_pre(
                cuda,
                &self.config,
                context,
                tile,
                self.kv_precision,
                self.kv_tier,
                has_mtp,
            )?;
        }
        let mut states = Vec::with_capacity(self.config.main_layers);
        for &kind in &self.config.layers {
            let state = match kind {
                LayerKind::DeltaNet => LayerState::DeltaNet(self.device.delta_state_f32(
                    self.config.ssm_qkv_dim(),
                    self.config.ssm_conv_kernel,
                    self.config.ssm_num_v_heads,
                    self.config.ssm_key_head_dim,
                    self.config.ssm_value_head_dim,
                )?),
                LayerKind::FullSparseGqa { .. } => {
                    LayerState::FullSparseGqa(self.device.alloc_sparse_attn_state(
                        self.config.heads,
                        context,
                        self.kv_precision,
                        self.kv_tier,
                        self.config.indexer,
                    )?)
                }
            };
            states.push(state);
        }

        let mut ple_conv_states = Vec::with_capacity(self.config.main_layers);
        for idx in 0..self.config.main_layers {
            let st = if self.layers[idx].ple.is_some() {
                let pcfg = self.config.ple.as_ref().expect("ple config");
                Some(self.device.alloc_dilated_state(
                    self.config.stream_width(),
                    pcfg.conv_kernel,
                    pcfg.conv_dilation,
                )?)
            } else {
                None
            };
            ple_conv_states.push(st);
        }

        let ple_history = self
            .config
            .ple
            .as_ref()
            .map(|p| PleTokenHistory::new(p.eos_token_id));
        let scratch = Scratch::allocate(&self.device, &self.config, tile)?;
        let logits = self.device.logits_buffer(self.config.vocab)?;
        let mtp = if has_mtp {
            Some(MtpWorkspace::allocate(
                &self.device,
                &self.config,
                context,
                tile,
                self.kv_precision,
                self.kv_tier,
            )?)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        if let Some(cuda) = (&self.device as &dyn std::any::Any).downcast_ref::<crate::cuda::Cuda>()
        {
            self.cuda_meta
                .admission
                .verify_workspace_post(cuda, &self.config, tile)?;
        }
        let full_gpu_mask: Vec<bool> = (0..self.config.main_layers)
            .map(|idx| self.is_layer_full_gpu_fast(idx))
            .collect();
        let graphs = Qwen4Graphs::new(&self.config.layers, &full_gpu_mask);
        Ok(Box::new(Workspace {
            context,
            states,
            ple_conv_states,
            ple_history,
            mtp,
            graphs,
            scratch,
            logits,
        }))
    }

    #[allow(dead_code)] // Wired into session pooling/reset in Commit C7.
    pub(crate) fn reset_workspace(&self, work: &mut Workspace<D>) -> Result<()> {
        let _guard = self.device.enter()?;
        for state in &mut work.states {
            match state {
                LayerState::DeltaNet(st) => self.device.reset_delta_state(st)?,
                LayerState::FullSparseGqa(st) => self.device.reset_sparse_attn_state(st)?,
            }
        }
        for st in work.ple_conv_states.iter_mut().flatten() {
            self.device.reset_dilated_state(st)?;
        }
        if let Some(ref mut hist) = work.ple_history {
            hist.reset();
        }
        Ok(())
    }
}
