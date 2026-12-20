//! Native Qwen4 (`qwen4exp`) `blk.40` Multi-Token Prediction (MTP) weights,
//! workspace, and `K = 1..=2` draft-and-verify loop (greedy + lossless `T > 0`).

use super::{
    config::{Config, LayerKind},
    ops::Qwen4Ops,
    weights::{Layer, Network},
    workspace::Workspace,
};
use crate::{
    Result, Tokenizer,
    runtime::{
        kv::{KvPrecision, SparseKvTier},
        sampling::Sampler,
        speculative::{adaptive::AdaptiveSpeculator, native::Window, progress::Progress},
    },
};

/// Weights for the native `blk.{main_layers}` (`blk.40`) Qwen4 MTP layer.
/// Shares `embedding`, `output` (`lm_head`), and `ExpertStore` (at `expert_layer_idx`)
/// with the trunk network.
pub(super) struct MtpWeights<D: Qwen4Ops> {
    pub(super) enorm: D::Vector,
    pub(super) hnorm: D::Vector,
    pub(super) eh_proj: D::Matrix,
    pub(super) hc_head_norm: D::Vector,
    pub(super) hc_head_down: D::Matrix,
    pub(super) hc_head_up: D::Matrix,
    pub(super) layer: Layer<D>,
    pub(super) expert_layer_idx: usize,
}

/// Per-session MTP KV/indexer state and exact rollback buffers for `K <= 2`.
pub(super) struct MtpWorkspace<D: Qwen4Ops> {
    pub(super) attn_state: D::SparseAttnState,
    pub(super) last_trunk_hyper: D::Buffer,
    pub(super) mtp_hyper: D::Buffer,
    pub(super) verify_hyper: D::Buffer,
    pub(super) tile_hyper: D::Buffer,
    pub(super) prefill_prev: D::Buffer,
    pub(super) e_buf: D::Buffer,
    pub(super) e_norm: D::Buffer,
    pub(super) h_norm: D::Buffer,
    pub(super) eh_in: D::Buffer,
    pub(super) row_ids: D::Ids,
    pub(super) row_rot: D::Rotations,
    pub(super) row_a: D::Buffer,
    pub(super) row_b: D::Buffer,
    pub(super) row_out: D::Buffer,
    pub(super) snap_delta: [Vec<Option<D::DeltaState>>; 2],
    pub(super) snap_ple_conv: [Option<D::DilatedState>; 2],
    pub(super) snap_indexer: [Vec<Option<D::IndexerSnap>>; 2],
    pub(super) snap_idx_k: Vec<Option<D::Buffer>>,
    pub(super) snap_mtp_indexer: D::IndexerSnap,
    pub(super) progress: Progress,
    pub(super) verify_logits: D::Buffer,
    pub(super) verify_selected: D::Ids,
    pub(super) draft_logits: Vec<f32>,
    pub(super) embedding_ns: u64,
}

impl<D: Qwen4Ops> MtpWorkspace<D> {
    pub(super) fn allocate(
        d: &D,
        cfg: &Config,
        context: usize,
        tile_cap: usize,
        kv_precision: KvPrecision,
        kv_tier: SparseKvTier,
    ) -> Result<Self> {
        let w = cfg.width;
        let sw = cfg.stream_width();
        let cap = tile_cap.max(1);
        let alloc_deltas = || -> Result<Vec<Option<D::DeltaState>>> {
            cfg.layers
                .iter()
                .map(|&k| match k {
                    LayerKind::DeltaNet => Ok(Some(d.delta_state_f32(
                        cfg.ssm_qkv_dim(),
                        cfg.ssm_conv_kernel,
                        cfg.ssm_num_v_heads,
                        cfg.ssm_key_head_dim,
                        cfg.ssm_value_head_dim,
                    )?)),
                    LayerKind::FullSparseGqa { .. } => Ok(None),
                })
                .collect()
        };
        let alloc_indexers = || -> Result<Vec<Option<D::IndexerSnap>>> {
            cfg.layers
                .iter()
                .map(|&k| match k {
                    LayerKind::DeltaNet => Ok(None),
                    LayerKind::FullSparseGqa { .. } => Ok(Some(d.alloc_indexer_snap(cfg.indexer)?)),
                })
                .collect()
        };
        let alloc_idx_k = || -> Result<Vec<Option<D::Buffer>>> {
            cfg.layers
                .iter()
                .map(|&k| match k {
                    LayerKind::DeltaNet => Ok(None),
                    LayerKind::FullSparseGqa { .. } => {
                        Ok(Some(d.scratch(3 * cfg.indexer.head_dim.max(1))?))
                    }
                })
                .collect()
        };
        let alloc_ple = || -> Result<Option<D::DilatedState>> {
            match &cfg.ple {
                Some(pcfg) if !pcfg.layers.is_empty() => Ok(Some(d.alloc_dilated_state(
                    sw,
                    pcfg.conv_kernel,
                    pcfg.conv_dilation,
                )?)),
                _ => Ok(None),
            }
        };
        let max_row = cfg
            .ssm_qkv_gate_dim()
            .max(2 * cfg.heads.query_width())
            .max(sw);
        let max_b = cfg.heads.kv_width().max(2 * cfg.ssm_num_v_heads).max(sw);
        Ok(Self {
            attn_state: d.alloc_sparse_attn_state(
                cfg.heads,
                context,
                kv_precision,
                kv_tier,
                cfg.indexer,
            )?,
            last_trunk_hyper: d.scratch(sw)?,
            mtp_hyper: d.scratch(sw)?,
            verify_hyper: d.scratch(3 * sw)?,
            tile_hyper: d.scratch(cap * sw)?,
            prefill_prev: d.scratch(cap * sw)?,
            e_buf: d.scratch(cap * w)?,
            e_norm: d.scratch(cap * w)?,
            h_norm: d.scratch(cap * sw)?,
            eh_in: d.scratch(cap * cfg.hc_count * 2 * w)?,
            row_ids: d.ids(1)?,
            row_rot: d.rotation_buffer(cfg.rotary_dim / 2)?,
            row_a: d.scratch(max_row)?,
            row_b: d.scratch(max_b)?,
            row_out: d.scratch(cfg.ssm_value_dim().max(cfg.heads.query_width()).max(sw))?,
            snap_delta: [alloc_deltas()?, alloc_deltas()?],
            snap_ple_conv: [alloc_ple()?, alloc_ple()?],
            snap_indexer: [alloc_indexers()?, alloc_indexers()?],
            snap_idx_k: alloc_idx_k()?,
            snap_mtp_indexer: d.alloc_indexer_snap(cfg.indexer)?,
            progress: Progress::default(),
            verify_logits: d.scratch(3 * cfg.vocab)?,
            verify_selected: d.ids(12)?,
            draft_logits: vec![0.0_f32; cfg.vocab],
            embedding_ns: 0,
        })
    }
}

impl<D: Qwen4Ops> Drop for MtpWorkspace<D> {
    fn drop(&mut self) {
        if self.progress.total.proposed > 0 && std::env::var_os("INFERENCE_MTP_STATS").is_some() {
            eprintln!(
                "QWEN4_MTP_STATS proposed={} accepted={} ({:.1}%)",
                self.progress.total.proposed,
                self.progress.total.accepted,
                100.0 * self.progress.total.accepted as f64 / self.progress.total.proposed as f64,
            );
            super::mtp_adaptive::report(&self.progress, self.embedding_ns);
        }
    }
}

impl<D: Qwen4Ops + 'static> Network<D>
where
    D::Buffer: 'static,
{
    /// Unified `Session::select` entry point when native Qwen4 `blk.40` MTP is active.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_with_mtp(
        &self,
        tokens: &[u32],
        position: usize,
        work: &mut Workspace<D>,
        host: &mut [f32],
        sampler: &mut Sampler,
        tokenizer: &Tokenizer,
        spec: &mut AdaptiveSpeculator,
    ) -> Result<u32> {
        let Some(mtp) = &self.mtp else {
            return self.select_plain(tokens, position, work, host, sampler);
        };
        if self.mtp_draft_depth == 0 || work.mtp.is_none() {
            return self.select_plain(tokens, position, work, host, sampler);
        }
        let _guard = self.device.enter()?;
        let sw = self.config.stream_width();

        if let Some(ms) = work.mtp.as_mut()
            && let Some(next) = ms.progress.take(tokens)
        {
            return Ok(next);
        }

        let synced_at = work.mtp.as_ref().and_then(|s| s.progress.synced_at());
        if let Some(window) = Window::new(
            tokens,
            position,
            work.context,
            synced_at,
            spec.controller.is_mtp_paused(),
            tokenizer,
        ) {
            let cap = if self.device.tile_size(work.context).partial {
                work.scratch.cap
            } else {
                1
            };
            let mut head = super::mtp_adaptive::Binding::new(self, mtp, position, work);
            let (first, pending) = window
                .limit(self.mtp_draft_depth.min(2), cap)
                .run(&mut head, host, sampler, tokenizer, spec)?;
            work.mtp.as_mut().unwrap().progress.queue(pending);
            return Ok(first);
        }

        // Prefill / non-speculative path: run trunk in tiles and prime MTP in lockstep.
        let tile_cfg = self.device.tile_size(work.context);
        let partial_tiles = tile_cfg.partial;
        let tile = tile_cfg.capacity.clamp(1, work.scratch.cap.max(1));
        for (batch, slice) in
            crate::runtime::execution::tiles(tokens, position, tile, partial_tiles)
        {
            let start = batch.start;
            self.run_step(batch, slice, work)?;
            self.run_mtp_prefill_tile(mtp, slice, start, work)?;
        }
        self.device.copy_row(
            &work.mtp.as_ref().unwrap().last_trunk_hyper,
            0,
            sw,
            &mut work.scratch.hyper,
        )?;
        self.finish_logits(work, 1, host)?;

        self.select_result(work, host, sampler)
    }
}
