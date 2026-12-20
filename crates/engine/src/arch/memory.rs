//! Translate the verified architecture shapes into reservation sizes.
use super::Network;
use crate::{Result, WorkspaceMemory};
impl Network {
    pub(crate) fn session_memory(&self, context: usize, vocab: usize) -> Result<WorkspaceMemory> {
        Ok(match self {
            Network::Cpu(net) => net.session_memory(context, false),
            Network::Qwen4Cpu(net) => qwen4_session_memory(
                net.config(),
                vocab,
                context,
                false,
                net.kv_precision(),
                net.kv_tier(),
            ),
            Network::NanbeigeCpu(net) => nanbeige_session_memory(
                net.config(),
                vocab,
                context,
                false,
                crate::KvPrecision::F32,
            ),
            Network::InklingCpu(net) => inkling_session_memory(net.config(), vocab, context, None),
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => net.session_memory(context, true),
            #[cfg(feature = "cuda")]
            Network::Qwen4Cuda(net) => qwen4_session_memory(
                net.config(),
                vocab,
                context,
                true,
                net.kv_precision(),
                net.kv_tier(),
            ),
            #[cfg(feature = "cuda")]
            Network::NanbeigeCuda(net) => nanbeige_session_memory(
                net.config(),
                vocab,
                context,
                true,
                net.effective_kv_precision(context)?,
            ),
            #[cfg(feature = "cuda")]
            Network::InklingCuda(net) => inkling_session_memory(
                net.config(),
                vocab,
                context,
                Some(net.config().cuda_lane_bytes(
                    context,
                    net.device.is_balanced(),
                    net.effective_kv_precision(context)?,
                )),
            ),
        })
    }

    pub(crate) fn shared_memory(&self, context: usize, batch: usize) -> WorkspaceMemory {
        match self {
            Network::Cpu(net) => net.shared_memory(context, batch, false),
            Network::Qwen4Cpu(_) | Network::NanbeigeCpu(_) | Network::InklingCpu(_) => {
                WorkspaceMemory::default()
            }
            #[cfg(feature = "cuda")]
            Network::Cuda(net) => net.shared_memory(context, batch, true),
            #[cfg(feature = "cuda")]
            Network::Qwen4Cuda(_) | Network::NanbeigeCuda(_) | Network::InklingCuda(_) => {
                WorkspaceMemory::default()
            }
        }
    }
}
fn qwen4_session_memory(
    cfg: &crate::arch::qwen4::Config,
    vocab: usize,
    context: usize,
    cuda: bool,
    kv_precision: crate::runtime::kv::KvPrecision,
    kv_tier: crate::runtime::kv::SparseKvTier,
) -> WorkspaceMemory {
    use crate::runtime::kv::SparseKvTier;
    let full_layers = cfg
        .layers
        .iter()
        .filter(|k| matches!(k, crate::arch::qwen4::LayerKind::FullSparseGqa { .. }))
        .count();
    let linear_layers = cfg.main_layers.saturating_sub(full_layers);
    let main_kv = full_layers
        .saturating_mul(context)
        .saturating_mul(kv_precision.bytes_per_token(cfg.heads.kv_width()));
    let idx_elem = if cuda && kv_precision != crate::runtime::kv::KvPrecision::F32 {
        2_usize
    } else {
        4_usize
    };
    let idx_bytes = full_layers
        .saturating_mul(context / cfg.indexer.compress_ratio)
        .saturating_mul(cfg.indexer.head_dim)
        .saturating_mul(idx_elem);
    let delta_bytes = linear_layers
        .saturating_mul(
            cfg.ssm_qkv_dim() * cfg.ssm_conv_kernel.saturating_sub(1)
                + cfg.ssm_num_v_heads * cfg.ssm_key_head_dim * cfg.ssm_value_head_dim,
        )
        .saturating_mul(4);
    let scratch_bytes = (32_usize * (10 * cfg.stream_width() + 2 * cfg.width) + vocab) * 4;
    let host_logits = vocab.saturating_mul(4);
    if cuda {
        let (kv_dev, kv_host) = match kv_tier {
            SparseKvTier::Vram => (main_kv, 0),
            SparseKvTier::PinnedHost => (96 << 20, main_kv),
            SparseKvTier::SsdBacked => (96 << 20, 0),
        };
        WorkspaceMemory {
            host: host_logits.saturating_add(kv_host),
            device: kv_dev
                .saturating_add(idx_bytes)
                .saturating_add(delta_bytes)
                .saturating_add(scratch_bytes),
        }
    } else {
        WorkspaceMemory {
            host: main_kv
                .saturating_add(idx_bytes)
                .saturating_add(delta_bytes)
                .saturating_add(scratch_bytes)
                .saturating_add(host_logits),
            device: 0,
        }
    }
}

fn nanbeige_session_memory(
    cfg: &crate::arch::nanbeige::Config,
    vocab: usize,
    context: usize,
    cuda: bool,
    prec: crate::KvPrecision,
) -> WorkspaceMemory {
    let kv_bytes = cfg
        .logical_layers()
        .saturating_mul(context)
        .saturating_mul(prec.bytes_per_token(cfg.heads.kv_width()));
    let scratch_floats = 64
        * (2 * cfg.width + 2 * cfg.heads.query_width() + 2 * cfg.heads.kv_width() + 2 * cfg.hidden)
        + vocab;
    let scratch_bytes = scratch_floats.saturating_mul(4);
    let host_logits = vocab.saturating_mul(4);
    if cuda {
        WorkspaceMemory {
            host: host_logits,
            device: kv_bytes.saturating_add(scratch_bytes),
        }
    } else {
        WorkspaceMemory {
            host: kv_bytes
                .saturating_add(scratch_bytes)
                .saturating_add(host_logits),
            device: 0,
        }
    }
}

fn inkling_session_memory(
    cfg: &crate::arch::inkling::Config,
    vocab: usize,
    context: usize,
    device_kv: Option<usize>,
) -> WorkspaceMemory {
    let kvw = cfg.heads.kv_width();
    let kv_bytes = device_kv.unwrap_or_else(|| {
        let (_, n_glob, n_win) = cfg.logical_kv_map();
        (n_glob * context + n_win * cfg.window)
            .saturating_mul(crate::KvPrecision::F32.bytes_per_token(kvw))
    });
    let conv_bytes = cfg
        .logical_layers()
        .saturating_mul((cfg.l_cache - 1) * (2 * kvw + 2 * cfg.width) * 4);
    let scratch_bytes = (128 * (cfg.width * 12 + cfg.heads.query_width() * 3) + vocab) * 4;
    let host_logits = vocab.saturating_mul(4);
    if device_kv.is_some() {
        WorkspaceMemory {
            host: host_logits,
            device: kv_bytes
                .saturating_add(conv_bytes)
                .saturating_add(scratch_bytes),
        }
    } else {
        WorkspaceMemory {
            host: kv_bytes
                .saturating_add(conv_bytes)
                .saturating_add(scratch_bytes)
                .saturating_add(host_logits),
            device: 0,
        }
    }
}
