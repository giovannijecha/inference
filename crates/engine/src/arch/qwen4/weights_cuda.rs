//! CUDA GGUF loading for Qwen4 (`qwen4exp`) with automatic `PlacementPlanner`,
//! `DisjointExpertCache`, lazy disk-backed PLE, and `Q4_0`/`F32` paged KV.

use std::sync::Mutex;

use super::{
    admission::{CudaAdmission, CudaMeta, plan_qwen4_admission},
    config::Config,
    mtp::MtpWeights,
    weights::{
        CudaMoeInner, ExpertStore, Network, load_matrix, load_ple_table, load_shared_layers,
    },
};
use crate::{
    Result,
    cuda::{
        Cuda,
        moe::cache::{DisjointExpertCache, LayerDiskBacking, LayerExpertSpec},
    },
    format::gguf::Gguf,
    ops::Ops,
    runtime::{
        kv::{KvPrecision, SparseKvTier},
        placement::planner::{PlacementPlan, host_available_memory_bytes},
    },
};

impl Network<Cuda> {
    pub(crate) fn load_cuda(
        mut gguf: Gguf,
        vocab: usize,
        device: Cuda,
        options: crate::LoadOptions,
    ) -> Result<Self> {
        let config = Config::read(&gguf, vocab)?;
        let preferred_kv = match options.kv_precision {
            Some(p) => {
                if !device.is_balanced() && p != KvPrecision::F32 {
                    return Err(crate::Error::unsupported(
                        "strict profile requires f32 KV precision",
                    ));
                }
                p
            }
            None => {
                if device.is_balanced() {
                    KvPrecision::Q4_0
                } else {
                    KvPrecision::F32
                }
            }
        };

        let has_mtp = config.nextn_layers >= 1;
        let (spec_mode, mtp_draft_depth) = super::policy::resolve_cuda_speculation_policy(
            device.is_balanced(),
            has_mtp,
            options.speculation,
            options.mtp_depth,
        )?;
        let mtp_enabled = has_mtp && mtp_draft_depth > 0;
        let expert_layers = config.main_layers + usize::from(has_mtp);

        let guard = device.enter()?;
        let ple_table = load_ple_table(&mut gguf, &config)?;
        device.begin_weights()?;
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
        let mtp = if has_mtp {
            Some(MtpWeights::load(&mut gguf, &device, &config)?)
        } else {
            None
        };
        device.finish_weights()?;

        let mut specs = Vec::with_capacity(expert_layers);
        let mut lazy_layers = Vec::with_capacity(expert_layers);
        for idx in 0..expert_layers {
            let gate = gguf.take_lazy_experts(
                &format!("blk.{idx}.ffn_gate_exps.weight"),
                config.width,
                config.expert_ffn,
                config.expert_count,
            )?;
            let up = gguf.take_lazy_experts(
                &format!("blk.{idx}.ffn_up_exps.weight"),
                config.width,
                config.expert_ffn,
                config.expert_count,
            )?;
            let down = gguf.take_lazy_experts(
                &format!("blk.{idx}.ffn_down_exps.weight"),
                config.expert_ffn,
                config.width,
                config.expert_count,
            )?;
            specs.push(LayerExpertSpec::new(
                config.expert_count,
                config.width,
                config.expert_ffn,
                gate.kind(),
                up.kind(),
                down.kind(),
            )?);
            lazy_layers.push((gate, up, down));
        }
        for n in 1..config.nextn_layers {
            gguf.discard_prefix(&format!("blk.{}.", config.main_layers + n));
        }
        gguf.finish_release_read_cache()?;

        // Enforce explicit allocation caps after dense weights load, then plan
        // unified VRAM/host placement against live free memory.
        device
            .configure_allocation_limits(options.resident_vram_bytes, options.vram_budget_bytes)?;
        let vram = device.memory()?;
        let _hw_profile = device.machine_profile();
        let avail_host = host_available_memory_bytes().unwrap_or(16 << 30);
        let planned = plan_qwen4_admission(
            &config,
            &specs,
            device.is_balanced(),
            preferred_kv,
            mtp_enabled,
            &options,
            vram.free,
            vram.allocated,
            avail_host,
        )?;
        let kv_tier = planned.kv_tier;
        let kv_desc = if kv_tier == SparseKvTier::Vram {
            preferred_kv.name().to_owned()
        } else {
            format!(
                "{} ({} {} MiB, Indexer {} MiB VRAM)",
                preferred_kv.name(),
                kv_tier.name(),
                planned.main_kv_bytes >> 20,
                planned.idx_k_bytes >> 20
            )
        };

        let (kv_precision, gpu_slots, ram_slots, summary) = match planned.plan {
            PlacementPlan::Resident { kv_precision, .. } => (
                kv_precision,
                vec![config.expert_count; expert_layers],
                vec![0_usize; expert_layers],
                format!(
                    "all layers resident, KV {}{}",
                    kv_precision.name(),
                    if mtp_enabled { ", native MTP2" } else { "" }
                ),
            ),
            PlacementPlan::MoeOffload {
                kv_precision,
                gpu_slots_per_layer,
                ram_slots_per_layer,
                gpu_cache_bytes,
                host_ram_bytes,
                disk_backed,
                ..
            } => {
                let ram_layers = ram_slots_per_layer.iter().filter(|&&r| r > 0).count();
                let partial_lru = gpu_slots_per_layer
                    .iter()
                    .any(|&g| g > 0 && g < config.expert_count);
                let s = if !disk_backed && partial_lru && ram_layers > 0 {
                    let avg = gpu_slots_per_layer.iter().sum::<usize>() / expert_layers;
                    format!(
                        "MoE pinned-RAM GPU LRU ({avg}/{} experts/layer in {} MiB VRAM + {} MiB pinned RAM, 0 B/tok MoE disk I/O, KV {}, lazy PLE{})",
                        config.expert_count,
                        gpu_cache_bytes >> 20,
                        host_ram_bytes >> 20,
                        kv_desc,
                        if mtp_enabled { ", native MTP2" } else { "" },
                    )
                } else if !disk_backed && ram_layers > 0 {
                    let gpu_layers = gpu_slots_per_layer.iter().filter(|&&g| g > 0).count();
                    format!(
                        "MoE hybrid offload ({gpu_layers}/{expert_layers} GPU layers in {} MiB VRAM + {ram_layers}/{expert_layers} Host-RAM layers in {} MiB RAM, 0 B/tok MoE disk I/O, KV {}, lazy PLE{})",
                        gpu_cache_bytes >> 20,
                        host_ram_bytes >> 20,
                        kv_desc,
                        if mtp_enabled { ", native MTP2" } else { "" },
                    )
                } else {
                    let avg = gpu_slots_per_layer.iter().sum::<usize>() / expert_layers;
                    format!(
                        "MoE offload ({avg}/{} experts/layer in {} MiB VRAM, clean disk backing, KV {}, lazy PLE{})",
                        config.expert_count,
                        gpu_cache_bytes >> 20,
                        kv_desc,
                        if mtp_enabled { ", native MTP2" } else { "" },
                    )
                };
                (kv_precision, gpu_slots_per_layer, ram_slots_per_layer, s)
            }
        };

        let backings: Vec<Option<LayerDiskBacking>> = lazy_layers
            .iter()
            .map(|(g, u, d)| {
                Some(LayerDiskBacking {
                    gate: g.clone(),
                    up: u.clone(),
                    down: d.clone(),
                })
            })
            .collect();

        let cache = DisjointExpertCache::build(
            &device,
            &specs,
            &gpu_slots,
            &ram_slots,
            backings,
            |l, e, gd, ud, dd| {
                let (ref g, ref u, ref d) = lazy_layers[l];
                g.read_expert_bytes(e, gd)?;
                u.read_expert_bytes(e, ud)?;
                d.read_expert_bytes(e, dd)?;
                Ok(())
            },
        )?;

        let moe_inner = CudaMoeInner { cache };
        let rotary_freqs = device.rotary_frequencies(config.rotary_freqs.clone())?;
        let admission = CudaAdmission::new(options, vram.free, planned.offload_slabs_bytes);
        let post_load_late = planned
            .workspace_bytes
            .saturating_add(planned.planned_kv_vram_bytes);
        admission.verify_post_load(&device, post_load_late)?;
        drop(guard);

        let mtp_draft_depth = if mtp.is_some() { mtp_draft_depth } else { 0 };
        Ok(Self {
            device,
            config,
            kv_precision,
            kv_tier,
            placement_summary: Some(summary),
            cuda_meta: CudaMeta {
                execution_key: execution_key(&gpu_slots, &ram_slots),
                admission,
                speculation: spec_mode,
            },
            rotary_freqs,
            embedding,
            ple_table,
            layers,
            mtp,
            mtp_draft_depth,
            experts: ExpertStore::Cuda(Box::new(Mutex::new(moe_inner))),
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            output,
        })
    }

    pub(crate) fn speculation_mode(&self) -> crate::SpeculationMode {
        self.cuda_meta.speculation
    }

    pub(crate) fn set_cuda_mtp_draft_depth(&mut self, depth: usize) {
        let effective = if self.device.is_balanced() && !self.cuda_meta.speculation.uses_mtp() {
            0
        } else {
            depth
        };
        self.set_mtp_draft_depth(effective);
    }
}

/// Old cache entries could have been produced by more than one arithmetic
/// schedule, even within a single process. Keep their namespace separate.
/// Different expert plans remain isolated until all routes are qualified.
pub(super) fn execution_key(gpu: &[usize], host: &[usize]) -> [u8; 32] {
    let mut sha = crate::runtime::kv::sha256::Sha256::new();
    sha.update(b"sparse-prefill-v2");
    sha.update(&(super::PREFILL_TILE as u64).to_le_bytes());
    for layout in [gpu, host] {
        sha.update(&(layout.len() as u64).to_le_bytes());
        for &slots in layout {
            sha.update(&(slots as u64).to_le_bytes());
        }
    }
    sha.finalize()
}

#[test]
fn execution_key_distinguishes_expert_distributions() {
    let key = execution_key(&[116, 132], &[256, 128]);
    assert_eq!(key, execution_key(&[116, 132], &[256, 128]));
    assert_ne!(key, execution_key(&[132, 116], &[256, 128]));
    assert_ne!(key, execution_key(&[116, 132], &[128, 256]));
}
