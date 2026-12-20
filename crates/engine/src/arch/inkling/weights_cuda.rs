//! CUDA GGUF loader for `inkling2_loop` with `PlacementPlanner` + `DisjointExpertCache`
//! over split-half `ffn_gate_up_exps` (NVFP4 / Q8_0) and `ffn_down_exps`.

use std::sync::Mutex;

use super::{
    config::Config,
    weights::{ExpertStore, Network, load_dense_layers, load_vocab_matrix},
    workspace::cuda_prefill_tile,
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
        kv::KvPrecision,
        placement::planner::{
            DEFAULT_VRAM_RESERVE_BYTES, HardwareBudget, ModelMemoryProfile, MoeLayerFootprint,
            PlacementPlan, SAFE_HOST_CACHE_RESERVE_BYTES, host_available_memory_bytes,
            plan_placement_split,
        },
    },
};

impl Network<Cuda> {
    pub(crate) fn load_cuda(
        mut gguf: Gguf,
        vocab: usize,
        device: Cuda,
        mut options: crate::LoadOptions,
    ) -> Result<Self> {
        let config = Config::read(&gguf, vocab)?;
        let d = config.width;
        let ff = config.expert_ffn;
        let ne = config.expert_count;

        let guard = device.enter()?;
        device.begin_weights()?;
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
        device.finish_weights()?;

        let mut specs = Vec::with_capacity(config.physical_layers);
        let mut lazy_layers = Vec::with_capacity(config.physical_layers);
        for i in 0..config.physical_layers {
            let gu =
                gguf.take_lazy_experts(&format!("blk.{i}.ffn_gate_up_exps.weight"), d, 2 * ff, ne)?;
            let down =
                gguf.take_lazy_experts(&format!("blk.{i}.ffn_down_exps.weight"), ff, d, ne)?;
            let (gate, up) = gu.split_half_experts()?;
            specs.push(LayerExpertSpec::new(
                ne,
                d,
                ff,
                gate.kind(),
                up.kind(),
                down.kind(),
            )?);
            lazy_layers.push(LayerDiskBacking { gate, up, down });
        }
        gguf.finish_release_read_cache()?;

        // Estimate VRAM needed for KV (40 window rings + 8 global layers) + scratch workspace.
        let plan_ctx = options
            .context
            .unwrap_or(if device.is_balanced() { 32_768 } else { 4_096 })
            .min(config.context_limit)
            .max(16);
        let ceiling = if plan_ctx <= 8192 { 16 } else { 4 };
        let mut plan_lanes = options.max_batch.unwrap_or(1).clamp(1, ceiling);
        let glob_prec = options.kv_precision.unwrap_or(if device.is_balanced() {
            if plan_ctx <= 32_768 && plan_lanes <= 4 {
                KvPrecision::F16
            } else if plan_ctx <= 131_072 {
                KvPrecision::Q8_0
            } else {
                KvPrecision::Q4_0
            }
        } else {
            KvPrecision::F32
        });
        let kv_for = |tier| config.cuda_lane_bytes(plan_ctx, device.is_balanced(), tier);
        let workspace_bytes = if device.is_balanced() {
            448 << 20
        } else {
            256 << 20
        };

        let mem = device.memory()?;
        // The user limit already included the planner's normal reserve. Do
        // not deduct it twice when live memory is the tighter constraint.
        let free_vram = crate::runtime::placement::window::available(
            mem.free,
            options
                .remaining_device_budget(mem.allocated)
                .map(|n| n.saturating_sub(DEFAULT_VRAM_RESERVE_BYTES)),
        );
        let host_avail = options
            .host_cache_bytes
            .or_else(host_available_memory_bytes)
            .unwrap_or(8 << 30);
        let host_reserve = if options.host_cache_bytes.is_some() {
            0
        } else {
            SAFE_HOST_CACHE_RESERVE_BYTES
        };

        let loop_start = config.loop_spec.start();
        let loop_end = config.loop_spec.end();
        let loop_weight = config.loop_spec.count().max(1) as u32;
        let moe_layers: Vec<MoeLayerFootprint> = specs
            .iter()
            .enumerate()
            .map(|(i, s)| MoeLayerFootprint {
                num_experts: s.num_experts,
                active_experts: config.top_k,
                expert_bytes: s.slot_bytes(),
                execution_weight: if (loop_start..loop_end).contains(&i) {
                    loop_weight
                } else {
                    1
                },
            })
            .collect();

        let budget = HardwareBudget {
            free_vram_bytes: free_vram,
            avail_host_ram_bytes: host_avail,
            vram_reserve_bytes: 0,
            host_reserve_bytes: host_reserve,
        };
        let mut profile = ModelMemoryProfile {
            non_moe_bytes: 0,
            moe_layers,
            workspace_bytes,
            kv_bytes_f16: 0,
            kv_bytes_q8: 0,
            kv_bytes_q4: 0,
        };
        // A service limit is a ceiling. Try fewer complete contexts if the
        // preferred concurrency cannot coexist with the minimum expert set.
        let plan = loop {
            profile.kv_bytes_f16 = plan_lanes
                * if device.is_balanced() {
                    kv_for(KvPrecision::F16)
                } else {
                    kv_for(KvPrecision::F32) / 2
                };
            profile.kv_bytes_q8 = plan_lanes * kv_for(KvPrecision::Q8_0);
            profile.kv_bytes_q4 = plan_lanes * kv_for(KvPrecision::Q4_0);
            let result = plan_placement_split(
                &profile,
                budget,
                glob_prec,
                device.is_balanced() && options.kv_precision.is_none(),
                false,
                false,
            );
            if result.is_ok() || plan_lanes == 1 {
                break result?;
            }
            plan_lanes -= 1;
        };
        options.max_batch = options.max_batch.map(|_| plan_lanes);

        let (gpu_slots, ram_slots) = match plan {
            PlacementPlan::Resident { .. } => (
                specs.iter().map(|s| s.num_experts).collect::<Vec<_>>(),
                vec![0usize; specs.len()],
            ),
            PlacementPlan::MoeOffload {
                gpu_slots_per_layer,
                ram_slots_per_layer,
                ..
            } => (gpu_slots_per_layer, ram_slots_per_layer),
        };
        let gpu_moe_bytes: usize = specs
            .iter()
            .zip(&gpu_slots)
            .map(|(s, &g)| g * s.slot_bytes())
            .sum();
        let host_moe_bytes: usize = specs
            .iter()
            .zip(&ram_slots)
            .map(|(s, &r)| r * s.slot_bytes())
            .sum();

        let readers: Vec<(
            crate::format::gguf::lazy::LazyTensor,
            crate::format::gguf::lazy::LazyTensor,
            crate::format::gguf::lazy::LazyTensor,
        )> = lazy_layers
            .iter()
            .map(|l| (l.gate.clone(), l.up.clone(), l.down.clone()))
            .collect();
        let disk_backings: Vec<Option<LayerDiskBacking>> =
            lazy_layers.into_iter().map(Some).collect();
        let mut cache = DisjointExpertCache::build(
            &device,
            &specs,
            &gpu_slots,
            &ram_slots,
            disk_backings,
            |l, e, g, u, d| {
                readers[l].0.read_expert_bytes(e, g)?;
                readers[l].1.read_expert_bytes(e, u)?;
                readers[l].2.read_expert_bytes(e, d)
            },
        )?;
        // Offloaded prefill uses both staging slabs. Charge their exact
        // device allocations before sharing the remaining VRAM among rings.
        if specs
            .iter()
            .zip(&gpu_slots)
            .any(|(s, &slots)| slots < s.num_experts)
        {
            cache.ensure_stream_slabs(&device)?;
        }
        drop(guard);

        Ok(Self {
            device,
            config,
            embedding,
            embedding_norm,
            layers,
            output_res_query,
            output_norm,
            output,
            experts: ExpertStore::Cuda(Box::new(Mutex::new(cache))),
            options,
            shared_pool: Mutex::new(None),
            batch_aux: Mutex::new(None),
            scratch_pool: Mutex::new(None),
            graph_budget: std::sync::Arc::new(
                Mutex::new(super::cuda_graph::GraphBudget::default()),
            ),
            gpu_moe_bytes,
            host_moe_bytes,
        })
    }

    pub(crate) fn with_scratch<R>(
        &self,
        max_g_blocks: usize,
        win_blocks: usize,
        run: impl FnOnce(&mut super::workspace::CudaScratch) -> Result<R>,
    ) -> Result<R> {
        crate::cuda::workspace::with(
            &self.scratch_pool,
            |s| s.max_g_blocks >= max_g_blocks && s.win_blocks >= win_blocks,
            || {
                let tile = cuda_prefill_tile(self.device.is_balanced());
                let alloc_g = max_g_blocks.next_power_of_two().max(128);
                super::workspace::CudaScratch::allocate(
                    &self.device,
                    &self.config,
                    tile,
                    alloc_g,
                    win_blocks,
                )
            },
            |s| s.max_g_blocks,
            run,
        )
    }

    pub(crate) fn prefix_cache_stats(&self) -> crate::PrefixCacheStats {
        self.shared_pool
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .and_then(|arc| arc.lock().ok().map(|p| p.global.pool.stats()))
            })
            .unwrap_or_default()
    }

    pub(crate) fn gpu_moe_bytes(&self) -> usize {
        self.gpu_moe_bytes
    }

    pub(crate) fn host_moe_bytes(&self) -> usize {
        self.host_moe_bytes
    }
}
