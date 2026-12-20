//! Deterministic synthetic planning and real-CUDA allocation regression tests
//! for Qwen4 VRAM admission, live reserve rollback, explicit caps, and cache isolation.

use super::{
    admission::{CudaAdmission, CudaMeta, plan_qwen4_admission},
    config::{Config, LayerKind, PleConfig},
    footprint::{planned_tile_capacity, session_kv_vram_bytes, session_workspace_bytes},
    tests::fixtures,
    weights_cuda::execution_key,
};
use crate::{
    ComputeProfile, CudaCompute, LoadOptions,
    cpu::attention::sparse_indexer::SparseIndexConfig,
    cuda::{kv, moe::cache::LayerExpertSpec},
    ops::{Heads, WeightType},
    runtime::{
        kv::{KvPrecision, SparseKvTier},
        placement::{
            planner::{PlacementPlan, SAFE_HOST_CACHE_RESERVE_BYTES},
            window::{self, DRIVER_HEADROOM},
        },
    },
};

const MIB: usize = 1 << 20;
const LATE_ALLOCATIONS: usize = 128 << 20;

/// Synthetic 40-main-layer + 1-MTP-layer Qwen4-scale geometry (no real files).
pub(super) fn qwen4_scale_config() -> (Config, Vec<LayerExpertSpec>) {
    let mut layers = Vec::with_capacity(40);
    for i in 0..40 {
        if i % 4 == 3 {
            layers.push(LayerKind::FullSparseGqa { compress_ratio: 4 });
        } else {
            layers.push(LayerKind::DeltaNet);
        }
    }
    let rotary_dim = 64;
    let cfg = Config {
        main_layers: 40,
        nextn_layers: 1,
        vocab: 248_320,
        width: 2048,
        context_limit: 262_144,
        epsilon: 1e-6,
        heads: Heads {
            query: 16,
            kv: 2,
            width: 256,
        },
        rotary_dim,
        rotary_freqs: vec![1.0; rotary_dim / 2],
        hc_count: 4,
        hc_low_rank: 512,
        expert_count: 256,
        expert_used_count: 8,
        expert_ffn: 512,
        shared_ffn: 512,
        ssm_conv_kernel: 4,
        ssm_key_head_dim: 128,
        ssm_value_head_dim: 128,
        ssm_num_k_heads: 16,
        ssm_num_v_heads: 32,
        indexer: SparseIndexConfig {
            num_q_heads: 4,
            head_dim: 128,
            rotary_dim,
            compress_ratio: 4,
            top_k_tokens: 2048,
        },
        layers,
        ple: Some(PleConfig {
            layers: vec![1, 5, 9],
            ngram_size: 3,
            heads_per_ngram: 4,
            conv_kernel: 4,
            conv_dilation: 3,
            eos_token_id: 248_044,
            head_dim: 128,
            multipliers: vec![1, 2, 3],
            head_offsets: vec![0; 8],
            head_vocab_sizes: vec![1024; 8],
        }),
    };
    // IQ3_XXS-sized expert spec for pure synthetic planning.
    let spec = LayerExpertSpec::new(
        cfg.expert_count,
        cfg.width,
        cfg.expert_ffn,
        WeightType::Iq3Xxs,
        WeightType::Iq3Xxs,
        WeightType::Iq3Xxs,
    )
    .unwrap();
    (cfg, vec![spec; 41])
}

#[test]
fn qwen4_admission_preserves_driver_headroom_across_context_and_mtp_modes() {
    let (cfg, specs) = qwen4_scale_config();
    let free_vram = 8_300 * MIB;
    let avail_host = 26_000 * MIB;

    for (label, ctx_opt, mtp_enabled) in [
        ("default_ctx_mtp2", None, true),
        ("explicit_2048_mtp2", Some(2048), true),
        ("default_ctx_mtp0", None, false),
        ("explicit_2048_mtp0", Some(2048), false),
    ] {
        let opts = LoadOptions {
            context: ctx_opt,
            mtp_depth: Some(if mtp_enabled { 2 } else { 0 }),
            ..Default::default()
        };
        let dec = plan_qwen4_admission(
            &cfg,
            &specs,
            true,
            KvPrecision::Q4_0,
            mtp_enabled,
            &opts,
            free_vram,
            2_700 * MIB,
            avail_host,
        )
        .unwrap_or_else(|e| panic!("{label}: unexpected refusal: {e}"));

        let gpu_cache = match &dec.plan {
            PlacementPlan::MoeOffload {
                kv_precision,
                gpu_cache_bytes,
                disk_backed,
                ..
            } => {
                assert_eq!(*kv_precision, KvPrecision::Q4_0, "{label}: KV downgraded");
                assert!(!disk_backed, "{label}: unexpected disk fallback");
                *gpu_cache_bytes
            }
            PlacementPlan::Resident { .. } => unreachable!("41-layer MoE exceeds 8.3 GiB"),
        };
        let remaining_after_peak =
            free_vram.saturating_sub(gpu_cache + dec.workspace_bytes + dec.planned_kv_vram_bytes);
        assert!(
            remaining_after_peak >= DRIVER_HEADROOM + LATE_ALLOCATIONS,
            "{label}: remaining {} MiB < {} MiB (gpu_cache={} MiB, ws={} MiB, kv={} MiB)",
            remaining_after_peak >> 20,
            (DRIVER_HEADROOM + LATE_ALLOCATIONS) >> 20,
            gpu_cache >> 20,
            dec.workspace_bytes >> 20,
            dec.planned_kv_vram_bytes >> 20
        );
    }
}

#[test]
fn qwen4_admission_explicit_caps_above_and_below_live_headroom() {
    let (cfg, specs) = qwen4_scale_config();
    let free_vram = 10_000 * MIB;
    let base_alloc = 2_000 * MIB;
    let avail_host = 26_000 * MIB;

    // 1. Explicit post-load vram_budget BELOW live headroom (10,000 - 1,152 = 8,848 MiB):
    //    must NOT double-subtract DRIVER_HEADROOM + LATE_ALLOCATIONS from the logical cap.
    let cap_below = 5_000 * MIB;
    let opts_below = LoadOptions {
        context: Some(2048),
        vram_budget_bytes: Some(cap_below),
        ..Default::default()
    };
    let dec_below = plan_qwen4_admission(
        &cfg,
        &specs,
        true,
        KvPrecision::Q4_0,
        true,
        &opts_below,
        free_vram,
        base_alloc,
        avail_host,
    )
    .unwrap();
    assert_eq!(dec_below.usable_vram, cap_below);
    let PlacementPlan::MoeOffload {
        vram_used_bytes, ..
    } = dec_below.plan
    else {
        panic!("expected offload");
    };
    assert!(vram_used_bytes <= cap_below);

    // 2. Explicit resident_vram_bytes ABOVE live headroom (2,000 + 9,500 -> remaining 9,500 > 8,848):
    //    live physical headroom still binds at free_vram - 1,152 MiB.
    let opts_above = LoadOptions {
        context: Some(2048),
        resident_vram_bytes: Some(base_alloc + 9_500 * MIB),
        ..Default::default()
    };
    let dec_above = plan_qwen4_admission(
        &cfg,
        &specs,
        true,
        KvPrecision::Q4_0,
        true,
        &opts_above,
        free_vram,
        base_alloc,
        avail_host,
    )
    .unwrap();
    assert_eq!(
        dec_above.usable_vram,
        free_vram - (DRIVER_HEADROOM + LATE_ALLOCATIONS)
    );

    // 3. Exact budget edge: feasible at exact minimum, rejected cleanly at exact - 1.
    let min_active: usize = specs.iter().map(|s| 8 * s.slot_bytes()).sum();
    let exact_min = dec_below.workspace_bytes + dec_below.planned_kv_vram_bytes + min_active;
    let opts_exact = LoadOptions {
        context: Some(2048),
        resident_vram_bytes: Some(base_alloc + exact_min),
        ..Default::default()
    };
    assert!(
        plan_qwen4_admission(
            &cfg,
            &specs,
            true,
            KvPrecision::Q4_0,
            true,
            &opts_exact,
            free_vram,
            base_alloc,
            avail_host,
        )
        .is_ok()
    );
    let opts_short = LoadOptions {
        context: Some(2048),
        resident_vram_bytes: Some(base_alloc + exact_min - 1),
        ..Default::default()
    };
    assert!(
        plan_qwen4_admission(
            &cfg,
            &specs,
            true,
            KvPrecision::Q4_0,
            true,
            &opts_short,
            free_vram,
            base_alloc,
            avail_host,
        )
        .is_err()
    );
}

#[test]
fn qwen4_admission_tier_transitions_and_mandatory_shortfall() {
    let (cfg, specs) = qwen4_scale_config();
    let opts_long = LoadOptions {
        context: Some(262_144),
        ..Default::default()
    };

    // High host RAM + 262K context (main_kv > 1,024 MiB) -> PinnedHost KV tier.
    let dec_pinned = plan_qwen4_admission(
        &cfg,
        &specs,
        true,
        KvPrecision::Q4_0,
        false,
        &opts_long,
        8_300 * MIB,
        2_700 * MIB,
        40_000 * MIB,
    )
    .unwrap();
    assert_eq!(dec_pinned.kv_tier, SparseKvTier::PinnedHost);

    // Low host RAM + 262K context -> SsdBacked KV tier (consistent with unified usable_vram).
    let dec_ssd = plan_qwen4_admission(
        &cfg,
        &specs,
        true,
        KvPrecision::Q4_0,
        false,
        &opts_long,
        8_300 * MIB,
        2_700 * MIB,
        SAFE_HOST_CACHE_RESERVE_BYTES + 2_048 * MIB,
    )
    .unwrap();
    assert_eq!(dec_ssd.kv_tier, SparseKvTier::SsdBacked);

    // Mandatory shortfall: live free <= DRIVER_HEADROOM + LATE_ALLOCATIONS rejects cleanly.
    let err = plan_qwen4_admission(
        &cfg,
        &specs,
        true,
        KvPrecision::Q4_0,
        false,
        &LoadOptions {
            context: Some(2048),
            ..Default::default()
        },
        DRIVER_HEADROOM + LATE_ALLOCATIONS,
        2_700 * MIB,
        26_000 * MIB,
    );
    assert!(err.is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_qwen4_execution_key_and_disk_namespace_isolate_layout_and_profile() {
    let cfg = fixtures::tiny_config();
    let mut net = fixtures::build_cuda_network(cfg, CudaCompute::Balanced);
    let fp = [0xAB_u8; 32];

    net.cuda_meta.execution_key = execution_key(&[116, 116], &[256, 256]);
    let k_base = net.disk_key(fp, ComputeProfile::Balanced, false);

    // Different expert layout -> distinct namespace.
    net.cuda_meta.execution_key = execution_key(&[106, 106], &[256, 256]);
    let k_layout = net.disk_key(fp, ComputeProfile::Balanced, false);
    assert_ne!(k_base, k_layout);

    // Different arithmetic profile -> distinct namespace.
    net.cuda_meta.execution_key = execution_key(&[116, 116], &[256, 256]);
    let k_strict = net.disk_key(fp, ComputeProfile::Strict, false);
    assert_ne!(k_base, k_strict);

    // Different MTP flag -> distinct namespace.
    let k_mtp = net.disk_key(fp, ComputeProfile::Balanced, true);
    assert_ne!(k_base, k_mtp);

    // Different KV tier -> distinct namespace.
    net.kv_tier = SparseKvTier::PinnedHost;
    let k_tier = net.disk_key(fp, ComputeProfile::Balanced, false);
    assert_ne!(k_base, k_tier);
}

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_qwen4_footprint_upper_bounds_actual_workspace_allocation() {
    for compute in [CudaCompute::Balanced, CudaCompute::F32] {
        let cfg = fixtures::tiny_config();
        let net = fixtures::build_cuda_network(cfg.clone(), compute);
        let ctx = 64;
        let is_bal = compute == CudaCompute::Balanced;
        let tile = planned_tile_capacity(ctx, is_bal, false);
        let est = session_workspace_bytes(&cfg, tile, false, is_bal)
            + session_kv_vram_bytes(&cfg, ctx, net.kv_precision, net.kv_tier, false, is_bal);
        let m0 = net.device.memory().unwrap();
        let ws = net.workspace(ctx).unwrap();
        let m1 = net.device.memory().unwrap();
        let actual = m1.allocated.saturating_sub(m0.allocated);
        assert!(
            est >= actual,
            "Qwen4 {compute:?} footprint undercounted: est={est} B < actual={actual} B"
        );
        drop(ws);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_qwen4_workspace_enforces_live_reserve_rollback_peer_isolation_and_retry() {
    let cfg = fixtures::tiny_config();
    let net = fixtures::build_cuda_network(cfg.clone(), CudaCompute::Balanced);
    let prompt = [1_u32, 4, 7, 2, 11, 5, 9];

    // Establish healthy peer session and reference logits.
    let mut w_peer = net.workspace(64).unwrap();
    let mut ref_pf = vec![0.0_f32; cfg.vocab];
    let mut ref_dec = vec![0.0_f32; cfg.vocab];
    {
        let mut w_ref = net.workspace(64).unwrap();
        net.evaluate(&prompt, 0, &mut w_ref, Some(&mut ref_pf), false)
            .unwrap();
        net.evaluate(&[3], prompt.len(), &mut w_ref, Some(&mut ref_dec), false)
            .unwrap();
    }
    let mut peer_pf = vec![0.0_f32; cfg.vocab];
    net.evaluate(&prompt, 0, &mut w_peer, Some(&mut peer_pf), false)
        .unwrap();

    // Simulate a later drop in live free VRAM: workspace(64) must fail and roll back cleanly.
    let m_before = net.device.memory().unwrap();
    kv::set_extra_reserve_for_test(m_before.free);
    let refused = net.workspace(64);
    kv::set_extra_reserve_for_test(0);
    assert!(refused.is_err(), "shortfall must refuse Qwen4 workspace");
    let m_after = net.device.memory().unwrap();
    assert_eq!(
        m_after.allocated, m_before.allocated,
        "refused Qwen4 workspace leaked tracked VRAM"
    );

    // Healthy peer session remains bit-exact after sibling refusal.
    let mut peer_dec = vec![0.0_f32; cfg.vocab];
    net.evaluate(&[3], prompt.len(), &mut w_peer, Some(&mut peer_dec), false)
        .unwrap();
    assert_eq!(
        peer_dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // Retry succeeds cleanly once live reserve is restored.
    let w_retry = net.workspace(64).unwrap();
    drop(w_retry);
    drop(w_peer);
}

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_qwen4_workspace_enforces_explicit_resident_and_budget_caps() {
    let cfg = fixtures::tiny_config();
    let mut net = fixtures::build_cuda_network(cfg.clone(), CudaCompute::Balanced);
    let ctx = 64;
    let m0 = net.device.memory().unwrap();
    let tile = planned_tile_capacity(ctx, true, false);
    let ws_need = session_workspace_bytes(&cfg, tile, false, true)
        + session_kv_vram_bytes(&cfg, ctx, net.kv_precision, net.kv_tier, false, true);

    // Resident cap strictly below already_allocated + ws_need must refuse BEFORE allocation.
    let tight_cap = m0.allocated + ws_need - 1;
    let opts = LoadOptions {
        resident_vram_bytes: Some(tight_cap),
        ..Default::default()
    };
    net.device
        .configure_allocation_limits(opts.resident_vram_bytes, opts.vram_budget_bytes)
        .unwrap();
    net.cuda_meta = CudaMeta {
        execution_key: [0; 32],
        admission: CudaAdmission::new(opts, m0.free, 0),
        speculation: Default::default(),
    };
    assert!(
        net.workspace(ctx).is_err(),
        "tight resident_vram_bytes cap must refuse workspace"
    );
    let m1 = net.device.memory().unwrap();
    assert_eq!(m1.allocated, m0.allocated);
    assert_eq!(m1.peak_allocated, m0.peak_allocated);

    // Ordinary feasible cap admits workspace and stays within cap + DRIVER_HEADROOM.
    let mut net_ok = fixtures::build_cuda_network(cfg, CudaCompute::Balanced);
    let m_ok0 = net_ok.device.memory().unwrap();
    let cap_ok = m_ok0.allocated + ws_need + (4 * MIB);
    let opts_ok = LoadOptions {
        resident_vram_bytes: Some(cap_ok),
        vram_budget_bytes: Some(ws_need + (4 * MIB)),
        ..Default::default()
    };
    net_ok
        .device
        .configure_allocation_limits(opts_ok.resident_vram_bytes, opts_ok.vram_budget_bytes)
        .unwrap();
    net_ok.cuda_meta = CudaMeta {
        execution_key: [0; 32],
        admission: CudaAdmission::new(opts_ok, m_ok0.free, 0),
        speculation: Default::default(),
    };
    let ws = net_ok.workspace(ctx).unwrap();
    let m_ok1 = net_ok.device.memory().unwrap();
    assert!(m_ok1.allocated <= cap_ok);
    assert!(m_ok1.free >= window::DRIVER_HEADROOM);
    drop(ws);
}
