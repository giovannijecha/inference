use super::*;

#[test]
fn planner_fits_sparse_and_large_moe_disjointly_without_overflow() {
    // sparse MoE-35B-A3B UD-IQ3_XXS profile on 12 GiB VRAM + 16 GiB WSL RAM
    let sparse = ModelMemoryProfile {
        non_moe_bytes: 2_575_000_000,
        moe_layers: vec![
            MoeLayerFootprint {
                num_experts: 256,
                active_experts: 8,
                expert_bytes: 1_253_376,
                execution_weight: 1,
            };
            41
        ],
        workspace_bytes: 400 << 20,
        kv_bytes_f16: 2_950 << 20, // 131K F16
        kv_bytes_q8: 1_560 << 20,  // 131K Q8_0
        kv_bytes_q4: 829 << 20,    // 131K Q4_0
    };
    let budget = HardwareBudget {
        free_vram_bytes: 11_400 << 20,
        avail_host_ram_bytes: 14_000 << 20,
        vram_reserve_bytes: 768 << 20,
        host_reserve_bytes: 1_536 << 20,
    };
    let plan = plan_placement(&sparse, budget, KvPrecision::Q4_0, false).unwrap();
    match plan {
        PlacementPlan::MoeOffload {
            kv_precision,
            gpu_slots_per_layer,
            gpu_cache_bytes,
            host_ram_bytes,
            disk_backed,
            vram_used_bytes,
            ..
        } => {
            assert_eq!(kv_precision, KvPrecision::Q4_0);
            assert!(!disk_backed, "disjoint VRAM+RAM fits 100% in memory");
            assert!(vram_used_bytes <= budget.free_vram_bytes - budget.vram_reserve_bytes);
            assert!(gpu_cache_bytes > 5_500 << 20);
            assert!(host_ram_bytes <= budget.avail_host_ram_bytes - budget.host_reserve_bytes);
            assert!(gpu_slots_per_layer.iter().all(|&s| s >= 100));
        }
        PlacementPlan::Resident { .. } => panic!("sparse MoE 14.6 GB cannot be fully resident"),
    }

    // Mid-size Q8_0 MoE profile (~1.8 GB non-MoE + 24 layers x 64 experts x 6.8 MB = 10.4 GB MoE)
    let mid_moe_q8 = ModelMemoryProfile {
        non_moe_bytes: 1_800 << 20,
        moe_layers: vec![
            MoeLayerFootprint {
                num_experts: 64,
                active_experts: 8,
                expert_bytes: 6_800_000,
                execution_weight: 1,
            };
            24
        ],
        workspace_bytes: 400 << 20,
        kv_bytes_f16: 400 << 20,
        kv_bytes_q8: 220 << 20,
        kv_bytes_q4: 120 << 20,
    };
    let plan = plan_placement(&mid_moe_q8, budget, KvPrecision::F16, false).unwrap();
    match plan {
        PlacementPlan::MoeOffload {
            gpu_slots_per_layer,
            disk_backed,
            ..
        } => {
            assert!(!disk_backed);
            // ~77% of 64 experts per layer cached in VRAM (~49 slots/layer)
            assert!(gpu_slots_per_layer.iter().all(|&s| (45..=64).contains(&s)));
        }
        PlacementPlan::Resident { .. } => panic!("mid-size Q8_0 MoE > 12 GiB cannot be resident"),
    }

    // Tiny VRAM must fail explicitly, never silently OOM.
    let tiny = HardwareBudget {
        free_vram_bytes: 1024 << 20,
        ..budget
    };
    assert!(plan_placement(&sparse, tiny, KvPrecision::Q4_0, true).is_err());

    // Full-layer hybrid split assigns whole GPU + Host-RAM layers and prioritizes last layer.
    let hybrid =
        plan_placement_split(&sparse, budget, KvPrecision::Q4_0, false, true, true).unwrap();
    match hybrid {
        PlacementPlan::MoeOffload {
            gpu_slots_per_layer,
            ram_slots_per_layer,
            disk_backed,
            ..
        } => {
            assert!(!disk_backed);
            assert_eq!(gpu_slots_per_layer[40], 256);
            assert_eq!(ram_slots_per_layer[40], 0);
            assert!(gpu_slots_per_layer.iter().all(|&g| g == 0 || g == 256));
            assert!(ram_slots_per_layer.iter().all(|&r| r == 0 || r == 256));
            assert!(
                gpu_slots_per_layer
                    .iter()
                    .zip(&ram_slots_per_layer)
                    .all(|(&g, &r)| g + r == 256)
            );
        }
        PlacementPlan::Resident { .. } => panic!("expected hybrid MoeOffload"),
    }
    // Explicit 0 host budget falls back cleanly to disk-backed partial GPU LRU.
    let disk_only = HardwareBudget {
        avail_host_ram_bytes: 0,
        host_reserve_bytes: 0,
        ..budget
    };
    let fallback =
        plan_placement_split(&sparse, disk_only, KvPrecision::Q4_0, false, true, true).unwrap();
    assert!(matches!(
        fallback,
        PlacementPlan::MoeOffload {
            disk_backed: true,
            ..
        }
    ));

    // When all experts fit in available Host RAM, planner chooses clean pinned-RAM mirror
    // + per-layer GPU LRU (zero D2H evictions, zero disk I/O).
    let roomy = HardwareBudget {
        avail_host_ram_bytes: 22 << 30,
        ..budget
    };
    let lru_ram =
        plan_placement_split(&sparse, roomy, KvPrecision::Q4_0, false, true, false).unwrap();
    match lru_ram {
        PlacementPlan::MoeOffload {
            gpu_slots_per_layer,
            ram_slots_per_layer,
            disk_backed,
            ..
        } => {
            assert!(!disk_backed);
            assert!(gpu_slots_per_layer.iter().all(|&g| g > 0 && g < 256));
            assert!(ram_slots_per_layer.iter().all(|&r| r == 256));
        }
        PlacementPlan::Resident { .. } => panic!("expected pinned-RAM GPU LRU MoeOffload"),
    }

    // Partial-mirror upgrade: when usable Host RAM sits between disjoint and full-mirror
    // requirements, planner upgrades as many layers as fit to zero-D2H full mirrors.
    let partial_host = HardwareBudget {
        avail_host_ram_bytes: 11 << 30,
        ..budget
    };
    let partial =
        plan_placement_split(&sparse, partial_host, KvPrecision::Q4_0, false, false, true).unwrap();
    match partial {
        PlacementPlan::MoeOffload {
            gpu_slots_per_layer,
            ram_slots_per_layer,
            host_ram_bytes,
            disk_backed,
            ..
        } => {
            assert!(!disk_backed);
            assert_eq!(gpu_slots_per_layer[40], 256);
            assert_eq!(ram_slots_per_layer[40], 0);
            let mirrored = ram_slots_per_layer[..40]
                .iter()
                .filter(|&&r| r == 256)
                .count();
            assert!(mirrored > 0 && mirrored < 40, "mirrored={mirrored}");
            assert!(host_ram_bytes <= (11 << 30) - budget.host_reserve_bytes);
        }
        PlacementPlan::Resident { .. } => panic!("expected partial-mirror MoeOffload"),
    }
}

#[test]
fn planner_prioritizes_higher_execution_weight_layers_in_vram() {
    let mut moe_layers = Vec::with_capacity(24);
    for i in 0..24 {
        moe_layers.push(MoeLayerFootprint {
            num_experts: 128,
            active_experts: 8,
            expert_bytes: 3_670_016, // ~3.5 MiB/expert -> 448 MiB/layer
            execution_weight: if (6..18).contains(&i) { 3 } else { 1 },
        });
    }
    let profile = ModelMemoryProfile {
        non_moe_bytes: 0,
        moe_layers,
        workspace_bytes: 448 << 20,
        kv_bytes_f16: 512 << 20,
        kv_bytes_q8: 256 << 20,
        kv_bytes_q4: 128 << 20,
    };
    let budget = HardwareBudget {
        free_vram_bytes: 9_600 << 20,
        avail_host_ram_bytes: 14_000 << 20,
        vram_reserve_bytes: 768 << 20,
        host_reserve_bytes: 3_584 << 20,
    };
    let plan = plan_placement_split(&profile, budget, KvPrecision::F16, false, false, false)
        .expect("plan");
    match plan {
        PlacementPlan::MoeOffload {
            gpu_slots_per_layer,
            ram_slots_per_layer,
            disk_backed,
            ..
        } => {
            assert!(!disk_backed);
            for i in 6..18 {
                assert_eq!(
                    gpu_slots_per_layer[i], 128,
                    "looped layer {i} must be 100% GPU"
                );
                assert_eq!(ram_slots_per_layer[i], 0, "looped layer {i} needs 0 RAM");
            }
            for i in (0..6).chain(18..24) {
                assert!(gpu_slots_per_layer[i] >= 8 && gpu_slots_per_layer[i] < 128);
                assert_eq!(
                    ram_slots_per_layer[i], 128,
                    "outer layer {i} gets clean RAM mirror"
                );
            }
        }
        PlacementPlan::Resident { .. } => panic!("expected MoeOffload"),
    }
}
