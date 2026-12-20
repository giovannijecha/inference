//! Pure unit tests for `nanbeige` VRAM budgeting, explicit caps, and KV precision boundaries.

use crate::{
    LoadOptions,
    cuda::kv,
    runtime::{
        kv::{BLOCK_TOKENS, KvPrecision},
        placement::window,
    },
};

fn usable_vram_for_budget(free: usize, options: &crate::LoadOptions, allocated: usize) -> usize {
    usable_kv_for_budget(free, options, allocated, allocated, 0)
}

/// Reserve driver headroom (`1,024 MiB`) plus late allocations (`max(128 MiB, mandatory_late)`)
/// against live free VRAM, and reserve exact `mandatory_late` bytes inside any explicit
/// `resident_vram_bytes` or `vram_budget_bytes` cap before budgeting optional KV pages.
fn usable_kv_for_budget(
    free: usize,
    options: &crate::LoadOptions,
    allocated: usize,
    base_allocated: usize,
    mandatory_late: usize,
) -> usize {
    let live_window = window::available(free, None);
    let live_floor = free.saturating_sub(window::DRIVER_HEADROOM.saturating_add(mandatory_late));
    let live_avail = live_window.min(live_floor);
    let from_resident = options
        .resident_vram_bytes
        .map(|cap| cap.saturating_sub(allocated));
    let from_budget = options
        .vram_budget_bytes
        .map(|cap| cap.saturating_sub(allocated.saturating_sub(base_allocated)));
    let remaining_cap = match (from_resident, from_budget) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    match remaining_cap {
        Some(cap) => live_avail.min(cap.saturating_sub(mandatory_late)),
        None => live_avail,
    }
}

const MIB: usize = 1 << 20;

#[test]
fn nanbeige_optional_kv_budget_preserves_late_headroom_for_bf16_shape() {
    // Exact R5D Nanbeige4.3-3B-BF16 strict F32 post-load geometry:
    // 2,998 MiB free, 44 logical layers, kvw=1,024, 5.5 MiB/block, 512-tok request (32 req blocks).
    let free = 2_998 * MIB;
    let allocated = 7_954 * MIB;
    let layers = 44usize;
    let kvw = 1_024usize;
    let context = 512usize;
    let req_blocks = context.div_ceil(BLOCK_TOKENS);
    assert_eq!(req_blocks, 32);

    let bytes_per_block = layers * BLOCK_TOKENS * KvPrecision::F32.bytes_per_token(kvw);
    assert_eq!(bytes_per_block, 5_767_168); // 5.5 MiB exact

    let usable = usable_vram_for_budget(free, &LoadOptions::default(), allocated);
    let max_vram_blocks = usable / bytes_per_block;
    let target_blocks = kv::reserve_blocks(context, None, None, max_vram_blocks);
    let logical_kv_bytes = target_blocks * bytes_per_block;
    let remaining_after_kv = free.saturating_sub(logical_kv_bytes);

    // Must preserve full mandatory capacity (32 blocks) while leaving at least
    // DRIVER_HEADROOM (1,024 MiB) + LATE_ALLOCATIONS (128 MiB) = 1,152 MiB
    // for slab rounding and lazy activation scratch.
    assert!(target_blocks >= req_blocks);
    assert!(
        remaining_after_kv >= window::DRIVER_HEADROOM + (128 * MIB),
        "optional KV planning consumed {} blocks ({} MiB) out of {} MiB free, leaving only {} MiB (< 1152 MiB)",
        target_blocks,
        logical_kv_bytes / MIB,
        free / MIB,
        remaining_after_kv / MIB,
    );
    assert_eq!(usable, 1_846 * MIB);
    assert_eq!(target_blocks, 335); // 32 mandatory + 303 optional
}

#[test]
fn nanbeige_usable_vram_respects_explicit_caps_without_double_counting() {
    let free = 8_000 * MIB;
    let allocated = 2_800 * MIB;

    // 1. Uncapped: live free minus DRIVER_HEADROOM + LATE_ALLOCATIONS (1,152 MiB)
    assert_eq!(
        usable_vram_for_budget(free, &LoadOptions::default(), allocated),
        6_848 * MIB
    );
    assert_eq!(
        usable_vram_for_budget(1_152 * MIB, &LoadOptions::default(), allocated),
        0
    );
    assert_eq!(
        usable_vram_for_budget(1_024 * MIB, &LoadOptions::default(), allocated),
        0
    );

    // 2. resident_vram_bytes only (service ceiling above allocated weights)
    let res_only = LoadOptions {
        resident_vram_bytes: Some(4_000 * MIB),
        ..Default::default()
    };
    assert_eq!(
        usable_vram_for_budget(free, &res_only, allocated),
        1_200 * MIB
    );
    // Already-consumed resident budget -> 0
    assert_eq!(usable_vram_for_budget(free, &res_only, 4_000 * MIB), 0);
    assert_eq!(usable_vram_for_budget(free, &res_only, 4_500 * MIB), 0);

    // 3. vram_budget_bytes only (explicit KV/additional cap)
    let bud_only = LoadOptions {
        vram_budget_bytes: Some(500 * MIB),
        ..Default::default()
    };
    assert_eq!(
        usable_vram_for_budget(free, &bud_only, allocated),
        500 * MIB
    );
    // Tight live free overrides a generous explicit cap
    assert_eq!(
        usable_vram_for_budget(1_300 * MIB, &bud_only, allocated),
        148 * MIB
    );

    // 4. Both caps together -> tightest of (free - 1,152 MiB), vram_budget, resident - allocated
    let both = LoadOptions {
        resident_vram_bytes: Some(4_000 * MIB),
        vram_budget_bytes: Some(900 * MIB),
        ..Default::default()
    };
    assert_eq!(usable_vram_for_budget(free, &both, allocated), 900 * MIB);
    let both_res_tighter = LoadOptions {
        resident_vram_bytes: Some(3_400 * MIB),
        vram_budget_bytes: Some(900 * MIB),
        ..Default::default()
    };
    assert_eq!(
        usable_vram_for_budget(free, &both_res_tighter, allocated),
        600 * MIB
    );

    // 5. Mandatory late bytes reserved inside explicit caps without double-charging uncapped window
    let late = 16 * MIB;
    assert_eq!(
        usable_kv_for_budget(free, &LoadOptions::default(), allocated, allocated, late),
        6_848 * MIB
    );
    assert_eq!(
        usable_kv_for_budget(free, &res_only, allocated, allocated, late),
        1_200 * MIB - late
    );
    assert_eq!(
        usable_kv_for_budget(free, &bud_only, allocated, allocated, late),
        500 * MIB - late
    );
    // After pool+scratch already consumed 200 MiB above base, budget accounts for spent runtime bytes
    assert_eq!(
        usable_kv_for_budget(free, &bud_only, allocated + 200 * MIB, allocated, 0),
        300 * MIB
    );
}

#[test]
fn nanbeige_select_kv_precision_respects_strict_explicit_and_balanced_boundaries() {
    let layers = 44usize;
    let kvw = 1_024usize;
    let bytes_for = |ctx: usize, tier: KvPrecision| {
        layers
            .saturating_mul(ctx)
            .saturating_mul(tier.bytes_per_token(kvw))
    };

    // Strict always requires F32 regardless of spare headroom
    assert_eq!(
        kv::precision(
            false,
            None,
            usable_vram_for_budget(2_998 * MIB, &LoadOptions::default(), 0),
            |t| bytes_for(512, t)
        )
        .unwrap(),
        KvPrecision::F32
    );
    // Explicit tier is honored on balanced
    assert_eq!(
        kv::precision(
            true,
            Some(KvPrecision::Q8_0),
            usable_vram_for_budget(8_400 * MIB, &LoadOptions::default(), 0),
            |t| bytes_for(4_608, t)
        )
        .unwrap(),
        KvPrecision::Q8_0
    );
    // Real Nanbeige Q4_K_M & Q8_0 balanced workloads remain F16 at ctx=4,608 and ctx=32,768
    assert_eq!(
        kv::precision(
            true,
            None,
            usable_vram_for_budget(8_439 * MIB, &LoadOptions::default(), 0),
            |t| bytes_for(4_608, t)
        )
        .unwrap(),
        KvPrecision::F16
    );
    assert_eq!(
        kv::precision(
            true,
            None,
            usable_vram_for_budget(7_051 * MIB, &LoadOptions::default(), 0),
            |t| bytes_for(4_608, t)
        )
        .unwrap(),
        KvPrecision::F16
    );
    assert_eq!(
        kv::precision(
            true,
            None,
            usable_vram_for_budget(8_439 * MIB, &LoadOptions::default(), 0),
            |t| bytes_for(32_768, t)
        )
        .unwrap(),
        KvPrecision::F16
    );
    // Exact vs insufficient boundary for F16 at ctx=4,608 (792 MiB exact):
    // free = 792 + 1,152 = 1,944 MiB -> fits F16; free = 1,943 MiB -> steps down to Q8_0 (420.75 MiB)
    let f16_4608 = bytes_for(4_608, KvPrecision::F16);
    assert_eq!(f16_4608, 792 * MIB);
    assert_eq!(
        kv::precision(
            true,
            None,
            usable_vram_for_budget(f16_4608 + 1_152 * MIB, &LoadOptions::default(), 0),
            |t| bytes_for(4_608, t)
        )
        .unwrap(),
        KvPrecision::F16
    );
    assert_eq!(
        kv::precision(
            true,
            None,
            usable_vram_for_budget(f16_4608 + 1_152 * MIB - 1, &LoadOptions::default(), 0),
            |t| bytes_for(4_608, t)
        )
        .unwrap(),
        KvPrecision::Q8_0
    );
}
