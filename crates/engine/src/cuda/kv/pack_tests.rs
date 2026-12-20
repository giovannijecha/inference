//! Permanent CUDA hardware tests for grouped `kv::Stack` backing allocations
//! and live device-reserve enforcement.

use std::collections::BTreeSet;

use super::pack::{KV_SLICE_ALIGN, allocate_grouped_arenas_bounded};
use super::{Stack, set_extra_reserve_for_test, verify_live_reserve};
use crate::{
    CudaCompute, KvPrecision, LoadOptions,
    cuda::{
        Cuda,
        attention::paged::{PagedKvArena, PagedKvStorage},
        device::buffer::Buffer,
    },
    ops::{Heads, Ops},
    runtime::placement::window,
};

fn inkling_heads() -> Heads {
    Heads {
        query: 24,
        kv: 8,
        width: 128,
    }
}

fn nanbeige_heads() -> Heads {
    Heads {
        query: 32,
        kv: 8,
        width: 128,
    }
}

fn for_each_plane<'a>(arenas: &'a [PagedKvArena], mut f: impl FnMut(usize, usize, &'a Buffer)) {
    for (layer_idx, arena) in arenas.iter().enumerate() {
        match &arena.storage {
            PagedKvStorage::F32 { k_arena, v_arena } | PagedKvStorage::F16 { k_arena, v_arena } => {
                f(layer_idx, 0, k_arena);
                f(layer_idx, 1, v_arena);
            }
            PagedKvStorage::Q8 { k_q, k_s, v_q, v_s }
            | PagedKvStorage::Q4 { k_q, k_s, v_q, v_s } => {
                f(layer_idx, 0, k_q);
                f(layer_idx, 1, k_s);
                f(layer_idx, 2, v_q);
                f(layer_idx, 3, v_s);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA device"]
fn cuda_kv_stack_grouped_reads_writes_all_planes_and_cross_slab_sentinels() {
    let cuda = Cuda::open(0, CudaCompute::F32).unwrap();
    let _g = cuda.enter().unwrap();
    let h = Heads {
        query: 4,
        kv: 2,
        width: 64,
    };

    for prec in [
        KvPrecision::F32,
        KvPrecision::F16,
        KvPrecision::Q8_0,
        KvPrecision::Q4_0,
    ] {
        let arenas = allocate_grouped_arenas_bounded(&cuda, 5, h, 3, prec, 16 << 10).unwrap();
        assert_eq!(arenas.len(), 5);

        let mut owners = BTreeSet::new();
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let mut expected_bytes: Vec<Vec<u8>> = Vec::new();

        for_each_plane(&arenas, |layer, plane, buf| {
            assert_eq!(buf.pointer() % KV_SLICE_ALIGN as u64, 0);
            owners.insert(buf.owner_id());
            ranges.push((buf.pointer(), buf.pointer() + buf.bytes() as u64));
            let tag = ((layer * 7 + plane * 31 + 13) & 0xff) as u8;
            let mut data = vec![tag; buf.bytes()];
            data[0] = (layer as u8).wrapping_add(0xA0);
            let last = data.len() - 1;
            data[last] = (plane as u8).wrapping_add(0x50);
            buf.upload_bytes_at(0, &data).unwrap();
            expected_bytes.push(data);
        });

        assert!(owners.len() >= 2, "expected multi-slab split for {prec:?}");
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            assert!(
                w[0].1 <= w[1].0,
                "overlapping KV plane views: {:?} vs {:?}",
                w[0],
                w[1]
            );
        }

        let mut idx = 0usize;
        for_each_plane(&arenas, |_, _, buf| {
            let mut got = vec![0u8; buf.bytes()];
            buf.download_bytes_at(0, &mut got).unwrap();
            assert_eq!(got, expected_bytes[idx]);
            idx += 1;
        });
    }

    let slab = Buffer::new(&cuda.context, 1024, false).unwrap();
    assert!(slab.slice_bytes_aligned(0, 0, 256).is_err());
    assert!(slab.slice_bytes_aligned(128, 256, 256).is_err());
    assert!(slab.slice_bytes_aligned(768, 512, 256).is_err());
    assert!(
        slab.slice_bytes_aligned(usize::MAX - 255, 512, 256)
            .is_err()
    );
    let odd_len = slab.slice_bytes_aligned(256, 300, 256).unwrap();
    assert_eq!(odd_len.bytes(), 300);
}

#[test]
#[ignore = "requires CUDA device"]
fn cuda_kv_stack_lifetime_accounting_and_single_release_on_last_view() {
    let cuda = Cuda::open(0, CudaCompute::F32).unwrap();
    let _g = cuda.enter().unwrap();
    drop(Buffer::new(&cuda.context, 4 << 20, true).unwrap());
    cuda.synchronize().unwrap();
    let m0 = cuda.memory().unwrap();

    let mut stack = Stack::allocate(&cuda, 7, inkling_heads(), 32, KvPrecision::F32).unwrap();
    cuda.synchronize().unwrap();
    let m1 = cuda.memory().unwrap();

    let mut owners = BTreeSet::new();
    let mut sum_plane_bytes = 0usize;
    for_each_plane(&stack.arenas, |_, _, b| {
        owners.insert(b.owner_id());
        sum_plane_bytes += b.bytes();
    });
    assert_eq!(
        owners.len(),
        1,
        "7 layers must share 1 physical backing slab"
    );
    assert_eq!(m1.allocated - m0.allocated, sum_plane_bytes);

    let last_k = match &stack.arenas[6].storage {
        PagedKvStorage::F32 { k_arena, .. } => k_arena,
        _ => unreachable!(),
    };
    let sentinel = vec![0x5Au8; 4096];
    last_k.upload_bytes_at(0, &sentinel).unwrap();

    stack.arenas.drain(0..6);
    cuda.synchronize().unwrap();
    let m_mid = cuda.memory().unwrap();
    assert_eq!(
        m_mid.allocated, m1.allocated,
        "physical slab must remain accounted until last view drops"
    );
    let mut readback = vec![0u8; 4096];
    match &stack.arenas[0].storage {
        PagedKvStorage::F32 { k_arena, .. } => k_arena.download_bytes_at(0, &mut readback).unwrap(),
        _ => unreachable!(),
    }
    assert_eq!(readback, sentinel);

    drop(stack);
    cuda.synchronize().unwrap();
    let m2 = cuda.memory().unwrap();
    assert_eq!(m2.allocated, m0.allocated);
    assert_eq!(m2.free, m0.free);
}

#[test]
#[ignore = "requires CUDA device"]
fn cuda_kv_stack_reduces_allocations_on_r5a_inkling_and_nanbeige_shapes() {
    let cuda = Cuda::open(0, CudaCompute::F32).unwrap();
    let _g = cuda.enter().unwrap();
    drop(Buffer::new(&cuda.context, 16 << 20, true).unwrap());
    cuda.synchronize().unwrap();

    let cases = [
        (
            "strict_win_40x68_f32",
            40,
            68,
            inkling_heads(),
            KvPrecision::F32,
            1,
        ),
        (
            "bal_win_40x96_f16",
            40,
            96,
            inkling_heads(),
            KvPrecision::F16,
            1,
        ),
        (
            "strict_glob_8x334_f32",
            8,
            334,
            inkling_heads(),
            KvPrecision::F32,
            1,
        ),
        (
            "bal_glob_8x332_f16",
            8,
            332,
            inkling_heads(),
            KvPrecision::F16,
            1,
        ),
        (
            "synth_2_25m_40x36_f32",
            40,
            36,
            inkling_heads(),
            KvPrecision::F32,
            1,
        ),
        (
            "nanbeige_32x288_f16",
            32,
            288,
            nanbeige_heads(),
            KvPrecision::F16,
            2,
        ),
        (
            "win_40x96_q8",
            40,
            96,
            inkling_heads(),
            KvPrecision::Q8_0,
            1,
        ),
        (
            "win_40x96_q4",
            40,
            96,
            inkling_heads(),
            KvPrecision::Q4_0,
            1,
        ),
    ];

    for (name, layers, blocks, heads, prec, expected_owners) in cases {
        cuda.synchronize().unwrap();
        let m0 = cuda.memory().unwrap();
        assert!(m0.free >= 4 << 30, "need >= 4 GiB free VRAM");
        let stack = Stack::allocate(&cuda, layers, heads, blocks, prec).unwrap();
        cuda.synchronize().unwrap();
        let m1 = cuda.memory().unwrap();
        assert!(m1.free >= window::DRIVER_HEADROOM);

        let mut owners = BTreeSet::new();
        for_each_plane(&stack.arenas, |_, _, b| {
            assert_eq!(b.pointer() % KV_SLICE_ALIGN as u64, 0);
            owners.insert(b.owner_id());
        });
        assert_eq!(owners.len(), expected_owners, "{name}: owner count");

        drop(stack);
        cuda.synchronize().unwrap();
        let m2 = cuda.memory().unwrap();
        assert_eq!(m2.allocated, m0.allocated, "{name}: leaked tracked alloc");
        assert_eq!(m2.free, m0.free, "{name}: leaked device free memory");
    }
}

#[test]
#[ignore = "requires CUDA device"]
fn cuda_live_reserve_guard_rejects_caps_and_simulated_shortfall() {
    let cuda = Cuda::open(0, CudaCompute::F32).unwrap();
    let _g = cuda.enter().unwrap();
    drop(Buffer::new(&cuda.context, 4 << 20, true).unwrap());
    cuda.synchronize().unwrap();

    let m0 = cuda.memory().unwrap();
    let opts = LoadOptions {
        resident_vram_bytes: Some(m0.allocated.saturating_add(16)),
        ..Default::default()
    };
    assert!(verify_live_reserve(&cuda, &opts, m0.free, window::DRIVER_HEADROOM, 32).is_err());

    let opts_budget = LoadOptions {
        vram_budget_bytes: Some(1 << 20),
        ..Default::default()
    };
    let tmp = Buffer::new(&cuda.context, 4 << 20, false).unwrap();
    assert!(verify_live_reserve(&cuda, &opts_budget, m0.free, window::DRIVER_HEADROOM, 0).is_err());
    drop(tmp);
    cuda.synchronize().unwrap();

    set_extra_reserve_for_test(m0.free);
    let err = verify_live_reserve(
        &cuda,
        &LoadOptions::default(),
        m0.free,
        window::DRIVER_HEADROOM,
        0,
    );
    set_extra_reserve_for_test(0);
    assert!(err.is_err());
    assert!(
        verify_live_reserve(
            &cuda,
            &LoadOptions::default(),
            m0.free,
            window::DRIVER_HEADROOM,
            0
        )
        .is_ok()
    );
}
