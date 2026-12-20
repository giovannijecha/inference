use super::*;

fn make_tokens(start: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| start + i as u32).collect()
}

#[test]
fn paged_pool_probe_seal_dedup_and_lru_eviction() {
    let mut pool = PagedKvPool::new(4, 2);
    assert_eq!(pool.total_blocks(), 4);
    assert_eq!(pool.available_blocks(), 4);

    // 1. Cold probe on 35 tokens -> 0 hits, leaves pool untouched.
    let prompt_a = make_tokens(100, 35);
    let m0 = pool.probe_prefix(&prompt_a, false);
    assert_eq!(m0.matched_tokens, 0);
    assert!(m0.blocks.is_empty());

    // 2. Allocate & seal 2 full blocks (32 tokens) + 1 mutable tail block (3 tokens).
    let b0 = pool.alloc_block().unwrap();
    let b1 = pool.alloc_block().unwrap();
    let b2 = pool.alloc_block().unwrap();
    let t0: [u32; BLOCK_TOKENS] = prompt_a[0..16].try_into().unwrap();
    let t1: [u32; BLOCK_TOKENS] = prompt_a[16..32].try_into().unwrap();
    let (s0, h0) = pool.seal_block(b0, prefix::ROOT_HASH, &t0, None);
    let (s1, _h1) = pool.seal_block(b1, h0, &t1, None);
    assert_eq!((s0, s1), (b0, b1));
    assert_eq!(pool.active_blocks(), 3);

    // Release sequence A: sealed b0/b1 move to LRU cache; unsealed b2 returns to free list!
    pool.release_blocks(&[s0, s1, b2]);
    assert_eq!(pool.active_blocks(), 0);
    assert_eq!(pool.stats().cached_unreferenced_blocks, 2);
    assert_eq!(pool.stats().free_blocks, 2);

    // 3. Probe prompt sharing first 32 tokens (total 35) -> hits both blocks!
    let mut prompt_b = prompt_a[..32].to_vec();
    prompt_b.extend_from_slice(&[999, 998, 997]);
    let m1 = pool.probe_prefix(&prompt_b, false);
    assert_eq!(m1.matched_tokens, 32);
    assert_eq!(m1.blocks, vec![s0, s1]);
    assert_eq!(pool.active_blocks(), 2);

    // 4. Probe exact 32-token prompt: MUST leave at least 1 token uncached (16 matched).
    let m_exact = pool.probe_prefix(&prompt_a[..32], false);
    assert_eq!(m_exact.matched_tokens, 16);
    assert_eq!(m_exact.blocks, vec![s0]);

    // 5. Concurrent deduplication: allocating a second block for identical t0 deduplicates to s0.
    let dup = pool.alloc_block().unwrap();
    let (canon, _) = pool.seal_block(dup, prefix::ROOT_HASH, &t0, None);
    assert_eq!(canon, s0);

    // Release everything.
    pool.release_blocks(&m1.blocks);
    pool.release_blocks(&m_exact.blocks);
    pool.release_block(canon);
    assert_eq!(pool.active_blocks(), 0);
    assert_eq!(pool.available_blocks(), 4);

    // 6. Exhaust all 4 blocks -> forces LRU eviction of s0 then s1.
    let mut held = Vec::new();
    for _ in 0..4 {
        held.push(pool.alloc_block().unwrap());
    }
    assert!(pool.alloc_block().is_none());
    assert_eq!(pool.stats().evictions, 2);
    pool.release_blocks(&held);
    assert_eq!(pool.available_blocks(), 4);
}

#[test]
fn hybrid_recurrent_checkpoints_bound_prefix_matching_and_reclaim_slots() {
    let mut pool = PagedKvPool::new(4, 1);
    let prompt = make_tokens(500, 40);
    let b0 = pool.alloc_block().unwrap();
    let b1 = pool.alloc_block().unwrap();
    let slot0 = pool.alloc_recurrent_slot().unwrap();
    let t0: [u32; BLOCK_TOKENS] = prompt[0..16].try_into().unwrap();
    let t1: [u32; BLOCK_TOKENS] = prompt[16..32].try_into().unwrap();
    let (s0, h0) = pool.seal_block(b0, prefix::ROOT_HASH, &t0, Some(slot0));
    // b1 has NO recurrent checkpoint attached.
    let (s1, _h1) = pool.seal_block(b1, h0, &t1, None);
    pool.release_blocks(&[s0, s1]);

    // When `require_recurrent == true`, match stops at s0 (16 tokens) with slot0!
    let m = pool.probe_prefix(&prompt, true);
    assert_eq!(m.matched_tokens, 16);
    assert_eq!(m.blocks, vec![s0]);
    assert_eq!(m.last_recurrent_slot, Some(slot0));
    pool.release_blocks(&m.blocks);

    // Allocating a recurrent slot when pool has 0 free slots evicts s0 and reclaims slot0!
    let reclaimed = pool.alloc_recurrent_slot().unwrap();
    assert_eq!(reclaimed, slot0);
}

#[test]
fn heterogeneous_pool_geometry_computes_exact_layer_budgets() {
    let layers = [
        LayerPoolKind::GatedDeltaNet {
            conv_dim: 6144,
            conv_kernel: 4,
            num_v_heads: 32,
            key_head_dim: 128,
            value_head_dim: 128,
        },
        LayerPoolKind::FullGqa {
            kv_heads: 4,
            head_dim: 256,
            precision: KvPrecision::F16,
        },
        LayerPoolKind::SlidingGqa {
            kv_heads: 4,
            head_dim: 128,
            window: 256,
            precision: KvPrecision::Q8_0,
        },
    ];
    let geom = PoolGeometry::from_layers(&layers);
    assert_eq!(
        (
            geom.full_kv_layers,
            geom.sliding_kv_layers,
            geom.recurrent_layers
        ),
        (1, 1, 1)
    );
    assert_eq!(layers[2].sliding_ring_blocks(), Some(17));
    assert_eq!(layers[1].kv_block_bytes(), 16 * 2 * 1024 * 2);
    assert!(geom.recurrent_slot_bytes_total > 2 * 1024 * 1024);
}
