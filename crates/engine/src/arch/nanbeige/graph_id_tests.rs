//! Permanent regression tests for B-2: monotonic scratch & KV-pool allocation
//! identity in Nanbeige single-token and batched CUDA Graph caches.

use super::{
    tests::{build_network, synthetic_config},
    workspace::DecodeGraphKey,
};
use crate::{
    CudaCompute, DecodeMode, KvPrecision, LoadOptions,
    cuda::{Cuda, cohort::BatchGraphKey},
    runtime::execution::CudaOut,
};

#[test]
fn b2_graph_keys_reject_equal_address_different_allocation_and_different_pool() {
    // Two distinct allocations (even if CUDA reuses the exact same hidden VA)
    // carry distinct monotonic `scratch_alloc_id`s; resized KV pools carry
    // distinct `pool_alloc_id`s.
    let single_a = DecodeGraphKey {
        splits: 1,
        mode_tag: 2,
        scratch_alloc_id: 11,
        pool_alloc_id: 1,
    };
    let single_same = DecodeGraphKey {
        splits: 1,
        mode_tag: 2,
        scratch_alloc_id: 11,
        pool_alloc_id: 1,
    };
    let single_new_scratch = DecodeGraphKey {
        scratch_alloc_id: 12,
        ..single_a
    };
    let single_new_pool = DecodeGraphKey {
        pool_alloc_id: 2,
        ..single_a
    };
    assert_eq!(single_a, single_same);
    assert_ne!(single_a, single_new_scratch);
    assert_ne!(single_a, single_new_pool);

    let batch_a = BatchGraphKey {
        count: 2,
        splits: 1,
        max_blocks: 64,
        greedy: true,
        scratch_id: 11,
        pool_id: 1,
    };
    let batch_same = BatchGraphKey {
        count: 2,
        splits: 1,
        max_blocks: 64,
        greedy: true,
        scratch_id: 11,
        pool_id: 1,
    };
    let batch_new_scratch = BatchGraphKey {
        scratch_id: 12,
        ..batch_a
    };
    let batch_new_pool = BatchGraphKey {
        pool_id: 2,
        ..batch_a
    };
    assert_eq!(batch_a, batch_same);
    assert_ne!(batch_a, batch_new_scratch);
    assert_ne!(batch_a, batch_new_pool);
}

#[test]
#[ignore = "requires a CUDA device"]
fn b2_single_graph_replays_on_reuse_and_safely_recaptures_on_growth_error_and_peer() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 512;
    let net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        })
        .unwrap();
    let ref_net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            ..Default::default()
        })
        .unwrap();

    let mut w1 = net.workspace(256).unwrap();
    let mut peer = net.workspace(256).unwrap();
    let mut w_ref = ref_net.workspace(256).unwrap();
    let mut peer_ref = ref_net.workspace(256).unwrap();

    let prompt = [1u32, 2, 3, 4];
    net.evaluate_cuda(&prompt, 0, &mut w1, CudaOut::State)
        .unwrap();
    net.evaluate_cuda(&prompt, 0, &mut peer, CudaOut::State)
        .unwrap();
    ref_net
        .evaluate_cuda(&prompt, 0, &mut w_ref, CudaOut::State)
        .unwrap();
    ref_net
        .evaluate_cuda(&prompt, 0, &mut peer_ref, CudaOut::State)
        .unwrap();

    let mut out = vec![0.0f32; cfg.vocab];
    let mut ref_out = vec![0.0f32; cfg.vocab];

    // Step 1: initial capture on scratch #1.
    let g1 = net
        .evaluate_cuda(&[5], 4, &mut w1, CudaOut::Greedy(&mut out))
        .unwrap();
    let r1 = ref_net
        .evaluate_cuda(&[5], 4, &mut w_ref, CudaOut::Greedy(&mut ref_out))
        .unwrap();
    assert_eq!(g1, r1);
    assert_eq!(
        (
            w1.decode_graph_stats.captures,
            w1.decode_graph_stats.replays
        ),
        (1, 0)
    );
    let id_1 = w1.decode_graph.as_ref().unwrap().0.scratch_alloc_id;

    // Peer also captures against the same idle scratch #1 (normal reuse keeps alloc_id).
    let p1 = net
        .evaluate_cuda(&[7], 4, &mut peer, CudaOut::Greedy(&mut out))
        .unwrap();
    let pr1 = ref_net
        .evaluate_cuda(&[7], 4, &mut peer_ref, CudaOut::Greedy(&mut ref_out))
        .unwrap();
    assert_eq!(p1, pr1);
    assert_eq!(peer.decode_graph.as_ref().unwrap().0.scratch_alloc_id, id_1);

    // Step 2: normal lease reuse -> exact replay (no recapture).
    let g2 = net
        .evaluate_cuda(&[6], 5, &mut w1, CudaOut::Greedy(&mut out))
        .unwrap();
    let r2 = ref_net
        .evaluate_cuda(&[6], 5, &mut w_ref, CudaOut::Greedy(&mut ref_out))
        .unwrap();
    assert_eq!(g2, r2);
    assert_eq!(
        (
            w1.decode_graph_stats.captures,
            w1.decode_graph_stats.replays
        ),
        (1, 1)
    );

    // Trigger scratch growth (64 -> 256) via a 150-token prefill on a temporary workspace.
    let mut grower = net.workspace(256).unwrap();
    let long_prompt: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % cfg.vocab as u32).collect();
    net.evaluate_cuda(&long_prompt, 0, &mut grower, CudaOut::State)
        .unwrap();
    drop(grower);
    let id_2 = net
        .shared_scratch
        .lock()
        .unwrap()
        .idle
        .as_ref()
        .unwrap()
        .alloc_id;
    assert_ne!(
        id_2, id_1,
        "scratch growth must mint a new monotonic alloc_id"
    );

    // Step 3: w1 must recapture cleanly on scratch #2 and match reference.
    let g3 = net
        .evaluate_cuda(&[8], 6, &mut w1, CudaOut::Greedy(&mut out))
        .unwrap();
    let r3 = ref_net
        .evaluate_cuda(&[8], 6, &mut w_ref, CudaOut::Greedy(&mut ref_out))
        .unwrap();
    assert_eq!(g3, r3);
    assert_eq!(
        (
            w1.decode_graph_stats.captures,
            w1.decode_graph_stats.replays
        ),
        (2, 1)
    );
    assert_eq!(w1.decode_graph.as_ref().unwrap().0.scratch_alloc_id, id_2);

    // Step 4: trigger a mid-op error in with_scratch (invalid token ID) so scratch #2 is dropped.
    let mut bad_ws = net.workspace(64).unwrap();
    assert!(
        net.evaluate_cuda(&[cfg.vocab as u32 + 3, 1], 0, &mut bad_ws, CudaOut::State)
            .is_err()
    );
    drop(bad_ws);

    // Step 5: both w1 and healthy peer must safely recapture on fresh scratch #3 and match reference.
    let g4 = net
        .evaluate_cuda(&[9], 7, &mut w1, CudaOut::Greedy(&mut out))
        .unwrap();
    let r4 = ref_net
        .evaluate_cuda(&[9], 7, &mut w_ref, CudaOut::Greedy(&mut ref_out))
        .unwrap();
    assert_eq!(g4, r4);
    let id_3 = w1.decode_graph.as_ref().unwrap().0.scratch_alloc_id;
    assert_ne!(
        id_3, id_2,
        "post-error scratch allocation must mint a new alloc_id"
    );
    assert_eq!(
        (
            w1.decode_graph_stats.captures,
            w1.decode_graph_stats.replays
        ),
        (3, 1)
    );

    let p2 = net
        .evaluate_cuda(&[10], 5, &mut peer, CudaOut::Greedy(&mut out))
        .unwrap();
    let pr2 = ref_net
        .evaluate_cuda(&[10], 5, &mut peer_ref, CudaOut::Greedy(&mut ref_out))
        .unwrap();
    assert_eq!(p2, pr2);
    assert_eq!(peer.decode_graph.as_ref().unwrap().0.scratch_alloc_id, id_3);
    assert_eq!(
        (
            peer.decode_graph_stats.captures,
            peer.decode_graph_stats.replays
        ),
        (2, 0)
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn b2_batch_graph_replays_and_safely_recaptures_across_growth_error_and_pool_resize() {
    let mut cfg = synthetic_config(2, false);
    cfg.context = 512;
    let net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            ..Default::default()
        })
        .unwrap();
    let ref_net = build_network(cfg.clone(), Cuda::open(0, CudaCompute::Balanced).unwrap())
        .configure_load_options(LoadOptions {
            kv_precision: Some(KvPrecision::F16),
            max_batch: Some(1),
            ..Default::default()
        })
        .unwrap();

    // 1. Pool #1 (4 blocks): capture on step 1, replay on step 2.
    let mut w1 = net.workspace(64).unwrap();
    let mut w2 = net.workspace(64).unwrap();
    let pool1_id = w1.pool_alloc_id;
    let prompt = [1u32, 2, 3, 4];
    net.evaluate_cuda(&prompt, 0, &mut w1, CudaOut::State)
        .unwrap();
    net.evaluate_cuda(&prompt, 0, &mut w2, CudaOut::State)
        .unwrap();

    let mut o1 = vec![0.0f32; cfg.vocab];
    let mut o2 = vec![0.0f32; cfg.vocab];
    for step in 0..2 {
        let mut works = [&mut *w1, &mut *w2];
        let mut outs = [o1.as_mut_slice(), o2.as_mut_slice()];
        let pos = prompt.len() + step;
        net.evaluate_cuda_batch(
            &[5 + step as u32, 7 + step as u32],
            &[pos, pos],
            &mut works,
            &mut outs,
            &[DecodeMode::Greedy, DecodeMode::Greedy],
        )
        .unwrap();
    }
    {
        let aux = net.batch_aux.lock().unwrap();
        let st = aux.as_ref().unwrap().graph_stats;
        assert_eq!((st.captures, st.replays), (1, 1));
    }

    // 2. Drop Pool #1 workspaces (idle scratch stays alive with identical alloc_id!),
    //    open ctx=256 workspaces (Pool #2: 16 blocks, new pool_alloc_id) while BatchAux
    //    stays live (`max_blocks == 64 >= 16`). Must prune Pool #1 graph and recapture!
    drop((w1, w2));
    let mut w3 = net.workspace(256).unwrap();
    let mut w4 = net.workspace(256).unwrap();
    assert_ne!(
        w3.pool_alloc_id, pool1_id,
        "resized KV pool must mint new pool_alloc_id"
    );
    net.evaluate_cuda(&prompt, 0, &mut w3, CudaOut::State)
        .unwrap();
    net.evaluate_cuda(&prompt, 0, &mut w4, CudaOut::State)
        .unwrap();

    let mut r3 = ref_net.workspace(256).unwrap();
    let mut r4 = ref_net.workspace(256).unwrap();
    ref_net
        .evaluate_cuda(&prompt, 0, &mut r3, CudaOut::State)
        .unwrap();
    ref_net
        .evaluate_cuda(&prompt, 0, &mut r4, CudaOut::State)
        .unwrap();

    let mut ro1 = vec![0.0f32; cfg.vocab];
    let mut ro2 = vec![0.0f32; cfg.vocab];
    let res_pool2 = {
        let mut works = [&mut *w3, &mut *w4];
        let mut outs = [o1.as_mut_slice(), o2.as_mut_slice()];
        net.evaluate_cuda_batch(
            &[5, 7],
            &[prompt.len(), prompt.len()],
            &mut works,
            &mut outs,
            &[DecodeMode::Greedy, DecodeMode::Greedy],
        )
        .unwrap()
    };
    let ref_pool2 = {
        let mut works = [&mut *r3, &mut *r4];
        let mut outs = [ro1.as_mut_slice(), ro2.as_mut_slice()];
        ref_net
            .evaluate_cuda_batch(
                &[5, 7],
                &[prompt.len(), prompt.len()],
                &mut works,
                &mut outs,
                &[DecodeMode::Greedy, DecodeMode::Greedy],
            )
            .unwrap()
    };
    assert_eq!(res_pool2, ref_pool2);
    {
        let aux = net.batch_aux.lock().unwrap();
        let a = aux.as_ref().unwrap();
        assert_eq!((a.graph_stats.captures, a.graph_stats.replays), (2, 1));
        assert_eq!(a.graph_count(), 1, "stale Pool #1 graph must be pruned");
    }

    // 3. Grow scratch (64 -> 256) and trigger an error drop, then verify batch recaptures cleanly.
    let mut grower = net.workspace(256).unwrap();
    let long_p: Vec<u32> = (0..150).map(|i| (i * 3 + 1) % cfg.vocab as u32).collect();
    net.evaluate_cuda(&long_p, 0, &mut grower, CudaOut::State)
        .unwrap();
    drop(grower);
    let res_grown = {
        let mut works = [&mut *w3, &mut *w4];
        let mut outs = [o1.as_mut_slice(), o2.as_mut_slice()];
        net.evaluate_cuda_batch(
            &[6, 8],
            &[prompt.len() + 1, prompt.len() + 1],
            &mut works,
            &mut outs,
            &[DecodeMode::Greedy, DecodeMode::Greedy],
        )
        .unwrap()
    };
    let ref_grown = {
        let mut works = [&mut *r3, &mut *r4];
        let mut outs = [ro1.as_mut_slice(), ro2.as_mut_slice()];
        ref_net
            .evaluate_cuda_batch(
                &[6, 8],
                &[prompt.len() + 1, prompt.len() + 1],
                &mut works,
                &mut outs,
                &[DecodeMode::Greedy, DecodeMode::Greedy],
            )
            .unwrap()
    };
    assert_eq!(res_grown, ref_grown);
    {
        let aux = net.batch_aux.lock().unwrap();
        assert_eq!(aux.as_ref().unwrap().graph_stats.captures, 3);
    }

    // Error drop of scratch -> recapture on step 4 + replay on step 5.
    let mut bad = net.workspace(64).unwrap();
    assert!(
        net.evaluate_cuda(&[cfg.vocab as u32 + 9, 1], 0, &mut bad, CudaOut::State)
            .is_err()
    );
    drop(bad);
    for step in 0..2 {
        let pos = prompt.len() + 2 + step;
        let toks = [9 + step as u32, 11 + step as u32];
        let got = {
            let mut works = [&mut *w3, &mut *w4];
            let mut outs = [o1.as_mut_slice(), o2.as_mut_slice()];
            net.evaluate_cuda_batch(
                &toks,
                &[pos, pos],
                &mut works,
                &mut outs,
                &[DecodeMode::Greedy, DecodeMode::Greedy],
            )
            .unwrap()
        };
        let exp = {
            let mut works = [&mut *r3, &mut *r4];
            let mut outs = [ro1.as_mut_slice(), ro2.as_mut_slice()];
            ref_net
                .evaluate_cuda_batch(
                    &toks,
                    &[pos, pos],
                    &mut works,
                    &mut outs,
                    &[DecodeMode::Greedy, DecodeMode::Greedy],
                )
                .unwrap()
        };
        assert_eq!(got, exp);
    }
    let aux = net.batch_aux.lock().unwrap();
    assert_eq!(
        (
            aux.as_ref().unwrap().graph_stats.captures,
            aux.as_ref().unwrap().graph_stats.replays
        ),
        (4, 2)
    );
}
