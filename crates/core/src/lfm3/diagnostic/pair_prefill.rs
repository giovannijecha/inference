//! Test-only LFM3 CPU packed attention A/B/B/A. Integrate after source handoff.

use super::input::{fingerprint, ids_for};
use super::save_row;
use crate::{
    CpuConfig, CpuKernel,
    cpu::{Cpu, set_pair_probe},
    gguf::Gguf,
    lfm3::Network,
};
use std::{path::Path, time::Instant};

struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        set_pair_probe(false);
    }
}

#[test]
#[ignore = "requires pinned LFM3 Q8 GGUF and exclusive monitored CPU slot"]
fn packed_attention_pair_prefill_abba() {
    let model = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let output = std::env::var("INFERENCE_LFM_PAIR_OUTPUT").expect("private output directory");
    let capacity = std::env::var("INFERENCE_LFM_PAIR_CAPACITY")
        .expect("4K or 8K")
        .parse::<usize>()
        .unwrap();
    assert!(matches!(capacity, 4096 | 8192));
    let path = Path::new(&model);
    let ids = ids_for(&crate::Tokenizer::from_gguf(path).unwrap(), 8192);
    let ids = &ids[..capacity];
    eprintln!(
        "pair_prefill_capacity={capacity} input_fingerprint={:016x}",
        fingerprint(ids)
    );
    let loaded = Instant::now();
    let net = Network::load(
        Gguf::open(path).unwrap(),
        128_000,
        Cpu::configured(CpuConfig {
            kernel: CpuKernel::Avx2Packed,
            threads: 24,
            affinity: None,
        })
        .unwrap(),
    )
    .unwrap();
    eprintln!(
        "pair_prefill_load_ms={:.1}",
        loaded.elapsed().as_secs_f64() * 1000.0
    );
    eprintln!(
        "pair_prefill_reserved_host_bytes={}",
        net.session_memory(capacity, false).host
    );
    let _restore = Restore;
    let mut baseline: Option<Vec<f32>> = None;
    for (index, pair) in [false, true, true, false].into_iter().enumerate() {
        set_pair_probe(pair);
        let allocation = Instant::now();
        let mut work = net.workspace(capacity).unwrap();
        let workspace_ms = allocation.elapsed().as_secs_f64() * 1000.0;
        let mut logits = vec![0.0; 128_000];
        let started = Instant::now();
        net.evaluate(ids, 0, &mut work, Some(&mut logits), false)
            .unwrap();
        let prefill_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert!(logits.iter().all(|value| value.is_finite()));
        if let Some(expected) = &baseline {
            for (at, (&actual, &expected)) in logits.iter().zip(expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "arm {index}, logit {at}"
                );
            }
        } else {
            baseline = Some(logits.clone());
        }
        eprintln!(
            "pair_prefill_arm={index} pair={pair} workspace_ms={workspace_ms:.1} prefill_ms={prefill_ms:.1} logits={}",
            logits.len()
        );
        save_row(
            Path::new(&output),
            capacity,
            &format!("cpu-attention-pair-{index}"),
            &logits,
        );
        drop(work);
    }
}
