//! Test-only trained CPU 64K oracle; ordinary CPU admission stays at 32K.

use super::{
    attention::winner,
    difference,
    input::{fingerprint, ids_for},
    save_row, saved_prefix_for,
};
use crate::{CpuConfig, CpuKernel, cpu::Cpu, gguf::Gguf, lfm3::Network, ops::Ops};
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

struct Restore;
impl Drop for Restore {
    fn drop(&mut self) {
        Cpu::set_test_packed_context_64k(false);
    }
}

#[test]
fn packed_64k_override_keeps_product_admission() {
    let cpu = Cpu::serial(CpuKernel::Avx2Packed);
    assert_eq!(cpu.verified_context_limit(), 32_768);
    {
        Cpu::set_test_packed_context_64k(true);
        let _restore = Restore;
        assert_eq!(cpu.verified_context_limit(), 65_536);
    }
    assert_eq!(cpu.verified_context_limit(), 32_768);
}

fn save_capture(dir: &Path, ids: &[u32], first: &[f32], last: &[f32], winners: &[u32]) {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!(
        "{}-avx2-packed_24-{:016x}.bin",
        ids.len(),
        fingerprint(ids)
    ));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    let mut output = BufWriter::new(file);
    output.write_all(b"M04LFM1\0").unwrap();
    output.write_all(&(ids.len() as u32).to_le_bytes()).unwrap();
    output.write_all(&fingerprint(ids).to_le_bytes()).unwrap();
    for row in [first, last] {
        output.write_all(&(row.len() as u32).to_le_bytes()).unwrap();
        for &value in row {
            output.write_all(&value.to_bits().to_le_bytes()).unwrap();
        }
    }
    output
        .write_all(&(winners.len() as u32).to_le_bytes())
        .unwrap();
    for &id in winners {
        output.write_all(&id.to_le_bytes()).unwrap();
    }
    output.flush().unwrap();
}

#[test]
#[ignore = "requires pinned LFM3 Q8 GGUF and a monitored long CPU slot"]
fn packed_cpu_64k_oracle() {
    let model = std::env::var("INFERENCE_LFM_MODEL").expect("pinned LFM model path");
    let output = std::env::var("INFERENCE_LFM_ORACLE_DIR").expect("private oracle output");
    let checkpoint = std::env::var("INFERENCE_LFM_CPU_32K_ANCHOR").expect("saved 32K anchor");
    let path = Path::new(&model);
    let tokenizer = crate::Tokenizer::from_gguf(path).unwrap();
    let ids = ids_for(&tokenizer, 65_536);
    assert_eq!(fingerprint(&ids[..32_768]), 0xe7bb_6729_8dc1_0bfe);
    Cpu::set_test_packed_context_64k(true);
    let _restore = Restore;
    let started = Instant::now();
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
        "cpu64_load_ms={:.1}",
        started.elapsed().as_secs_f64() * 1000.0
    );
    assert_eq!(net.context_limit(), 65_536);
    eprintln!(
        "cpu64_reserved_host_bytes={}",
        net.session_memory(65_536, false).host
    );
    let mut work = net.workspace(65_536).unwrap();
    let evaluated = Instant::now();
    net.evaluate(&ids[..32_703], 0, &mut work, None, false)
        .unwrap();
    let mut checkpoint_logits = vec![0.0; 128_000];
    net.evaluate(
        &ids[32_703..32_704],
        32_703,
        &mut work,
        Some(&mut checkpoint_logits),
        false,
    )
    .unwrap();
    assert!(checkpoint_logits.iter().all(|value| value.is_finite()));
    save_row(
        Path::new(&output),
        32_704,
        "packed-cpu-checkpoint",
        &checkpoint_logits,
    );
    let known = saved_prefix_for(Path::new(&checkpoint), 32_768);
    let delta = difference(&checkpoint_logits, &known);
    eprintln!(
        "cpu64_checkpoint_32k_ms={:.1} delta={delta:?}",
        evaluated.elapsed().as_secs_f64() * 1000.0
    );
    assert!(
        checkpoint_logits
            .iter()
            .zip(&known)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
    );
    net.evaluate(&ids[32_704..65_471], 32_704, &mut work, None, false)
        .unwrap();
    let mut first = vec![0.0; 128_000];
    net.evaluate(
        &ids[65_471..65_472],
        65_471,
        &mut work,
        Some(&mut first),
        false,
    )
    .unwrap();
    let prefix_ms = evaluated.elapsed().as_secs_f64() * 1000.0;
    let mut winners = vec![winner(&first)];
    let mut last = vec![0.0; 128_000];
    let tail = Instant::now();
    for (offset, &token) in ids[65_472..].iter().enumerate() {
        net.evaluate(&[token], 65_472 + offset, &mut work, Some(&mut last), false)
            .unwrap();
        winners.push(winner(&last));
    }
    assert_eq!(winners.len(), 65);
    save_capture(Path::new(&output), &ids, &first, &last, &winners);
    eprintln!(
        "cpu64_prefix_ms={prefix_ms:.1} tail_ms={:.1} first_winner={} last_winner={}",
        tail.elapsed().as_secs_f64() * 1000.0,
        winners[0],
        winners[64]
    );
}
