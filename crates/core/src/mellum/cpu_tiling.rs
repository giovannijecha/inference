//! Test-only packed Q8 row reuse across wider routed prefill tiles.

use super::{
    Network,
    config::VOCAB,
    routing::{RoutedOps, set_cpu_tile_probe},
};
use crate::{
    CpuConfig, CpuKernel,
    cpu::{Cpu, Projection},
    gguf::Gguf,
    ops::{Ops, WeightType},
};
use std::{fs, path::Path, time::Instant};

struct TileReset;

impl Drop for TileReset {
    fn drop(&mut self) {
        set_cpu_tile_probe(128);
    }
}

#[test]
fn packed_q8_256_rows_match_two_128_tiles_and_scalar_bits() {
    if !CpuKernel::Avx2Packed.is_available()
        || std::thread::available_parallelism().is_ok_and(|n| n.get() < 2)
    {
        return;
    }
    let d = Cpu::configured(CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads: 2,
        affinity: None,
    })
    .unwrap();
    assert_eq!(d.routed_tile(1024), 128);
    let _reset = TileReset;
    set_cpu_tile_probe(256);
    assert_eq!(d.routed_tile(1024), 256);
    assert_eq!(d.routed_tile(192), 192);

    const ROWS: usize = 97;
    const COLUMNS: usize = 96;
    let mut state = 0x5729_4105_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    let mut raw = Vec::new();
    for row in 0..ROWS {
        for block in 0..COLUMNS / 32 {
            let scale = [0x3800_u16, 0x3400, 0x2c00][(row + block) % 3];
            raw.extend(scale.to_le_bytes());
            raw.extend((0..32).map(|_| next()));
        }
    }
    let matrix = d
        .matrix(WeightType::Q8_0, COLUMNS, ROWS, raw.clone())
        .unwrap();
    let scalar = Cpu::serial(CpuKernel::Scalar)
        .matrix(WeightType::Q8_0, COLUMNS, ROWS, raw)
        .unwrap();
    for count in [129, 255, 256] {
        let input = (0..count * COLUMNS)
            .map(|_| (next() as i8 as f32) / 73.0)
            .collect::<Vec<_>>();
        let mut wide = vec![0.0; count * ROWS];
        d.project_varied(&mut [Projection {
            matrix: &matrix,
            input: &input,
            output: &mut wide,
            count,
        }])
        .unwrap();
        let mut split = vec![0.0; count * ROWS];
        for (x, y) in input
            .chunks(COLUMNS * 128)
            .zip(split.chunks_mut(ROWS * 128))
        {
            d.project_varied(&mut [Projection {
                matrix: &matrix,
                input: x,
                output: y,
                count: x.len() / COLUMNS,
            }])
            .unwrap();
        }
        let mut reference = vec![0.0; count * ROWS];
        for (x, y) in input
            .chunks_exact(COLUMNS)
            .zip(reference.chunks_exact_mut(ROWS))
        {
            scalar.project(x, y);
        }
        assert!(
            wide.iter()
                .zip(&split)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            wide.iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
#[ignore = "requires pinned Mellum Q8 GGUF, raw IDs and exclusive CPU slot"]
fn trained_q8_tile_128_256_full_logits_abba() {
    if !CpuKernel::Avx2Packed.is_available() {
        return;
    }
    let model = std::env::var("INFERENCE_MELLUM_Q8_GGUF").unwrap();
    let raw = fs::read_to_string(std::env::var("INFERENCE_MELLUM_RAW4032").unwrap()).unwrap();
    let fields = raw.trim_end().split('\t').collect::<Vec<_>>();
    assert_eq!(fields.len(), 3);
    let ids = fields[2]
        .split_whitespace()
        .take(512)
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(ids.len(), 512);
    let device = Cpu::configured(CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads: 24,
        affinity: None,
    })
    .unwrap();
    let net = Network::load(Gguf::open(Path::new(&model)).unwrap(), VOCAB, device).unwrap();
    let _reset = TileReset;
    for count in [32, 512] {
        let mut reference = Vec::new();
        for (run, tile) in [128, 256, 256, 128].into_iter().enumerate() {
            set_cpu_tile_probe(tile);
            let bound = net.session_memory(1024, false).host;
            assert!(bound <= 512 << 20, "Mellum CPU tile workspace bound");
            let mut work = net.workspace(1024).unwrap();
            let mut logits = vec![0.0; VOCAB];
            let started = Instant::now();
            net.evaluate(&ids[..count], 0, &mut work, Some(&mut logits), false)
                .unwrap();
            let elapsed = started.elapsed().as_micros();
            assert!(logits.iter().all(|value| value.is_finite()));
            let bits = logits
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            if reference.is_empty() {
                reference = bits;
            } else {
                assert!(
                    bits == reference,
                    "Mellum Q8 logits differ at {count}/{run}"
                );
            }
            eprintln!(
                "mellum_cpu_tile count={count} run={run} tile={tile} eval_us={elapsed} workspace_bound={bound}"
            );
        }
    }
}
