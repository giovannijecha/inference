//! Test-only route signatures for a fixed populated-context corpus.

use super::{config::EXPERTS, routing::RoutedOps};
use crate::{Error, Result};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

static LIMIT: AtomicUsize = AtomicUsize::new(0);
static RECORDS: Mutex<Vec<Record>> = Mutex::new(Vec::new());
static FROZEN: Mutex<Option<Vec<Record>>> = Mutex::new(None);
static FROZEN_ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
struct Record {
    position: usize,
    layer: usize,
    ids: [u8; 9],
    selected: [u8; 8],
    weights: [f32; 8],
    margin: f32,
    eighth: f32,
    ninth: f32,
}

fn begin(limit: usize) {
    let mut records = RECORDS.lock().expect("route trace lock");
    assert_eq!(LIMIT.load(Ordering::Relaxed), 0);
    records.clear();
    LIMIT.store(limit, Ordering::Release);
}

fn finish() -> Vec<Record> {
    LIMIT.store(0, Ordering::Release);
    let mut records = RECORDS.lock().expect("route trace lock");
    std::mem::take(&mut *records)
}

pub(crate) fn frozen_enabled() -> bool {
    FROZEN_ACTIVE.load(Ordering::Acquire)
}

fn begin_frozen(records: &[Record]) {
    let mut frozen = FROZEN.lock().expect("frozen routes lock");
    assert!(frozen.is_none());
    *frozen = Some(records.to_vec());
    FROZEN_ACTIVE.store(true, Ordering::Release);
}

fn finish_frozen() {
    FROZEN_ACTIVE.store(false, Ordering::Release);
    *FROZEN.lock().expect("frozen routes lock") = None;
}

pub(super) fn apply_frozen<D: RoutedOps>(
    device: &D,
    router: &mut D::Buffer,
    layer: usize,
    position: usize,
    count: usize,
) -> Result<()> {
    if !frozen_enabled() {
        return Ok(());
    }
    let frozen = FROZEN.lock().expect("frozen routes lock");
    let records = frozen.as_ref().expect("active frozen routes");
    let mut encoded = vec![0.0; count * EXPERTS];
    for row in 0..count {
        let token = position + row;
        let record = records
            .get(token * 28 + layer)
            .expect("frozen route position");
        assert_eq!((record.position, record.layer), (token, layer));
        for slot in 0..8 {
            encoded[row * EXPERTS + slot] = f32::from(record.selected[slot]);
            encoded[row * EXPERTS + 8 + slot] = record.weights[slot];
        }
    }
    device.diagnostic_override_routes(router, &encoded)
}

pub(super) fn capture<D: RoutedOps>(
    device: &D,
    router: &D::Buffer,
    layer: usize,
    position: usize,
    count: usize,
) -> Result<()> {
    let limit = LIMIT.load(Ordering::Acquire);
    if limit == 0 || position >= limit {
        return Ok(());
    }
    let scores = device.diagnostic_router_scores(router, count * EXPERTS)?;
    let mut records = RECORDS.lock().expect("route trace lock");
    for (row_index, row) in scores.chunks_exact(EXPERTS).enumerate() {
        let token = position + row_index;
        if token >= limit {
            break;
        }
        if row.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid("non-finite route trace score"));
        }
        let mut ranked: [u8; EXPERTS] = std::array::from_fn(|i| i as u8);
        ranked.sort_by(|&a, &b| {
            row[b as usize]
                .partial_cmp(&row[a as usize])
                .expect("finite router score")
                .then(a.cmp(&b))
        });
        let ids = ranked[..9].try_into().expect("nine route IDs");
        let mut probabilities = row.to_vec();
        let routes = super::routing::select(&mut probabilities)?;
        let selected = routes.map(|(id, _)| id as u8);
        let weights = routes.map(|(_, weight)| weight);
        let eighth = row[ranked[7] as usize];
        let ninth = row[ranked[8] as usize];
        records.push(Record {
            position: token,
            layer,
            ids,
            selected,
            weights,
            margin: eighth - ninth,
            eighth,
            ninth,
        });
    }
    Ok(())
}

pub(super) fn capture_selected<D: RoutedOps>(
    device: &D,
    router: &D::Buffer,
    layer: usize,
    position: usize,
    count: usize,
) -> Result<()> {
    let limit = LIMIT.load(Ordering::Acquire);
    if limit == 0 || position >= limit {
        return Ok(());
    }
    let Some(selected) = device.diagnostic_selected_routes(router, count)? else {
        return Ok(());
    };
    let mut records = RECORDS.lock().expect("route trace lock");
    for (row, (ids, weights)) in selected.into_iter().enumerate() {
        let token = position + row;
        if token >= limit {
            break;
        }
        let record = records
            .iter_mut()
            .rev()
            .find(|record| record.position == token && record.layer == layer)
            .expect("raw route record before selected IDs");
        record.selected = ids;
        record.weights = weights;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
mod combined;
#[cfg(feature = "cuda")]
mod cutoffs;

#[cfg(feature = "cuda")]
mod tests {
    use super::*;
    use crate::{
        CpuConfig, CpuKernel, CudaCompute,
        cpu::Cpu,
        cuda::Cuda,
        gguf::Gguf,
        mellum::{Network, config::VOCAB},
    };
    use std::{
        fs,
        io::{BufWriter, Write},
        path::Path,
    };

    fn run<D: RoutedOps>(model: &Path, ids: &[u32], device: D) -> Vec<Record> {
        let network = Network::load(Gguf::open(model).unwrap(), VOCAB, device).unwrap();
        let mut work = network.workspace(8192).unwrap();
        begin(ids.len());
        network.evaluate(ids, 0, &mut work, None, false).unwrap();
        let mut records = finish();
        records.sort_by_key(|record| (record.position, record.layer));
        assert_eq!(records.len(), ids.len() * 28);
        records
    }

    pub(super) fn write_trace(path: &Path, records: &[Record]) {
        let mut out = BufWriter::new(fs::File::create_new(path).unwrap());
        out.write_all(b"M04ROUT2").unwrap();
        out.write_all(&(records.len() as u32).to_le_bytes())
            .unwrap();
        for record in records {
            out.write_all(&u16::try_from(record.position).unwrap().to_le_bytes())
                .unwrap();
            out.write_all(&[u8::try_from(record.layer).unwrap()])
                .unwrap();
            out.write_all(&record.ids).unwrap();
            out.write_all(&record.selected).unwrap();
            for value in [record.margin, record.eighth, record.ninth] {
                out.write_all(&value.to_le_bytes()).unwrap();
            }
        }
    }

    pub(super) fn run_anchor<D: RoutedOps>(
        model: &Path,
        ids: &[u32],
        device: D,
    ) -> (Vec<Record>, Vec<f32>) {
        let network = Network::load(Gguf::open(model).unwrap(), VOCAB, device).unwrap();
        let mut work = network.workspace(8192).unwrap();
        let mut logits = vec![0.0; VOCAB];
        begin(ids.len());
        network
            .evaluate(ids, 0, &mut work, Some(&mut logits), false)
            .unwrap();
        let mut records = finish();
        records.sort_by_key(|record| (record.position, record.layer));
        assert_eq!(records.len(), ids.len() * 28);
        (records, logits)
    }

    pub(super) fn write_logits(path: &Path, logits: &[f32]) {
        let mut out = BufWriter::new(fs::File::create_new(path).unwrap());
        for value in logits {
            out.write_all(&value.to_le_bytes()).unwrap();
        }
    }

    pub(super) fn log_difference(label: &str, reference: &[f32], actual: &[f32]) {
        let mut maximum = 0.0_f32;
        let mut at = 0;
        let mut above = 0;
        for (index, (&cpu, &gpu)) in reference.iter().zip(actual).enumerate() {
            let error = (cpu - gpu).abs();
            if error > maximum {
                maximum = error;
                at = index;
            }
            above += usize::from(error > 1e-4);
        }
        let winner = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        println!(
            "{label} max_abs={maximum} index={at} above_1e-4={above} cpu_id={} gpu_id={}",
            winner(reference),
            winner(actual)
        );
    }

    #[test]
    #[ignore = "requires verified Q4 GGUF, 1056-token manifest and exclusive model slot"]
    fn q4_first_1056_route_signatures() {
        let model = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
        let manifest =
            std::env::var("INFERENCE_ROUTE_MANIFEST").expect("sealed 1056-token manifest");
        let output = std::env::var("INFERENCE_ROUTE_OUTPUT").expect("fresh output directory");
        let raw = fs::read_to_string(manifest).unwrap();
        let mut lines = raw.lines();
        assert_eq!(lines.next(), Some("M04REF1"));
        assert_eq!(lines.next(), Some("1 15"));
        let header = lines.next().unwrap();
        assert!(header.starts_with("raw-tiles-1056 1057 15 8192"));
        let ids: Vec<u32> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|id| id.parse().unwrap())
            .collect();
        assert_eq!(ids.len(), 1057);
        fs::create_dir(&output).unwrap();
        let model = Path::new(&model);
        let threads = std::env::var("INFERENCE_ROUTE_THREADS")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(24);
        let cpu = run(
            model,
            &ids[..1056],
            Cpu::configured(CpuConfig {
                kernel: CpuKernel::Avx2Packed,
                threads,
                affinity: None,
            })
            .unwrap(),
        );
        write_trace(&Path::new(&output).join("CPU-ROUTES.bin"), &cpu);
        let gpu = run(
            model,
            &ids[..1056],
            Cuda::open(0, CudaCompute::F32).unwrap(),
        );
        write_trace(&Path::new(&output).join("CUDA-ROUTES.bin"), &gpu);
        let mut mismatches = 0;
        let mut raw_mismatches = 0;
        let mut cpu_selection_vs_raw = 0;
        let mut gpu_selection_vs_raw = 0;
        let mut first = None;
        let mut max_margin_delta = 0.0_f32;
        let mut max_weight_delta = 0.0_f32;
        let mut max_margin_at = (0, 0);
        let mut near_ties = 0;
        for (reference, actual) in cpu.iter().zip(&gpu) {
            assert_eq!(
                (reference.position, reference.layer),
                (actual.position, actual.layer)
            );
            let margin_delta = (reference.margin - actual.margin).abs();
            for (&cpu_weight, &gpu_weight) in reference.weights.iter().zip(&actual.weights) {
                max_weight_delta = max_weight_delta.max((cpu_weight - gpu_weight).abs());
            }
            if margin_delta > max_margin_delta {
                max_margin_delta = margin_delta;
                max_margin_at = (reference.position, reference.layer);
            }
            near_ties += usize::from(reference.margin.min(actual.margin) <= 1e-4);
            raw_mismatches += usize::from(reference.ids[..8] != actual.ids[..8]);
            cpu_selection_vs_raw += usize::from(reference.selected[..] != reference.ids[..8]);
            gpu_selection_vs_raw += usize::from(actual.selected[..] != actual.ids[..8]);
            if reference.selected != actual.selected {
                mismatches += 1;
                first.get_or_insert((*reference, *actual));
                println!(
                    "switch position={} layer={} cpu={:?} gpu={:?} cpu_margin={} gpu_margin={}",
                    reference.position,
                    reference.layer,
                    reference.selected,
                    actual.selected,
                    reference.margin,
                    actual.margin
                );
            }
        }
        println!(
            "records={} actual_route_mismatches={mismatches} raw_route_mismatches={raw_mismatches} cpu_selection_vs_raw={cpu_selection_vs_raw} gpu_selection_vs_raw={gpu_selection_vs_raw} near_ties={near_ties} max_margin_delta={max_margin_delta} max_margin_at={max_margin_at:?} max_weight_delta={max_weight_delta}",
            cpu.len()
        );
        if let Some((reference, actual)) = first {
            println!(
                "first_switch position={} layer={} cpu_selected={:?} gpu_selected={:?} cpu_top9={:?} gpu_top9={:?} cpu_margin={} gpu_margin={}",
                reference.position,
                reference.layer,
                reference.selected,
                actual.selected,
                reference.ids,
                actual.ids,
                reference.margin,
                actual.margin
            );
        }
    }

    #[test]
    #[ignore = "requires verified Q4 GGUF, 1056-token manifest and exclusive model slot"]
    fn q4_cpu_routes_frozen_at_960() {
        let model = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
        let manifest =
            std::env::var("INFERENCE_ROUTE_MANIFEST").expect("sealed 1056-token manifest");
        let output = std::env::var("INFERENCE_ROUTE_OUTPUT").expect("fresh output directory");
        let raw = fs::read_to_string(manifest).unwrap();
        let ids: Vec<u32> = raw
            .lines()
            .nth(3)
            .unwrap()
            .split_whitespace()
            .map(|id| id.parse().unwrap())
            .collect();
        assert_eq!(ids.len(), 1057);
        fs::create_dir(&output).unwrap();
        let output = Path::new(&output);
        let model = Path::new(&model);
        let cpu = run_anchor(
            model,
            &ids[..960],
            Cpu::configured(CpuConfig {
                kernel: CpuKernel::Avx2Packed,
                threads: 24,
                affinity: None,
            })
            .unwrap(),
        );
        write_logits(&output.join("CPU-960.f32"), &cpu.1);
        let baseline = run_anchor(model, &ids[..960], Cuda::open(0, CudaCompute::F32).unwrap());
        write_logits(&output.join("CUDA-BASE-960.f32"), &baseline.1);
        begin_frozen(&cpu.0);
        let frozen = run_anchor(model, &ids[..960], Cuda::open(0, CudaCompute::F32).unwrap());
        finish_frozen();
        write_logits(&output.join("CUDA-FROZEN-960.f32"), &frozen.1);
        let forced_ids = cpu
            .0
            .iter()
            .zip(&frozen.0)
            .filter(|(a, b)| a.selected != b.selected)
            .count();
        let forced_weights = cpu
            .0
            .iter()
            .zip(&frozen.0)
            .filter(|(a, b)| {
                a.weights
                    .iter()
                    .zip(&b.weights)
                    .any(|(x, y)| x.to_bits() != y.to_bits())
            })
            .count();
        assert_eq!((forced_ids, forced_weights), (0, 0));
        println!(
            "frozen_route_id_mismatches={forced_ids} frozen_weight_mismatches={forced_weights}"
        );
        log_difference("baseline_960", &cpu.1, &baseline.1);
        log_difference("frozen_960", &cpu.1, &frozen.1);
    }
}
