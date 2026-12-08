use super::{Point, Row, begin, finish};
use crate::{
    CpuConfig, CpuKernel, CudaCompute,
    cpu::Cpu,
    cuda::Cuda,
    gguf::Gguf,
    mellum::{
        Network,
        config::{EXPERTS, LAYERS, VOCAB, WIDTH},
        routing::RoutedOps,
    },
    ops::{Ops, WeightType},
};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::Path,
};

const WATCH: [usize; 12] = [0, 1, 16, 31, 32, 96, 409, 410, 433, 933, 934, 959];
const CROSS: [usize; 4] = [0, 410, 934, 959];
type Key = (usize, usize, Point);

fn map(rows: Vec<Row>) -> BTreeMap<Key, Vec<f32>> {
    let mut mapped = BTreeMap::new();
    for row in rows {
        assert!(
            mapped
                .insert((row.position, row.layer, row.point), row.values)
                .is_none()
        );
    }
    assert_eq!(mapped.len(), WATCH.len() * LAYERS * 7);
    mapped
}

fn run_cpu(model: &Path, ids: &[u32]) -> BTreeMap<Key, Vec<f32>> {
    let device = Cpu::configured(CpuConfig {
        kernel: CpuKernel::Avx2Packed,
        threads: 24,
        affinity: None,
    })
    .unwrap();
    let network = Network::load(Gguf::open(model).unwrap(), VOCAB, device).unwrap();
    let mut work = network.workspace(8192).unwrap();
    begin(&WATCH);
    network.evaluate(ids, 0, &mut work, None, false).unwrap();
    map(finish())
}

fn router_weights(model: &Path) -> Vec<Vec<u8>> {
    let mut gguf = Gguf::open(model).unwrap();
    (0..LAYERS)
        .map(|layer| {
            let name = format!("blk.{layer}.ffn_gate_inp.weight");
            let (kind, bytes) = gguf.matrix_data(&name, WIDTH, EXPERTS).unwrap();
            assert_eq!(kind, WeightType::F32);
            assert_eq!(bytes.len(), WIDTH * EXPERTS * 4);
            bytes
        })
        .collect()
}

fn cpu_scores(weights: &[u8], hidden: &[f32]) -> Vec<f32> {
    assert_eq!(hidden.len(), WIDTH);
    weights
        .chunks_exact(WIDTH * 4)
        .map(|row| {
            row.chunks_exact(4)
                .zip(hidden)
                .fold(0.0_f32, |sum, (bytes, &value)| {
                    sum + f32::from_le_bytes(bytes.try_into().unwrap()) * value
                })
        })
        .collect()
}

fn gpu_scores(
    network: &Network<Cuda>,
    layer: usize,
    hidden: &[f32],
    count: usize,
    row: usize,
    serial: bool,
) -> Vec<f32> {
    assert!(row < count);
    let _guard = network.device().enter().unwrap();
    Cuda::set_encoded_diagnostic_sum(if serial { 2 } else { 0 }, 64);
    let mut repeated = Vec::with_capacity(WIDTH * count);
    for _ in 0..count {
        repeated.extend_from_slice(hidden);
    }
    let input = network.device().vector(repeated).unwrap();
    let mut output = network.device().scratch(EXPERTS * count).unwrap();
    network
        .device()
        .project_rows(
            &network.stage.layers[layer].router,
            &input,
            &mut output,
            count,
        )
        .unwrap();
    let scores = network
        .device()
        .diagnostic_router_scores(&output, EXPERTS * count)
        .unwrap();
    Cuda::set_encoded_diagnostic_sum(0, 0xff);
    scores[row * EXPERTS..(row + 1) * EXPERTS].to_vec()
}

fn difference(left: &[f32], right: &[f32]) -> (f32, usize) {
    assert_eq!(left.len(), right.len());
    let mut maximum = 0.0_f32;
    let mut bits = 0;
    for (&a, &b) in left.iter().zip(right) {
        assert!(a.is_finite() && b.is_finite());
        maximum = maximum.max((a - b).abs());
        bits += usize::from(a.to_bits() != b.to_bits());
    }
    (maximum, bits)
}

fn top_eight(scores: &[f32]) -> [u8; 8] {
    let mut ids: [u8; EXPERTS] = std::array::from_fn(|i| i as u8);
    ids.sort_by(|&a, &b| {
        scores[b as usize]
            .partial_cmp(&scores[a as usize])
            .unwrap()
            .then(a.cmp(&b))
    });
    ids[..8].try_into().unwrap()
}

fn write_rows(output: &Path, label: &str, rows: &BTreeMap<Key, Vec<f32>>) {
    let mut file = BufWriter::new(
        fs::File::create_new(output.join(format!("{label}-router-rows.bin"))).unwrap(),
    );
    file.write_all(b"M04ATTR1").unwrap();
    for (&(position, layer, point), values) in rows {
        if !matches!(point, Point::RouterInput | Point::RouterScores) {
            continue;
        }
        file.write_all(&(position as u16).to_le_bytes()).unwrap();
        file.write_all(&[layer as u8, point as u8]).unwrap();
        file.write_all(&(values.len() as u16).to_le_bytes())
            .unwrap();
        for value in values {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
    }
}

#[test]
#[ignore = "requires verified Q4 GGUF and exclusive CPU/GPU model slot"]
fn q4_router_hidden_and_same_input_cross_projection() {
    let model = std::env::var("INFERENCE_Q4_MODEL").expect("pinned Q4 model path");
    let manifest = std::env::var("INFERENCE_ROUTE_MANIFEST").expect("sealed 1056-token manifest");
    let output = std::env::var("INFERENCE_ATTRIBUTION_OUTPUT").expect("fresh output directory");
    let raw = fs::read_to_string(manifest).unwrap();
    let ids: Vec<u32> = raw
        .lines()
        .nth(3)
        .unwrap()
        .split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect();
    assert_eq!(ids.len(), 1057);
    let output = Path::new(&output);
    fs::create_dir(output).unwrap();
    let model = Path::new(&model);

    let cpu = run_cpu(model, &ids[..960]);
    let weights = router_weights(model);
    let gpu_network = Network::load(
        Gguf::open(model).unwrap(),
        VOCAB,
        Cuda::open(0, CudaCompute::F32).unwrap(),
    )
    .unwrap();
    let mut work = gpu_network.workspace(8192).unwrap();
    begin(&WATCH);
    gpu_network
        .evaluate(&ids[..960], 0, &mut work, None, false)
        .unwrap();
    let gpu = map(finish());
    write_rows(output, "cpu", &cpu);
    write_rows(output, "cuda", &gpu);

    let mut stages = BufWriter::new(fs::File::create_new(output.join("stages.tsv")).unwrap());
    writeln!(stages, "position\tlayer\tpoint\tmax_abs\tbit_differences").unwrap();
    for (&key, reference) in &cpu {
        let actual = gpu.get(&key).expect("matching CUDA stage");
        let (maximum, bits) = difference(reference, actual);
        writeln!(
            stages,
            "{}\t{}\t{}\t{maximum:.9}\t{bits}",
            key.0,
            key.1,
            key.2.name()
        )
        .unwrap();
    }
    assert_eq!(cpu.len(), gpu.len());

    let mut cross = BufWriter::new(fs::File::create_new(output.join("cross.tsv")).unwrap());
    writeln!(cross, "position\tlayer\tcpu_replay_bits\tgpu_replay_bits\ttotal_abs\tinput_abs\tbatch_dot_abs\tserial_dot_abs\tgpu_top8_diff\tinput_top8_diff\tbatch_top8_diff\tserial_top8_diff").unwrap();
    for position in CROSS {
        for layer in 0..LAYERS {
            let key = (position, layer, Point::RouterInput);
            let cpu_hidden = &cpu[&key];
            let gpu_hidden = &gpu[&key];
            let cpu_actual = &cpu[&(position, layer, Point::RouterScores)];
            let gpu_actual = &gpu[&(position, layer, Point::RouterScores)];
            let cpu_on_cpu = cpu_scores(&weights[layer], cpu_hidden);
            let cpu_on_gpu = cpu_scores(&weights[layer], gpu_hidden);
            let gpu_batch_on_cpu =
                gpu_scores(&gpu_network, layer, cpu_hidden, 32, position % 32, false);
            let gpu_batch_on_gpu =
                gpu_scores(&gpu_network, layer, gpu_hidden, 32, position % 32, false);
            let gpu_serial_on_cpu = gpu_scores(&gpu_network, layer, cpu_hidden, 1, 0, true);
            let replay_bits = difference(cpu_actual, &cpu_on_cpu).1;
            let gpu_replay_bits = difference(gpu_actual, &gpu_batch_on_gpu).1;
            let total = difference(cpu_actual, gpu_actual).0;
            let input = difference(&cpu_on_cpu, &cpu_on_gpu).0;
            let batch_dot = difference(&cpu_on_cpu, &gpu_batch_on_cpu).0;
            let serial_dot = difference(&cpu_on_cpu, &gpu_serial_on_cpu).0;
            let expected = top_eight(cpu_actual);
            let changed = |scores: &[f32]| usize::from(top_eight(scores) != expected);
            writeln!(cross, "{position}\t{layer}\t{replay_bits}\t{gpu_replay_bits}\t{total:.9}\t{input:.9}\t{batch_dot:.9}\t{serial_dot:.9}\t{}\t{}\t{}\t{}",
                changed(gpu_actual), changed(&cpu_on_gpu), changed(&gpu_batch_on_cpu), changed(&gpu_serial_on_cpu)).unwrap();
        }
    }
    drop(cross);
    drop(stages);
    for position in WATCH {
        let first = cpu.iter().find_map(|(&key, reference)| {
            (key.0 == position && difference(reference, &gpu[&key]).1 != 0).then_some(key)
        });
        println!("position={position} first_observed_bit_difference={first:?}");
    }
    println!(
        "captured_positions={} layers={} cross_positions={} complete=true",
        WATCH.len(),
        LAYERS,
        CROSS.len()
    );
}
