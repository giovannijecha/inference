//! Binary64 full-prefix oracle for the generated LFM3 tri-hybrid checkpoint.
//! It does not use native kernels, incremental state, or decoded GGUF tensors.

use super::{HEAD, HIDDEN, KV, QUERY, VOCAB, WIDTH, coefficient, scale};

type Rows = Vec<Vec<f64>>;

pub fn logits(prefix: &[u32]) -> Rows {
    let embedding = weights(1, VOCAB, WIDTH);
    let mut state: Rows = prefix
        .iter()
        .map(|&id| embedding[id as usize].clone())
        .collect();
    for layer in 0..3 {
        let seed = 3 + layer * 17;
        let input = normalize(&state, seed);
        let mixer = if layer == 0 {
            convolution(&input, seed)
        } else {
            attention(&input, seed, layer == 2)
        };
        add(&mut state, normalize(&mixer, seed + 1));

        let input = normalize(&state, seed + 2);
        let mut gate = linear(&input, seed + 4, HIDDEN);
        let up = linear(&input, seed + 5, HIDDEN);
        for (gate_row, up_row) in gate.iter_mut().zip(up) {
            for (g, u) in gate_row.iter_mut().zip(up_row) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
        }
        let ffn = linear(&gate, seed + 6, WIDTH);
        add(&mut state, normalize(&ffn, seed + 3));
    }
    project(&normalize(&state, 2), &embedding)
}

fn weights(seed: u32, rows: usize, columns: usize) -> Rows {
    (0..rows)
        .map(|row| {
            (0..columns)
                .map(|column| f64::from(coefficient(seed, row, column)) * f64::from(scale(column)))
                .collect()
        })
        .collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn project(input: &[Vec<f64>], matrix: &[Vec<f64>]) -> Rows {
    input
        .iter()
        .map(|row| matrix.iter().map(|weights| dot(row, weights)).collect())
        .collect()
}

fn linear(input: &[Vec<f64>], seed: u32, rows: usize) -> Rows {
    project(input, &weights(seed, rows, input[0].len()))
}

fn normalize(input: &[Vec<f64>], seed: u32) -> Rows {
    input
        .iter()
        .map(|row| {
            let denominator = (dot(row, row) / row.len() as f64 + 1e-5).sqrt();
            row.iter()
                .enumerate()
                .map(|(column, value)| {
                    value * (0.75 + ((seed as usize + 7 * column) % 17) as f64 / 32.0) / denominator
                })
                .collect()
        })
        .collect()
}

fn normalize_heads(rows: &mut Rows, seed: u32) {
    for row in rows {
        for head in row.chunks_exact_mut(HEAD) {
            let denominator = (dot(head, head) / HEAD as f64 + 1e-5).sqrt();
            for (column, value) in head.iter_mut().enumerate() {
                *value *= (0.75 + ((seed as usize + 7 * column) % 17) as f64 / 32.0) / denominator;
            }
        }
    }
}

fn add(state: &mut Rows, branch: Rows) {
    for (row, delta) in state.iter_mut().zip(branch) {
        for (value, change) in row.iter_mut().zip(delta) {
            *value += change;
        }
    }
}

fn convolution(input: &Rows, seed: u32) -> Rows {
    let packed = linear(input, seed + 7, 3 * WIDTH);
    let filters = weights(seed + 8, WIDTH, 3);
    let mut mixed = vec![vec![0.0; WIDTH]; input.len()];
    for time in 0..input.len() {
        for (channel, filter) in filters.iter().enumerate() {
            let mut value = 0.0;
            for (tap, &coefficient) in filter.iter().enumerate() {
                if let Some(position) = (time + tap + 1).checked_sub(3) {
                    value += coefficient
                        * packed[position][channel]
                        * packed[position][2 * WIDTH + channel];
                }
            }
            mixed[time][channel] = value * packed[time][WIDTH + channel];
        }
    }
    linear(&mixed, seed + 9, WIDTH)
}

fn rotate(rows: &mut Rows, base: f64, factor: bool) {
    for (time, row) in rows.iter_mut().enumerate() {
        for head in row.chunks_exact_mut(HEAD) {
            for pair in 0..HEAD / 2 {
                let mut frequency = base.powf(-2.0 * pair as f64 / HEAD as f64);
                if factor && pair >= HEAD / 4 {
                    frequency /= f64::from(1e30_f32);
                }
                let angle = time as f64 * frequency;
                let (sine, cosine) = angle.sin_cos();
                let left = head[pair];
                let right = head[pair + HEAD / 2];
                head[pair] = left * cosine - right * sine;
                head[pair + HEAD / 2] = right * cosine + left * sine;
            }
        }
    }
}

fn attention(input: &Rows, seed: u32, sliding: bool) -> Rows {
    let mut queries = linear(input, seed + 7, QUERY);
    let mut keys = linear(input, seed + 8, KV);
    let values = linear(input, seed + 9, KV);
    let gates = linear(input, seed + 12, QUERY / HEAD);
    normalize_heads(&mut queries, seed + 10);
    normalize_heads(&mut keys, seed + 11);
    let base = if sliding { 100.0 } else { 10_000.0 };
    rotate(&mut queries, base, !sliding);
    rotate(&mut keys, base, !sliding);

    let mut mixed = vec![vec![0.0; QUERY]; input.len()];
    for time in 0..input.len() {
        let first = if sliding {
            (time + 1).saturating_sub(2)
        } else {
            0
        };
        for head in 0..QUERY / HEAD {
            let kv_head = head / (QUERY / KV);
            let q = &queries[time][head * HEAD..(head + 1) * HEAD];
            let scores: Vec<_> = (first..=time)
                .map(|past| {
                    dot(q, &keys[past][kv_head * HEAD..(kv_head + 1) * HEAD]) / (HEAD as f64).sqrt()
                })
                .collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probabilities: Vec<_> =
                scores.iter().map(|score| (score - maximum).exp()).collect();
            let total: f64 = probabilities.iter().sum();
            let gate = 1.0 / (1.0 + (-gates[time][head]).exp());
            for channel in 0..HEAD {
                let attended: f64 = (first..=time)
                    .zip(&probabilities)
                    .map(|(past, probability)| probability * values[past][kv_head * HEAD + channel])
                    .sum();
                mixed[time][head * HEAD + channel] = gate * attended / total;
            }
        }
    }
    linear(&mixed, seed + 13, WIDTH)
}
