//! Binary64 oracle for the tiny fixture. Evaluates the whole prefix in each
//! layer rather than sharing the native engine's kernels or incremental cache.

use super::{HEAD, HIDDEN, KV, LAYERS, QUERY, VOCAB, WIDTH, coefficient, scale};

type Rows = Vec<Vec<f64>>;

pub fn logits(prefix: &[u32]) -> Rows {
    let embedding = weights(1, VOCAB, WIDTH);
    let mut x: Rows = prefix
        .iter()
        .map(|&id| embedding[id as usize].clone())
        .collect();
    for layer in 0..LAYERS {
        let base = 3 + layer as u32 * 11;
        let z = norm(&x, base);
        let q = rotate_heads(&linear(&z, base + 1, QUERY), base + 4);
        let k = rotate_heads(&linear(&z, base + 2, KV), base + 5);
        let v = linear(&z, base + 3, KV);
        residual(
            &mut x,
            linear(&causal_attention(&q, &k, &v), base + 6, WIDTH),
        );

        let z = norm(&x, base + 7);
        let mut gate = linear(&z, base + 8, HIDDEN);
        let up = linear(&z, base + 9, HIDDEN);
        for (gate, up) in gate.iter_mut().zip(up) {
            for (g, u) in gate.iter_mut().zip(up) {
                *g = *g * u / (1.0 + (-*g).exp());
            }
        }
        residual(&mut x, linear(&gate, base + 10, WIDTH));
    }
    apply(&norm(&x, 2), &embedding)
}

fn weights(seed: u32, rows: usize, columns: usize) -> Rows {
    (0..rows)
        .map(|row| {
            (0..columns)
                .map(|col| f64::from(coefficient(seed, row, col)) * f64::from(scale(col)))
                .collect()
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn apply(x: &[Vec<f64>], weights: &[Vec<f64>]) -> Rows {
    x.iter()
        .map(|sample| weights.iter().map(|row| dot(row, sample)).collect())
        .collect()
}

fn linear(x: &[Vec<f64>], seed: u32, rows: usize) -> Rows {
    apply(x, &weights(seed, rows, x[0].len()))
}

fn norm(x: &[Vec<f64>], seed: u32) -> Rows {
    x.iter().map(|row| norm_row(row, seed)).collect()
}

fn norm_row(x: &[f64], seed: u32) -> Vec<f64> {
    let rms = (dot(x, x) / x.len() as f64 + 0.00001).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| v * (0.75 + ((seed as usize + 7 * i) % 17) as f64 / 32.0) / rms)
        .collect()
}

fn rotate_heads(x: &[Vec<f64>], seed: u32) -> Rows {
    let half = HEAD / 2;
    x.iter()
        .enumerate()
        .map(|(t, row)| {
            row.chunks_exact(HEAD)
                .flat_map(|head| {
                    let h = norm_row(head, seed);
                    let rotated: Vec<_> = h[half..]
                        .iter()
                        .map(|v| -*v)
                        .chain(h[..half].iter().copied())
                        .collect();
                    (0..HEAD).map(move |d| {
                        let angle =
                            t as f64 * 10_000.0_f64.powf(-2.0 * (d % half) as f64 / HEAD as f64);
                        h[d] * angle.cos() + rotated[d] * angle.sin()
                    })
                })
                .collect()
        })
        .collect()
}

fn causal_attention(q: &[Vec<f64>], k: &[Vec<f64>], v: &[Vec<f64>]) -> Rows {
    q.iter()
        .enumerate()
        .map(|(t, queries)| {
            let mut joined = Vec::new();
            for (n, query) in queries.chunks_exact(HEAD).enumerate() {
                let from = (n / (QUERY / KV)) * HEAD;
                let end = from + HEAD;
                // Future positions are excluded before the normalization.
                let weights: Vec<_> = k[..=t]
                    .iter()
                    .map(|keys| (dot(query, &keys[from..end]) / (HEAD as f64).sqrt()).exp())
                    .collect();
                let denominator: f64 = weights.iter().sum();
                joined.extend((from..end).map(|i| {
                    weights
                        .iter()
                        .zip(v)
                        .map(|(w, value)| w * value[i])
                        .sum::<f64>()
                        / denominator
                }));
            }
            joined
        })
        .collect()
}

fn residual(x: &mut [Vec<f64>], branch: Rows) {
    for (sample, delta) in x.iter_mut().zip(branch) {
        for (x, v) in sample.iter_mut().zip(delta) {
            *x += v;
        }
    }
}
