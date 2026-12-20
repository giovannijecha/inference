//! Scalar CPU reference helpers for `inkling2_loop` norms, attention residual
//! mixing, causal short convolutions, and loop control gates.

use super::weights::LoopCtrlSub;
use crate::{Result, cpu::Cpu, ops::Ops};

pub(super) fn rms_unweighted(x: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean + eps).sqrt().recip();
    x.iter().map(|v| v * inv).collect()
}

pub(super) fn rms_weighted(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean + eps).sqrt().recip();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

pub(super) fn l2_clip_inplace(v: &mut [f32], clip: f32, eps: f32) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let scale = (clip / (norm + eps)).min(1.0);
    for x in v {
        *x *= scale;
    }
}

pub(super) fn attn_res_mix(
    bank: &[Vec<f32>],
    partial: Option<&[f32]>,
    query: &[f32],
    eps: f32,
) -> Vec<f32> {
    let total = bank.len() + usize::from(partial.is_some());
    let d = query.len();
    let mut keys = Vec::with_capacity(total);
    for b in bank {
        keys.push(rms_unweighted(b, eps));
    }
    if let Some(p) = partial {
        keys.push(rms_unweighted(p, eps));
    }
    if keys.len() == 1 {
        return keys.pop().unwrap();
    }
    let inv_sw = (d as f32).sqrt().recip();
    let logits: Vec<f32> = keys
        .iter()
        .map(|k| query.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * inv_sw)
        .collect();
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut out = vec![0.0f32; d];
    for (k, &e) in keys.iter().zip(&exps) {
        let w = e / sum;
        for (o, &v) in out.iter_mut().zip(k) {
            *o += w * v;
        }
    }
    out
}

pub(super) fn sconv_step(
    x: &[f32],
    state: &mut [f32],
    static_w: &[f32],
    dyn_w: Option<&[f32]>,
    l_cache: usize,
    head_dim: usize,
) -> Vec<f32> {
    let ch = x.len();
    let hist = l_cache - 1;
    let inv = if dyn_w.is_some() {
        (1.0 + 2.0 * l_cache as f32).sqrt().recip()
    } else {
        (1.0 + l_cache as f32).sqrt().recip()
    };
    let mut out = vec![0.0f32; ch];
    for c in 0..ch {
        let h = c.checked_div(head_dim).unwrap_or(0);
        let mut acc = x[c];
        for k in 0..l_cache {
            let lag = hist - k;
            let xv = if lag == 0 {
                x[c]
            } else {
                state[(hist - lag) * ch + c]
            };
            let sw = static_w[c * l_cache + k];
            let dw = dyn_w.map_or(0.0, |dw| dw[h * l_cache + lag]);
            acc += (sw + dw) * xv;
        }
        out[c] = acc * inv;
    }
    for s in 0..hist - 1 {
        state.copy_within((s + 1) * ch..(s + 2) * ch, s * ch);
    }
    state[(hist - 1) * ch..].copy_from_slice(x);
    out
}

pub(super) fn matvec(
    cpu: &Cpu,
    m: &<Cpu as Ops>::Matrix,
    x: &[f32],
    rows: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; rows];
    let xv = x.to_vec();
    cpu.project(m, &xv, &mut out, 1)?;
    Ok(out)
}

pub(super) fn loop_ctrl_apply(
    cpu: &Cpu,
    h: &[f32],
    msg: &[f32],
    sub: &LoopCtrlSub<Cpu>,
    rk: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    let d = h.len();
    let mut cat = rms_unweighted(h, eps);
    cat.extend_from_slice(&rms_unweighted(msg, eps));
    let z = matvec(cpu, &sub.down, &cat, rk)?;
    let f = matvec(cpu, &sub.forget, &z, d)?;
    let g = matvec(cpu, &sub.gain, &z, d)?;
    Ok((0..d)
        .map(|i| (1.0 - f[i].tanh()) * h[i] + g[i].tanh() * msg[i])
        .collect())
}
