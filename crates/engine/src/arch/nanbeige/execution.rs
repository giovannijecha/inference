//! CPU reference forward execution for `nanbeige`.

use super::{weights::Network, workspace::CpuWorkspace};
use crate::{
    Result,
    cpu::Cpu,
    ops::DeviceBackend,
    ops::{Ops, Sequence},
};

impl Network<Cpu> {
    pub(crate) fn execute(
        &self,
        request: crate::runtime::execution::Request<'_>,
        work: &mut CpuWorkspace,
    ) -> Result<Option<u32>> {
        self.evaluate(request.tokens, request.start, work, request.host())?;
        Ok(None)
    }
    pub(crate) fn evaluate(
        &self,
        tokens: &[u32],
        start: usize,
        work: &mut CpuWorkspace,
        mut logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let cfg = &self.config;
        let d = &self.device;
        let _guard = d.enter()?;
        let tile = d.tile_size(work.context);
        for (batch, chunk) in
            crate::runtime::execution::tiles(tokens, start, tile.capacity, tile.partial)
        {
            let count = batch.count;
            let pos = batch.start;
            d.prepare_batch(batch, chunk, &mut work.ids)?;
            let seq = Sequence {
                batch,
                ids: &work.ids,
            };
            d.embedding(
                &self.embedding,
                cfg.width,
                chunk,
                &work.ids,
                &mut work.hidden,
            )?;
            d.rotations(&self.rotations, seq, &mut work.rotations)?;

            for (step, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers) {
                d.norm(
                    &work.hidden,
                    0..count,
                    &layer.attn_norm,
                    cfg.epsilon,
                    &mut work.normed,
                )?;
                d.project_group(
                    [&layer.q, &layer.k, &layer.v],
                    &work.normed,
                    [&mut work.q, &mut work.k, &mut work.v],
                    count,
                )?;

                apply_rope_cpu(
                    &mut work.q,
                    &mut work.k,
                    &work.rotations,
                    cfg.heads.query,
                    cfg.heads.kv,
                    cfg.heads.width,
                    cfg.rotary_dim,
                    count,
                    cfg.rope_interleaved,
                );
                let kv_layer = &mut work.kv[step.logical_layer];
                cpu_gqa_attention(
                    &work.q,
                    &work.k,
                    &work.v,
                    &mut kv_layer.k,
                    &mut kv_layer.v,
                    &mut work.attended,
                    pos,
                    count,
                    cfg.heads,
                );

                d.project(&layer.o, &work.attended, &mut work.branch, count)?;
                d.add_residual_norm(
                    &mut work.hidden,
                    &work.branch,
                    &layer.ffn_norm,
                    cfg.epsilon,
                    (cfg.width, count),
                    &mut work.normed,
                )?;
                d.gated_projection(
                    [&layer.gate, &layer.up],
                    &work.normed,
                    &mut work.gate,
                    &mut work.up,
                    count,
                    count * cfg.hidden,
                )?;
                d.project(&layer.down, &work.gate, &mut work.branch, count)?;
                d.add_residual(&mut work.hidden, &work.branch, count * cfg.width)?;

                if step.is_loop_end && !step.is_final_pass && !cfg.skip_loop_final_norm {
                    d.norm(
                        &work.hidden,
                        0..count,
                        &self.output_norm,
                        cfg.epsilon,
                        &mut work.normed,
                    )?;
                    work.hidden[..count * cfg.width]
                        .copy_from_slice(&work.normed[..count * cfg.width]);
                }
            }

            if pos + count == start + tokens.len()
                && let Some(host) = logits_out.as_deref_mut()
            {
                d.norm(
                    &work.hidden,
                    (count - 1)..count,
                    &self.output_norm,
                    cfg.epsilon,
                    &mut work.normed,
                )?;
                d.logits(&self.output, &work.normed, &mut work.logits, host)?;
                d.read_logits(&work.logits, host)?;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_rope_cpu(
    q: &mut [f32],
    k: &mut [f32],
    rot: &[(f32, f32)],
    num_q: usize,
    num_kv: usize,
    head_dim: usize,
    rotary_dim: usize,
    count: usize,
    interleaved: bool,
) {
    let half = rotary_dim / 2;
    let rotate = |buf: &mut [f32], heads: usize| {
        for t in 0..count {
            let r = &rot[t * half..(t + 1) * half];
            for h in 0..heads {
                let row = &mut buf[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
                for (d, &(s, c)) in r.iter().enumerate() {
                    let (i0, i1) = if interleaved {
                        (2 * d, 2 * d + 1)
                    } else {
                        (d, d + half)
                    };
                    let (a, b) = (row[i0], row[i1]);
                    row[i0] = a * c - b * s;
                    row[i1] = b * c + a * s;
                }
            }
        }
    };
    rotate(q, num_q);
    rotate(k, num_kv);
}

#[allow(clippy::too_many_arguments)]
fn cpu_gqa_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    out: &mut [f32],
    start: usize,
    count: usize,
    heads: crate::ops::Heads,
) {
    let kvw = heads.kv_width();
    let qw = heads.query_width();
    let hd = heads.width;
    let group = heads.query / heads.kv;
    let scale = 1.0 / (hd as f32).sqrt();

    for t in 0..count {
        let pos = start + t;
        k_cache[pos * kvw..(pos + 1) * kvw].copy_from_slice(&k[t * kvw..(t + 1) * kvw]);
        v_cache[pos * kvw..(pos + 1) * kvw].copy_from_slice(&v[t * kvw..(t + 1) * kvw]);
    }

    let mut scores = Vec::new();
    for t in 0..count {
        let pos = start + t;
        let len = pos + 1;
        scores.resize(len, 0.0f32);
        for h in 0..heads.query {
            let kv_h = h / group;
            let q_row = &q[t * qw + h * hd..t * qw + (h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for (s, slot) in scores.iter_mut().enumerate().take(len) {
                let k_row = &k_cache[s * kvw + kv_h * hd..s * kvw + (kv_h + 1) * hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_row[d] * k_row[d];
                }
                let val = dot * scale;
                *slot = val;
                if val > max_s {
                    max_s = val;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores[..len] {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let o_row = &mut out[t * qw + h * hd..t * qw + (h + 1) * hd];
            o_row.fill(0.0);
            for (s, &w) in scores[..len].iter().enumerate() {
                let p = w * inv;
                let v_row = &v_cache[s * kvw + kv_h * hd..s * kvw + (kv_h + 1) * hd];
                for d in 0..hd {
                    o_row[d] += p * v_row[d];
                }
            }
        }
    }
}
