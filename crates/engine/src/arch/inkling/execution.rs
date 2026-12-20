//! Exact CPU scalar reference forward pass for `inkling2_loop`.

use super::{
    cpu_ops::{
        attn_res_mix, l2_clip_inplace, loop_ctrl_apply, matvec, rms_unweighted, rms_weighted,
        sconv_step,
    },
    weights::{AttnNorms, ExpertStore, Network},
    workspace::CpuWorkspace,
};
use crate::{Error, Result, cpu::Cpu, ops::Ops};

impl Network<Cpu> {
    pub(crate) fn execute(
        &self,
        request: crate::runtime::execution::Request<'_>,
        work: &mut CpuWorkspace,
    ) -> Result<Option<u32>> {
        self.forward(request.tokens, work, request.logits)?;
        Ok(None)
    }
    pub(crate) fn workspace(&self, context: usize) -> Result<Box<CpuWorkspace>> {
        CpuWorkspace::new(&self.config, context).map(Box::new)
    }

    pub(crate) fn forward(
        &self,
        tokens: &[u32],
        work: &mut CpuWorkspace,
        logits: &mut [f32],
    ) -> Result<()> {
        if tokens.is_empty() || work.position + tokens.len() > work.context {
            return Err(Error::invalid("inkling2_loop CPU forward out of bounds"));
        }
        let cfg = &self.config;
        let d = cfg.width;
        #[allow(irrefutable_let_patterns)]
        let ExpertStore::Cpu(experts) = &self.experts else {
            return Err(Error::invalid("missing CPU experts"));
        };

        for (step_idx, &tok) in tokens.iter().enumerate() {
            let pos = work.position;
            let mut emb = vec![0.0f32; d];
            self.device.ids(1)?;
            self.device.prepare_batch(
                crate::ops::Batch {
                    start: pos,
                    count: 1,
                },
                &[tok],
                &mut (),
            )?;
            self.device
                .embedding(&self.embedding, d, &[tok], &(), &mut emb)?;
            let h0 = rms_weighted(&emb, &self.embedding_norm, cfg.epsilon);

            let mut banks: Vec<Vec<f32>> = vec![h0.clone()];
            let mut partial: Option<Vec<f32>> = None;
            let mut prev_pass: Option<Vec<Vec<f32>>> = None;
            let prelude_len = cfg.prelude_banks();

            for (sched, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers) {
                let logical = sched.logical_layer;
                let phys = sched.physical_layer;
                if sched.loop_pass.is_some_and(|p| p > 0) && phys == cfg.loop_spec.start() {
                    prev_pass = Some(banks[prelude_len..].to_vec());
                    banks.truncate(prelude_len);
                    partial = None;
                }
                if phys == cfg.loop_spec.end() {
                    prev_pass = None;
                }

                let st = &mut work.layers[logical];
                let has_msg = prev_pass.is_some() && layer.loop_ctrl.is_some();

                // 1. Attention inputs via AttnRes
                let (mut q_in, mut k_in, mut v_in) = if layer.is_global {
                    let rq = layer.attn_res_query.as_ref().unwrap();
                    (
                        attn_res_mix(&banks, partial.as_deref(), &rq[0..d], cfg.epsilon),
                        attn_res_mix(&banks, partial.as_deref(), &rq[d..2 * d], cfg.epsilon),
                        attn_res_mix(&banks, partial.as_deref(), &rq[2 * d..3 * d], cfg.epsilon),
                    )
                } else if phys == 0 {
                    (h0.clone(), h0.clone(), h0.clone())
                } else {
                    let rq = layer.attn_res_query.as_ref().unwrap();
                    let s = attn_res_mix(&banks, partial.as_deref(), rq, cfg.epsilon);
                    (s.clone(), s.clone(), s)
                };

                // 2. Loop message injection
                if has_msg {
                    let pb = prev_pass.as_ref().unwrap();
                    let lc = layer.loop_ctrl.as_ref().unwrap();
                    let mq = &lc.msg_query;
                    let msg_q = attn_res_mix(pb, None, &mq[0..d], cfg.epsilon);
                    let msg_k = attn_res_mix(pb, None, &mq[d..2 * d], cfg.epsilon);
                    let msg_v = attn_res_mix(pb, None, &mq[2 * d..3 * d], cfg.epsilon);
                    q_in = loop_ctrl_apply(
                        &self.device,
                        &q_in,
                        &msg_q,
                        &lc.q,
                        cfg.loop_gate_rank,
                        cfg.epsilon,
                    )?;
                    k_in = loop_ctrl_apply(
                        &self.device,
                        &k_in,
                        &msg_k,
                        &lc.k,
                        cfg.loop_gate_rank,
                        cfg.epsilon,
                    )?;
                    v_in = loop_ctrl_apply(
                        &self.device,
                        &v_in,
                        &msg_v,
                        &lc.v,
                        cfg.loop_gate_rank,
                        cfg.epsilon,
                    )?;
                }

                // 3. Input norms
                let (qn, kn, vn) = match &layer.attn_norms {
                    AttnNorms::Shared(w) => (
                        rms_weighted(&q_in, w, cfg.epsilon),
                        rms_weighted(&k_in, w, cfg.epsilon),
                        rms_weighted(&v_in, w, cfg.epsilon),
                    ),
                    AttnNorms::Separate { q, k, v } => (
                        rms_weighted(&q_in, q, cfg.epsilon),
                        rms_weighted(&k_in, k, cfg.epsilon),
                        rms_weighted(&v_in, v, cfg.epsilon),
                    ),
                };

                // 4. Projections + K/V short conv
                let q_w = cfg.heads.query_width();
                let kv_w = cfg.heads.kv_width();
                let mut q = matvec(&self.device, &layer.wq, &qn, q_w)?;
                let k_raw = matvec(&self.device, &layer.wk, &kn, kv_w)?;
                let v_raw = matvec(&self.device, &layer.wv, &vn, kv_w)?;
                let mut rel = matvec(&self.device, &layer.wrel, &qn, cfg.heads.query * cfg.d_rel)?;
                let gate = matvec(&self.device, &layer.wgate, &qn, q_w)?;
                let sink = matvec(&self.device, &layer.wsink, &qn, cfg.heads.query)?;

                let (mut k, mut v) = if layer.is_global {
                    let kd = matvec(
                        &self.device,
                        layer.k_conv_proj.as_ref().unwrap(),
                        &kn,
                        cfg.heads.kv * cfg.l_cache,
                    )?;
                    let vd = matvec(
                        &self.device,
                        layer.v_conv_proj.as_ref().unwrap(),
                        &vn,
                        cfg.heads.kv * cfg.l_cache,
                    )?;
                    (
                        sconv_step(
                            &k_raw,
                            &mut st.k_conv,
                            &layer.k_conv,
                            Some(&kd),
                            cfg.l_cache,
                            cfg.heads.width,
                        ),
                        sconv_step(
                            &v_raw,
                            &mut st.v_conv,
                            &layer.v_conv,
                            Some(&vd),
                            cfg.l_cache,
                            cfg.heads.width,
                        ),
                    )
                } else {
                    (
                        sconv_step(&k_raw, &mut st.k_conv, &layer.k_conv, None, cfg.l_cache, 0),
                        sconv_step(&v_raw, &mut st.v_conv, &layer.v_conv, None, cfg.l_cache, 0),
                    )
                };

                // 5. Per-head Q/rel clip + tau, K clip, V RMSNorm
                let hd = cfg.heads.width;
                let dr = cfg.d_rel;
                let tau = if layer.is_global {
                    let ratio = (pos + 1) as f32 / cfg.log_scale_floor as f32;
                    if ratio > 1.0 {
                        1.0 + cfg.log_scale_alpha * ratio.ln()
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };
                for h in 0..cfg.heads.query {
                    for j in 0..hd {
                        q[h * hd + j] *= layer.q_clip[h * hd + j];
                    }
                    l2_clip_inplace(&mut q[h * hd..(h + 1) * hd], cfg.qk_clip, cfg.epsilon);
                    for j in 0..hd {
                        q[h * hd + j] *= tau;
                    }
                    for j in 0..dr {
                        rel[h * dr + j] *= layer.rel_clip[h * dr + j];
                    }
                    l2_clip_inplace(&mut rel[h * dr..(h + 1) * dr], cfg.rel_clip, cfg.epsilon);
                    for j in 0..dr {
                        rel[h * dr + j] *= tau;
                    }
                }
                for h in 0..cfg.heads.kv {
                    l2_clip_inplace(&mut k[h * hd..(h + 1) * hd], cfg.qk_clip, cfg.epsilon);
                    let vn_h = rms_unweighted(&v[h * hd..(h + 1) * hd], cfg.epsilon);
                    v[h * hd..(h + 1) * hd].copy_from_slice(&vn_h);
                }

                // 6. Store KV (ring-wrapped if window) & causal attention with relative bias + sink
                let slot = if layer.is_global {
                    pos
                } else {
                    pos % cfg.window.min(work.context)
                };
                st.k_cache[slot * kv_w..(slot + 1) * kv_w].copy_from_slice(&k);
                st.v_cache[slot * kv_w..(slot + 1) * kv_w].copy_from_slice(&v);

                let first = if layer.is_global {
                    0
                } else {
                    (pos + 1).saturating_sub(cfg.window)
                };
                let gqa = cfg.heads.query / cfg.heads.kv;
                let scale = (hd as f32).sqrt().recip();
                let re = cfg.rel_extent_for(phys);
                let mut attn_out = vec![0.0f32; q_w];
                for h in 0..cfg.heads.query {
                    let kvh = h / gqa;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let rh = &rel[h * dr..(h + 1) * dr];
                    let mut mx = sink[h];
                    let mut scores = Vec::with_capacity(pos + 1 - first);
                    for kt in first..=pos {
                        let ks = if layer.is_global {
                            kt
                        } else {
                            kt % cfg.window.min(work.context)
                        };
                        let kh = &st.k_cache[ks * kv_w + kvh * hd..ks * kv_w + (kvh + 1) * hd];
                        let mut s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        let dist = pos - kt;
                        if dist < re {
                            let rb = &layer.rel_bias[dist * dr..(dist + 1) * dr];
                            s += rh.iter().zip(rb).map(|(a, b)| a * b).sum::<f32>();
                        }
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let mut denom = (sink[h] - mx).exp();
                    let exps: Vec<f32> = scores
                        .iter()
                        .map(|&s| {
                            let e = (s - mx).exp();
                            denom += e;
                            e
                        })
                        .collect();
                    for (idx, &e) in exps.iter().enumerate() {
                        let kt = first + idx;
                        let vs = if layer.is_global {
                            kt
                        } else {
                            kt % cfg.window.min(work.context)
                        };
                        let vh = &st.v_cache[vs * kv_w + kvh * hd..vs * kv_w + (kvh + 1) * hd];
                        let w = e / denom;
                        for j in 0..hd {
                            attn_out[h * hd + j] += w * vh[j];
                        }
                    }
                    for j in 0..hd {
                        attn_out[h * hd + j] /= 1.0 + (-gate[h * hd + j]).exp();
                    }
                }
                let attn_proj = matvec(&self.device, &layer.wo, &attn_out, d)?;
                let attn_post = sconv_step(
                    &attn_proj,
                    &mut st.attn_post_conv,
                    &layer.attn_post_conv,
                    None,
                    cfg.l_cache,
                    0,
                );
                match &mut partial {
                    Some(p) => {
                        for (a, b) in p.iter_mut().zip(&attn_post) {
                            *a += *b;
                        }
                    }
                    None => partial = Some(attn_post),
                }

                // 7. FFN AttnRes + loop ctrl + SiTU MoE + ffn_post_conv
                let mut ffn_in = attn_res_mix(
                    &banks,
                    partial.as_deref(),
                    &layer.ffn_res_query,
                    cfg.epsilon,
                );
                if has_msg {
                    let pb = prev_pass.as_ref().unwrap();
                    let lc = layer.loop_ctrl.as_ref().unwrap();
                    let msg_f = attn_res_mix(pb, None, &lc.msg_query[3 * d..4 * d], cfg.epsilon);
                    ffn_in = loop_ctrl_apply(
                        &self.device,
                        &ffn_in,
                        &msg_f,
                        &lc.ffn,
                        cfg.loop_gate_rank,
                        cfg.epsilon,
                    )?;
                }
                let xn = rms_weighted(&ffn_in, &layer.ffn_norm, cfg.epsilon);
                let rlog = matvec(&self.device, &layer.ffn_gate_inp, &xn, cfg.expert_count)?;
                let probs: Vec<f32> = rlog.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut sel: Vec<f32> = probs
                    .iter()
                    .zip(layer.exp_probs_b.iter())
                    .map(|(p, b)| p + b)
                    .collect();
                let mut chosen = Vec::with_capacity(cfg.top_k);
                let mut sum_w = 0.0f32;
                for _ in 0..cfg.top_k {
                    let mut best = 0;
                    for e in 1..cfg.expert_count {
                        if sel[e] > sel[best] {
                            best = e;
                        }
                    }
                    chosen.push((best, probs[best]));
                    sum_w += probs[best];
                    sel[best] = f32::NEG_INFINITY;
                }
                let mut moe_acc = vec![0.0f32; d];
                let exp_set = &experts[phys];
                for (e, pw) in chosen {
                    let gs = layer.gu_scales_host.as_ref().map_or(1.0, |s| s[e]);
                    let ds = layer.dn_scales_host.as_ref().map_or(1.0, |s| s[e]);
                    let rw = (pw / (sum_w + 1e-20)) * cfg.expert_weights_scale * ds;
                    let gv = matvec(&self.device, &exp_set.gate[e], &xn, cfg.expert_ffn)?;
                    let uv = matvec(&self.device, &exp_set.up[e], &xn, cfg.expert_ffn)?;
                    let mut act = vec![0.0f32; cfg.expert_ffn];
                    for i in 0..cfg.expert_ffn {
                        let g = gv[i] * gs;
                        let u = uv[i] * gs;
                        act[i] = (cfg.situ_beta * (g / cfg.situ_beta).tanh() / (1.0 + (-g).exp()))
                            * (cfg.situ_linear_beta * (u / cfg.situ_linear_beta).tanh());
                    }
                    let ye = matvec(&self.device, &exp_set.down[e], &act, d)?;
                    for j in 0..d {
                        moe_acc[j] += rw * ye[j];
                    }
                }
                let ffn_post = sconv_step(
                    &moe_acc,
                    &mut st.ffn_post_conv,
                    &layer.ffn_post_conv,
                    None,
                    cfg.l_cache,
                    0,
                );
                for (a, b) in partial.as_mut().unwrap().iter_mut().zip(&ffn_post) {
                    *a += *b;
                }

                if (phys + 1).is_multiple_of(cfg.attn_res_block_size) {
                    banks.push(partial.take().unwrap());
                }
            }

            work.position += 1;
            work.tokens.push(tok);

            if step_idx + 1 == tokens.len() {
                let h_fin = attn_res_mix(
                    &banks,
                    partial.as_deref(),
                    &self.output_res_query,
                    cfg.epsilon,
                );
                let h_norm = rms_weighted(&h_fin, &self.output_norm, cfg.epsilon);
                let raw = matvec(&self.device, &self.output, &h_norm, cfg.vocab)?;
                let copy_n = logits.len().min(raw.len());
                for i in 0..copy_n {
                    logits[i] = cfg.softcap * (raw[i] / cfg.softcap).tanh();
                }
            }
        }
        Ok(())
    }
}
