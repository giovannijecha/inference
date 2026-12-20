//! CUDA continuous-batching decode (`C = 2..=16`) over shared `SharedInklingPool`
//! and `DisjointExpertCache` for `inkling2_loop`.

use super::{
    weights::{ExpertStore, Network},
    workspace::CudaWorkspace,
};
use crate::cuda::cohort::{DecodeShape, PagedBatch, upload_block_table, upload_pointer_columns};
use crate::{
    DecodeMode, Error, Result,
    cuda::{
        Cuda,
        attention::{paged::choose_paged_decode_splits, rel_paged::RelPagedDecodeArgs},
        device::buffer::Buffer,
        moe::situ_moe::SituMoeArgs,
    },
    ops::DeviceBackend,
    ops::{Batch, Ops},
};

pub(crate) type BatchAux = PagedBatch<WindowTables>;
pub(crate) struct WindowTables {
    win_blocks: usize,
    w_bt: Buffer,
    conv_ptrs: Buffer,
}

impl Network<Cuda> {
    pub(crate) fn decode_batch_cuda(
        &self,
        workspaces: &mut [&mut CudaWorkspace],
        tokens: &[u32],
        modes: &[DecodeMode],
        outputs: &mut [&mut [f32]],
    ) -> Result<Vec<Option<u32>>> {
        let count = workspaces.len();
        let cfg = &self.config;
        let dev = &self.device;
        let _guard = dev.enter()?;
        let d = cfg.width;
        for w in workspaces.iter() {
            if w.poisoned {
                return Err(Error::invalid(
                    "inkling2_loop CUDA batch lane poisoned after failed evaluation",
                ));
            }
        }
        let shape = DecodeShape::prepare(tokens, modes, outputs, workspaces, 1, |_, w| {
            let next = w.position + 1;
            if next > w.context {
                return Err(Error::invalid("batch lane exceeds context"));
            }
            w.ensure_global_blocks(next)?;
            Ok((next, w.global_blocks.len()))
        })?;
        let max_g_b = shape.blocks;
        let max_len = shape.longest;
        let win_b = workspaces[0].window_blocks.len();

        let mut aux_guard = self
            .batch_aux
            .lock()
            .map_err(|_| Error::invalid("inkling batch_aux lock"))?;
        // Only release single-token graphs before first-time `BatchAux` allocation
        // when live VRAM is tight; subsequent batch steps retain graphs without churn.
        if aux_guard.is_none()
            && dev.memory().is_ok_and(|m| {
                m.free
                    < super::cuda_graph::DRIVER_HEADROOM_BYTES
                        + super::cuda_graph::BATCH_AUX_HEADROOM_BYTES
            })
        {
            for w in workspaces.iter_mut() {
                w.release_graphs();
            }
        }
        let aux = BatchAux::acquire(
            &mut aux_guard,
            dev,
            cfg.heads,
            cfg.vocab,
            &shape,
            (16, 1),
            |extra| extra.win_blocks >= win_b,
            |lanes| {
                Ok(WindowTables {
                    win_blocks: win_b.max(1),
                    w_bt: dev.allocate(lanes * win_b.max(1), true)?,
                    conv_ptrs: dev.allocate(cfg.logical_layers() * 4 * lanes * 2, false)?,
                })
            },
        )?;
        aux.stage(
            workspaces.iter().map(|w| w.position),
            workspaces.iter().map(|w| w.global_blocks.as_slice()),
        )?;
        upload_block_table(
            workspaces.iter().map(|w| w.window_blocks.as_slice()),
            aux.extra.win_blocks,
            &aux.extra.w_bt,
        )?;
        let n_log = cfg.logical_layers();
        let stride_u64 = aux.max_batch;
        upload_pointer_columns(
            &aux.extra.conv_ptrs,
            n_log * 4,
            stride_u64,
            count,
            |column, lane| {
                let c = &workspaces[lane].conv[column / 4];
                match column % 4 {
                    0 => c.k_conv.pointer(),
                    1 => c.v_conv.pointer(),
                    2 => c.attn_post.pointer(),
                    _ => c.ffn_post.pointer(),
                }
            },
        )?;

        let (first_slice, rest_lanes) = workspaces.split_at_mut(1);
        let lane0 = &mut first_slice[0];
        let pool_arc = std::sync::Arc::clone(&lane0.pool);
        let kv_map = lane0.kv_map.clone();
        let batch_res = self.with_scratch(max_g_b, win_b, |scratch| {
            aux.execute(dev, modes, outputs, None, |aux| {
                let s = scratch;
                let tile = s.tile;

                dev.prepare_batch(Batch { start: 0, count }, tokens, &mut s.ids)?;
                dev.embedding(&self.embedding, d, tokens, &s.ids, &mut s.q_in)?;
                let mut bank0 = s.bank_main.slice_words(0, count * d)?;
                dev.norm(
                    &s.q_in,
                    0..count,
                    &self.embedding_norm,
                    cfg.epsilon,
                    &mut bank0,
                )?;

                let mut n_bank = 1usize;
                let mut has_partial = false;
                let mut n_prev = 0usize;
                let prelude_len = cfg.prelude_banks();
                let loop_banks = cfg.loop_banks();
                let cbytes = count * d * 4;

                let ExpertStore::Cuda(moe_mutex) = &self.experts else {
                    return Err(Error::invalid("missing CUDA MoE expert cache"));
                };
                let mut moe_cache = moe_mutex
                    .lock()
                    .map_err(|_| Error::invalid("inkling MoE cache lock"))?;
                let mut pool = pool_arc
                    .lock()
                    .map_err(|_| Error::invalid("inkling pool lock"))?;

                for (sched, layer) in
                    crate::runtime::execution::layers(&cfg.loop_spec, &self.layers)
                {
                    let logical = sched.logical_layer;
                    let phys = sched.physical_layer;
                    if sched.loop_pass.is_some_and(|p| p > 0) && phys == cfg.loop_spec.start() {
                        for b in 0..loop_banks {
                            s.bank_prev.copy_range_from(
                                b * tile * d * 4,
                                &s.bank_main,
                                (prelude_len + b) * tile * d * 4,
                                cbytes,
                            )?;
                        }
                        n_prev = loop_banks;
                        n_bank = prelude_len;
                        has_partial = false;
                    }
                    if phys == cfg.loop_spec.end() {
                        n_prev = 0;
                    }

                    self.run_attn_pre_conv(phys, layer, s, count, n_bank, has_partial, n_prev)?;

                    let kv_w = cfg.heads.kv_width();
                    if layer.is_global {
                        dev.project(
                            layer.k_conv_proj.as_ref().unwrap(),
                            &s.kn,
                            &mut s.dyn_k,
                            count,
                        )?;
                        dev.project(
                            layer.v_conv_proj.as_ref().unwrap(),
                            &s.vn,
                            &mut s.dyn_v,
                            count,
                        )?;
                    }
                    let hd = if layer.is_global { cfg.heads.width } else { 0 };
                    let kp = aux
                        .extra
                        .conv_ptrs
                        .slice_words((logical * 4) * stride_u64 * 2, count * 2)?;
                    let vp = aux
                        .extra
                        .conv_ptrs
                        .slice_words((logical * 4 + 1) * stride_u64 * 2, count * 2)?;
                    dev.run_sconv_causal_batch_ptrs(
                        &s.k,
                        &kp,
                        &layer.k_conv,
                        layer.is_global.then_some(&s.dyn_k),
                        &mut s.k_conv_out,
                        kv_w,
                        count,
                        cfg.l_cache,
                        hd,
                    )?;
                    dev.run_sconv_causal_batch_ptrs(
                        &s.v,
                        &vp,
                        &layer.v_conv,
                        layer.is_global.then_some(&s.dyn_v),
                        &mut s.v_conv_out,
                        kv_w,
                        count,
                        cfg.l_cache,
                        hd,
                    )?;

                    self.run_attn_head_prep(layer, s, &aux.shared.positions, count)?;

                    let (is_g, sub_idx) = kv_map[logical];
                    let win_ring = aux.extra.win_blocks * crate::runtime::kv::BLOCK_TOKENS;
                    let (arena, bt, max_b, window, ring_len) = if is_g {
                        (
                            &mut pool.global.arenas[sub_idx],
                            &aux.block_tables,
                            aux.max_blocks,
                            None,
                            0usize,
                        )
                    } else {
                        (
                            &mut pool.window.arenas[sub_idx],
                            &aux.extra.w_bt,
                            aux.extra.win_blocks,
                            Some(cfg.window),
                            win_ring,
                        )
                    };
                    dev.run_rel_paged_kv_write(
                        arena,
                        &s.k_conv_out,
                        &s.v_conv_out,
                        &aux.shared.seq_ids,
                        &aux.shared.positions,
                        bt,
                        max_b,
                        count,
                        ring_len,
                    )?;
                    let eff_len = window.map_or(max_len, |w| max_len.min(w));
                    let splits = choose_paged_decode_splits(eff_len, count);
                    dev.run_rel_paged_attn_decode(
                        arena,
                        RelPagedDecodeArgs {
                            q: &s.q,
                            rel_q: &s.rel,
                            rel_bias: &layer.rel_bias,
                            sinks: &s.sink,
                            partials: &mut aux.shared.partials,
                            output: &mut s.attn_out,
                            seq_lens: &aux.shared.seq_lens,
                            block_tables: bt,
                            max_blocks: max_b,
                            batch: count,
                            d_rel: cfg.d_rel,
                            rel_extent: cfg.rel_extent_for(phys),
                            window,
                            ring_len,
                            num_splits: splits,
                        },
                    )?;
                    dev.run_apply_sigmoid_gate(
                        &mut s.attn_out,
                        &s.gate,
                        count * cfg.heads.query_width(),
                    )?;
                    dev.project(&layer.wo, &s.attn_out, &mut s.attn_proj, count)?;
                    let ap = aux
                        .extra
                        .conv_ptrs
                        .slice_words((logical * 4 + 2) * stride_u64 * 2, count * 2)?;
                    dev.run_sconv_causal_batch_ptrs(
                        &s.attn_proj,
                        &ap,
                        &layer.attn_post_conv,
                        None,
                        &mut s.attn_post_out,
                        d,
                        count,
                        cfg.l_cache,
                        0,
                    )?;
                    if has_partial {
                        dev.add_residual(&mut s.partial, &s.attn_post_out, count * d)?;
                    } else {
                        s.partial.copy_range_from(0, &s.attn_post_out, 0, cbytes)?;
                        has_partial = true;
                    }

                    self.run_ffn_pre_moe(layer, s, count, n_bank, n_prev)?;
                    moe_cache.run_layer_moe_situ(
                        dev,
                        SituMoeArgs {
                            layer_idx: phys,
                            router_logits: &s.router_logits,
                            router_bias: Some(&layer.exp_probs_b),
                            gate_up_scales: layer.gu_scales_host.as_deref(),
                            gate_up_scales_dev: layer.gu_scales_dev.as_ref(),
                            down_scales_dev: layer.dn_scales_dev.as_ref(),
                            input: &s.ffn_normed,
                            output: &mut s.moe_out,
                            gates: &mut s.moe_gates,
                            up: &mut s.moe_up,
                            projected: &mut s.moe_proj,
                            count,
                            top_k: cfg.top_k,
                            weights_scale: cfg.expert_weights_scale,
                            beta1: cfg.situ_beta,
                            beta2: cfg.situ_linear_beta,
                            allow_resident_fast: false,
                        },
                    )?;
                    let fp = aux
                        .extra
                        .conv_ptrs
                        .slice_words((logical * 4 + 3) * stride_u64 * 2, count * 2)?;
                    dev.run_sconv_causal_batch_ptrs(
                        &s.moe_out,
                        &fp,
                        &layer.ffn_post_conv,
                        None,
                        &mut s.ffn_post_out,
                        d,
                        count,
                        cfg.l_cache,
                        0,
                    )?;
                    dev.add_residual(&mut s.partial, &s.ffn_post_out, count * d)?;
                    if (phys + 1).is_multiple_of(cfg.attn_res_block_size) {
                        s.bank_main.copy_range_from(
                            n_bank * tile * d * 4,
                            &s.partial,
                            0,
                            cbytes,
                        )?;
                        n_bank += 1;
                        has_partial = false;
                    }
                }

                lane0.position += 1;
                lane0.tokens.push(tokens[0]);
                for (i, w) in rest_lanes.iter_mut().enumerate() {
                    w.position += 1;
                    w.tokens.push(tokens[i + 1]);
                }

                dev.run_attn_res_mix(
                    &s.bank_main,
                    None,
                    &self.output_res_query,
                    &mut s.ffn_in,
                    d,
                    count,
                    tile,
                    cfg.max_main_banks(),
                    1,
                    cfg.epsilon,
                )?;
                dev.norm(
                    &s.ffn_in,
                    0..count,
                    &self.output_norm,
                    cfg.epsilon,
                    &mut s.ffn_normed,
                )?;
                dev.project(
                    &self.output,
                    &s.ffn_normed,
                    &mut aux.shared.output.logits,
                    count,
                )?;
                dev.run_logit_softcap(
                    &mut aux.shared.output.logits,
                    count * cfg.vocab,
                    cfg.softcap,
                )?;

                Ok(())
            })
        });
        if batch_res.is_err() {
            lane0.poisoned = true;
            lane0.release_graphs();
            for w in rest_lanes.iter_mut() {
                w.poisoned = true;
                w.release_graphs();
            }
        }
        batch_res
    }
}
