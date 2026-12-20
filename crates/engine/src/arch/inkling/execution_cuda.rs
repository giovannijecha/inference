//! CUDA single-sequence prefill & decode execution for `inkling2_loop`.

use super::{
    cuda_ops::upload_u32s,
    cuda_pool::SharedInklingPool,
    weights::{ExpertStore, Layer, Network},
    workspace::{CudaConvState, CudaScratch, CudaWorkspace},
};
use crate::arch::looped::LogicalStep;
use crate::cuda::moe::cache::DisjointExpertCache;
use crate::{
    Error, Result,
    cuda::{
        Cuda,
        attention::{
            paged::choose_paged_decode_splits,
            rel_paged::{RelPagedDecodeArgs, RelPagedPrefillArgs},
        },
    },
    ops::DeviceBackend,
    ops::{Batch, Ops},
};

use crate::runtime::execution::CudaOut;

impl Network<Cuda> {
    pub(crate) fn execute(
        &self,
        request: crate::runtime::execution::Request<'_>,
        work: &mut CudaWorkspace,
    ) -> Result<Option<u32>> {
        self.evaluate_cuda(request.tokens, work, request.destination())
    }

    pub(crate) fn evaluate_cuda(
        &self,
        tokens: &[u32],
        work: &mut CudaWorkspace,
        out: CudaOut<'_>,
    ) -> Result<Option<u32>> {
        if work.poisoned {
            return Err(Error::invalid(
                "inkling2_loop CUDA workspace poisoned after failed evaluation; call reset()",
            ));
        }
        if tokens.is_empty() || work.position + tokens.len() > work.context {
            return Err(Error::invalid("inkling2_loop CUDA forward out of bounds"));
        }
        let _guard = self.device.enter()?;
        work.ensure_global_blocks(work.position + tokens.len())?;
        // Single-token state-only calls (Session::retain) have no logit readout; keep them
        // on the host-validated route path so invalid expert IDs fail explicitly.
        let allow_resident_fast = !matches!(out, CudaOut::State);
        let start_position = work.position;

        let res = self.with_scratch(
            work.global_blocks.len(),
            work.window_blocks.len(),
            |scratch| {
                let max_tile = scratch.tile;
                let mut last_count = 0;
                for (batch, chunk) in
                    crate::runtime::execution::tiles(tokens, start_position, max_tile, true)
                {
                    self.run_cuda_chunk(chunk, batch.start, allow_resident_fast, work, scratch)?;
                    last_count = batch.count;
                }
                self.finish_cuda_head(last_count, scratch, out)
            },
        );
        match res {
            Ok(selected) => {
                work.position = start_position + tokens.len();
                work.tokens.extend_from_slice(tokens);
                Ok(selected)
            }
            Err(err) => {
                // Device KV/conv state may have been partially advanced; poison until reset().
                work.poisoned = true;
                work.release_graphs();
                Err(err)
            }
        }
    }

    fn run_cuda_chunk(
        &self,
        chunk: &[u32],
        start_pos: usize,
        allow_resident_fast: bool,
        work: &mut CudaWorkspace,
        s: &mut CudaScratch,
    ) -> Result<()> {
        let cfg = &self.config;
        let dev = &self.device;
        let d = cfg.width;
        let count = chunk.len();
        let is_decode = count == 1;

        dev.prepare_batch(
            Batch {
                start: start_pos,
                count,
            },
            chunk,
            &mut s.ids,
        )?;
        let seq_ids = vec![0u32; count];
        let positions: Vec<u32> = (0..count).map(|i| (start_pos + i) as u32).collect();
        upload_u32s(&s.seq_ids_dev, &seq_ids)?;
        upload_u32s(&s.positions_dev, &positions)?;
        if is_decode {
            upload_u32s(&s.seq_lens_dev, &[(start_pos + 1) as u32])?;
        }
        upload_u32s(&s.g_bt_dev, &work.global_blocks)?;
        upload_u32s(&s.w_bt_dev, &work.window_blocks)?;

        dev.embedding(&self.embedding, d, chunk, &s.ids, &mut s.q_in)?;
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
        let ExpertStore::Cuda(moe_mutex) = &self.experts else {
            return Err(Error::invalid("missing CUDA MoE expert cache"));
        };
        let mut moe_cache = moe_mutex
            .lock()
            .map_err(|_| Error::invalid("inkling MoE cache lock"))?;
        let core_eligible =
            is_decode && allow_resident_fast && self.is_core_graph_eligible(&moe_cache, work, s);
        if is_decode && allow_resident_fast && !core_eligible {
            work.core_graph = None;
            work.core_graph_stats.fallbacks += 1;
        }
        let outer_eligible = is_decode && self.is_outer_graph_eligible(work, s);
        if is_decode && !outer_eligible {
            work.outer_graphs.clear_graphs();
            for st in cfg.loop_spec.steps().filter(|st| st.loop_pass.is_none()) {
                work.outer_graphs.stats[st.physical_layer].fallbacks += 1;
            }
        }
        if is_decode && !core_eligible && !outer_eligible && allow_resident_fast {
            work.release_graphs();
        }
        let pool_addr = std::sync::Arc::as_ptr(&work.pool) as usize;
        let mut pool = work
            .pool
            .lock()
            .map_err(|_| Error::invalid("inkling pool lock"))?;
        let conv = &mut work.conv;
        let kv_map = &work.kv_map;
        let mut core_handled = false;
        let mut core_graphed = false;

        for (sched, layer) in crate::runtime::execution::layers(&cfg.loop_spec, &self.layers) {
            if core_eligible && sched.loop_pass.is_some() {
                if !core_handled {
                    core_graphed = self.run_core_graphed(
                        start_pos,
                        pool_addr,
                        conv,
                        kv_map,
                        s,
                        &mut moe_cache,
                        &mut pool,
                        &mut work.core_graph,
                        &mut work.has_graph_slot,
                        &mut work.core_graph_stats,
                        &mut n_bank,
                        &mut has_partial,
                        &mut n_prev,
                    )?;
                    core_handled = true;
                }
                if core_graphed {
                    continue;
                }
            }
            if outer_eligible && sched.loop_pass.is_none() {
                let ran_graph = self.run_outer_prefix_graphed(
                    sched,
                    layer,
                    start_pos,
                    pool_addr,
                    conv,
                    kv_map,
                    s,
                    &mut pool,
                    &mut work.outer_graphs,
                    &mut work.has_graph_slot,
                    &mut n_bank,
                    &mut has_partial,
                    &mut n_prev,
                )?;
                if !ran_graph {
                    self.run_layer_dense_prefix(
                        sched,
                        layer,
                        start_pos,
                        count,
                        conv,
                        kv_map,
                        s,
                        &mut pool,
                        &mut n_bank,
                        &mut has_partial,
                        &mut n_prev,
                    )?;
                }
                self.run_layer_post_router(
                    sched,
                    layer,
                    count,
                    allow_resident_fast,
                    conv,
                    s,
                    &mut moe_cache,
                    &mut n_bank,
                    &mut has_partial,
                )?;
            } else {
                self.run_one_cuda_layer(
                    sched,
                    layer,
                    start_pos,
                    count,
                    allow_resident_fast,
                    conv,
                    kv_map,
                    s,
                    &mut moe_cache,
                    &mut pool,
                    &mut n_bank,
                    &mut has_partial,
                    &mut n_prev,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_one_cuda_layer(
        &self,
        sched: LogicalStep,
        layer: &Layer<Cuda>,
        start_pos: usize,
        count: usize,
        allow_resident_fast: bool,
        conv_all: &mut [CudaConvState],
        kv_map: &[(bool, usize)],
        s: &mut CudaScratch,
        moe_cache: &mut DisjointExpertCache,
        pool: &mut SharedInklingPool,
        n_bank: &mut usize,
        has_partial: &mut bool,
        n_prev: &mut usize,
    ) -> Result<()> {
        self.run_layer_dense_prefix(
            sched,
            layer,
            start_pos,
            count,
            conv_all,
            kv_map,
            s,
            pool,
            n_bank,
            has_partial,
            n_prev,
        )?;
        self.run_layer_post_router(
            sched,
            layer,
            count,
            allow_resident_fast,
            conv_all,
            s,
            moe_cache,
            n_bank,
            has_partial,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_dense_prefix(
        &self,
        sched: LogicalStep,
        layer: &Layer<Cuda>,
        start_pos: usize,
        count: usize,
        conv_all: &mut [CudaConvState],
        kv_map: &[(bool, usize)],
        s: &mut CudaScratch,
        pool: &mut SharedInklingPool,
        n_bank: &mut usize,
        has_partial: &mut bool,
        n_prev: &mut usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let dev = &self.device;
        let d = cfg.width;
        let tile = s.tile;
        let is_decode = count == 1;
        let prelude_len = cfg.prelude_banks();
        let loop_banks = cfg.loop_banks();
        let logical = sched.logical_layer;
        let phys = sched.physical_layer;

        if sched.loop_pass.is_some_and(|p| p > 0) && phys == cfg.loop_spec.start() {
            for b in 0..loop_banks {
                let src_off = (prelude_len + b) * tile * d * 4;
                let dst_off = b * tile * d * 4;
                s.bank_prev
                    .copy_range_from(dst_off, &s.bank_main, src_off, count * d * 4)?;
            }
            *n_prev = loop_banks;
            *n_bank = prelude_len;
            *has_partial = false;
        }
        if phys == cfg.loop_spec.end() {
            *n_prev = 0;
        }

        self.run_attn_pre_conv(phys, layer, s, count, *n_bank, *has_partial, *n_prev)?;

        let conv = &mut conv_all[logical];
        self.run_attn_kv_conv(layer, conv, s, count)?;

        let pos_view = s.positions_dev.slice_words(0, count)?;
        self.run_attn_head_prep(layer, s, &pos_view, count)?;

        let (is_g, sub_idx) = kv_map[logical];
        let win_ring = s.win_blocks * crate::runtime::kv::BLOCK_TOKENS;
        let (arena, bt, max_b, window, ring_len) = if is_g {
            (
                &mut pool.global.arenas[sub_idx],
                &s.g_bt_dev,
                s.max_g_blocks,
                None,
                0usize,
            )
        } else {
            (
                &mut pool.window.arenas[sub_idx],
                &s.w_bt_dev,
                s.win_blocks,
                Some(cfg.window),
                win_ring,
            )
        };
        dev.run_rel_paged_kv_write(
            arena,
            &s.k_conv_out,
            &s.v_conv_out,
            &s.seq_ids_dev,
            &s.positions_dev,
            bt,
            max_b,
            count,
            ring_len,
        )?;
        let re = cfg.rel_extent_for(phys);
        if is_decode {
            let eff_len = window.map_or(start_pos + 1, |w| (start_pos + 1).min(w));
            let splits = choose_paged_decode_splits(eff_len, 1);
            dev.run_rel_paged_attn_decode(
                arena,
                RelPagedDecodeArgs {
                    q: &s.q,
                    rel_q: &s.rel,
                    rel_bias: &layer.rel_bias,
                    sinks: &s.sink,
                    partials: &mut s.partials,
                    output: &mut s.attn_out,
                    seq_lens: &s.seq_lens_dev,
                    block_tables: bt,
                    max_blocks: max_b,
                    batch: 1,
                    d_rel: cfg.d_rel,
                    rel_extent: re,
                    window,
                    ring_len,
                    num_splits: splits,
                },
            )?;
        } else {
            dev.run_rel_paged_attn_prefill(
                arena,
                RelPagedPrefillArgs {
                    q: &s.q,
                    rel_q: &s.rel,
                    rel_bias: &layer.rel_bias,
                    sinks: &s.sink,
                    output: &mut s.attn_out,
                    seq_ids: &s.seq_ids_dev,
                    positions: &s.positions_dev,
                    block_tables: bt,
                    max_blocks: max_b,
                    count,
                    d_rel: cfg.d_rel,
                    rel_extent: re,
                    window,
                    ring_len,
                    contiguous_start: Some(start_pos),
                },
            )?;
        }

        dev.run_apply_sigmoid_gate(&mut s.attn_out, &s.gate, count * cfg.heads.query_width())?;
        dev.project(&layer.wo, &s.attn_out, &mut s.attn_proj, count)?;
        dev.run_sconv_causal_seq(
            &s.attn_proj,
            &mut conv.attn_post,
            &layer.attn_post_conv,
            None,
            &mut s.attn_post_out,
            d,
            count,
            cfg.l_cache,
            0,
        )?;
        if *has_partial {
            dev.add_residual(&mut s.partial, &s.attn_post_out, count * d)?;
        } else {
            s.partial
                .copy_range_from(0, &s.attn_post_out, 0, count * d * 4)?;
            *has_partial = true;
        }

        self.run_ffn_pre_moe(layer, s, count, *n_bank, *n_prev)
    }
}
