//! CUDA implementation of `Qwen4Ops` delegating to generic `cuda/` primitives.

use super::ops::Qwen4Ops;
pub(crate) use super::ops_cuda_sparse::{
    CudaSparseAttnState, CudaSparseKvStore, CudaSparseScratch,
};
use crate::{
    Result,
    cpu::attention::sparse_indexer::SparseIndexConfig,
    cuda::{
        Cuda,
        attention::{
            sparse_indexer::{
                CudaSparseIndexerCache, CudaSparseIndexerSnapshot, PagedSparseAttnArgs,
                SparseSelectScratch,
            },
            tiered_sparse::TieredStaging,
        },
        device::buffer::Buffer,
    },
    ops::{Heads, Ops},
    runtime::kv::{KvPrecision, SparseKvTier},
};

impl Qwen4Ops for Cuda {
    type SparseAttnState = CudaSparseAttnState;
    type SparseScratch = CudaSparseScratch;
    type DilatedState = Buffer;
    type IndexerSnap = CudaSparseIndexerSnapshot;

    fn upload_f32(&self, dst: &mut Buffer, src: &[f32]) -> Result<()> {
        dst.upload_f32(src)
    }

    fn copy_row(&self, src: &Buffer, row: usize, width: usize, dst: &mut Buffer) -> Result<()> {
        dst.copy_range_from(0, src, row * width * 4, width * 4)
    }

    fn write_row(&self, src: &Buffer, row: usize, width: usize, dst: &mut Buffer) -> Result<()> {
        dst.copy_range_from(row * width * 4, src, 0, width * 4)
    }

    fn copy_rows(
        &self,
        src: &Buffer,
        src_row: usize,
        dst: &mut Buffer,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let bytes = rows * width * 4;
        dst.copy_range_from(dst_row * width * 4, src, src_row * width * 4, bytes)
    }

    fn supports_cuda_graphs(&self) -> bool {
        true
    }

    fn copy_delta_state(&self, src: &Self::DeltaState, dst: &mut Self::DeltaState) -> Result<()> {
        dst.copy_from(src)
    }

    fn copy_dilated_state(&self, src: &Buffer, dst: &mut Buffer) -> Result<()> {
        dst.copy_from(src)
    }

    fn alloc_indexer_snap(&self, idx_cfg: SparseIndexConfig) -> Result<CudaSparseIndexerSnapshot> {
        CudaSparseIndexerCache::alloc_snapshot(self, idx_cfg)
    }

    fn capture_indexer_snap(
        &self,
        state: &CudaSparseAttnState,
        dst: &mut CudaSparseIndexerSnapshot,
    ) -> Result<()> {
        state.indexer.snapshot_into(dst)
    }

    fn restore_indexer(
        &self,
        state: &mut CudaSparseAttnState,
        snap: &CudaSparseIndexerSnapshot,
    ) -> Result<()> {
        state.indexer.restore(snap)
    }

    fn append_indexer_k_only(
        &self,
        state: &mut CudaSparseAttnState,
        idx_k_raw: &Buffer,
        idx_k_norm: &Buffer,
        freqs: &Buffer,
        count: usize,
        eps: f32,
    ) -> Result<()> {
        self.sparse_index_append_k(&mut state.indexer, idx_k_raw, idx_k_norm, freqs, count, eps)
    }

    fn alloc_sparse_scratch(
        &self,
        idx_cfg: SparseIndexConfig,
        cap: usize,
    ) -> Result<CudaSparseScratch> {
        CudaSparseScratch::allocate(self, idx_cfg, cap)
    }

    fn batch_greedy_logits(
        &self,
        matrix: &Self::Matrix,
        input: &Buffer,
        batch_values: &mut Buffer,
        batch_selected: &mut Buffer,
        logits: &Self::Logits,
        count: usize,
    ) -> Result<Option<Vec<u32>>> {
        let out = Cuda::batch_greedy_logits(
            self,
            matrix,
            input,
            batch_values,
            batch_selected,
            logits,
            count,
        )?;
        Ok(Some(out))
    }

    fn pack_eh_streams(
        &self,
        e_norm: &Buffer,
        h_norm: &Buffer,
        out: &mut Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        Cuda::pack_eh_streams(self, e_norm, h_norm, out, count, hc_count, width)
    }

    fn alloc_dilated_state(
        &self,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<Buffer> {
        let len = ((kernel - 1) * dilation * channels).max(1);
        let buf = self.scratch(len)?;
        buf.clear()?;
        Ok(buf)
    }

    fn reset_dilated_state(&self, state: &mut Buffer) -> Result<()> {
        state.clear()
    }

    fn alloc_sparse_attn_state(
        &self,
        heads: Heads,
        context: usize,
        kv_precision: KvPrecision,
        kv_tier: SparseKvTier,
        idx_cfg: SparseIndexConfig,
    ) -> Result<CudaSparseAttnState> {
        CudaSparseAttnState::allocate(self, heads, context, kv_precision, kv_tier, idx_cfg)
    }

    fn reset_sparse_attn_state(&self, state: &mut CudaSparseAttnState) -> Result<()> {
        if let CudaSparseKvStore::Tiered(kv) = &mut state.store {
            kv.reset()?;
        }
        state.indexer.reset()
    }

    fn repeat_streams(
        &self,
        input: &Buffer,
        out: &mut Buffer,
        count: usize,
        streams: usize,
        width: usize,
    ) -> Result<()> {
        Cuda::repeat_streams(self, input, out, count, streams, width)
    }

    fn grouped_rms_norm(
        &self,
        input: &Buffer,
        weight: &Buffer,
        out: &mut Buffer,
        count: usize,
        groups: usize,
        group_width: usize,
        eps: f32,
    ) -> Result<()> {
        Cuda::grouped_rms_norm(self, input, weight, out, count, groups, group_width, eps)
    }

    fn hc_silu_and_inject(
        &self,
        proj: &Buffer,
        low_out: &mut Buffer,
        inject_out: Option<&mut Buffer>,
        count: usize,
        hc_count: usize,
        low_rank: usize,
    ) -> Result<()> {
        Cuda::hc_silu_and_inject(self, proj, low_out, inject_out, count, hc_count, low_rank)
    }

    fn hc_sigmoid_mean(
        &self,
        up: &Buffer,
        normed: &Buffer,
        mixed: &mut Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        Cuda::hc_sigmoid_mean(self, up, normed, mixed, count, hc_count, width)
    }

    fn hc_inject_add(
        &self,
        hyper: &mut Buffer,
        branch: &Buffer,
        inject: &Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        Cuda::hc_inject_add(self, hyper, branch, inject, count, hc_count, width)
    }

    fn ple_gate_value(
        &self,
        key_normed: &Buffer,
        query_normed: &Buffer,
        value: &Buffer,
        gated_out: &mut Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        Cuda::ple_gate_value(
            self,
            key_normed,
            query_normed,
            value,
            gated_out,
            count,
            hc_count,
            width,
        )
    }

    fn dilated_conv_silu_add(
        &self,
        state: &mut Buffer,
        input: &Buffer,
        residual: &Buffer,
        weight: &Buffer,
        out: &mut Buffer,
        count: usize,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<()> {
        Cuda::dilated_conv1d_silu_add(
            self, input, residual, weight, state, out, count, channels, kernel, dilation,
        )
    }

    fn scale_add_sigmoid_gate(
        &self,
        dst: &mut Buffer,
        src: &Buffer,
        scalar_gate: &Buffer,
        count: usize,
        width: usize,
    ) -> Result<()> {
        Cuda::scale_add_sigmoid_gate(self, dst, src, scalar_gate, count, width)
    }

    fn sparse_gated_attention(
        &self,
        state: &mut CudaSparseAttnState,
        sparse_scratch: &mut CudaSparseScratch,
        heads: Heads,
        rotary_dim: usize,
        eps: f32,
        start_pos: usize,
        count: usize,
        q_and_gate: &Buffer,
        k_in: &Buffer,
        v_in: &Buffer,
        q_norm: &Buffer,
        k_norm: &Buffer,
        rotations: &Buffer,
        idx_q_raw: &Buffer,
        idx_k_raw: &Buffer,
        idx_q_norm: &Buffer,
        idx_k_norm: &Buffer,
        freqs: &Buffer,
        q_scratch: &mut Buffer,
        gate_scratch: &mut Buffer,
        k_scratch: &mut Buffer,
        output: &mut Buffer,
    ) -> Result<()> {
        let cfg = state.indexer.config;
        let top_blocks = cfg.top_blocks();
        let max_complete = (start_pos + count) / cfg.compress_ratio;
        let score_stride = max_complete.max(1);

        let sub_max = count.min(128);
        let need_q = sub_max * cfg.num_q_heads * cfg.head_dim;
        if sparse_scratch.q_cap < need_q {
            sparse_scratch.q_idx_prepped = self.scratch(need_q)?;
            sparse_scratch.q_cap = need_q;
        }
        let need_scores = sub_max * score_stride;
        if sparse_scratch.scores_cap < need_scores {
            let cap = need_scores.next_power_of_two();
            sparse_scratch.scores = self.scratch(cap)?;
            sparse_scratch.scores_cap = cap;
        }
        let need_sel = count * top_blocks;
        if sparse_scratch.sel_cap < need_sel {
            sparse_scratch.sel_blocks = self.allocate(need_sel, false)?;
            sparse_scratch.sel_cap = need_sel;
        }
        if sparse_scratch.count_cap < count {
            sparse_scratch.sel_counts = self.allocate(count, false)?;
            sparse_scratch.seq_dev = self.allocate(count, true)?;
            sparse_scratch.pos_dev = self.allocate(count, false)?;
            sparse_scratch.count_cap = count;
        }

        self.sparse_index_append_k(&mut state.indexer, idx_k_raw, idx_k_norm, freqs, count, eps)?;
        self.sparse_index_select_blocks(
            &state.indexer,
            idx_q_raw,
            idx_q_norm,
            freqs,
            start_pos,
            count,
            eps,
            SparseSelectScratch {
                q_prepped: &mut sparse_scratch.q_idx_prepped,
                scores: &mut sparse_scratch.scores,
                selected_blocks: &mut sparse_scratch.sel_blocks,
                selected_counts: &mut sparse_scratch.sel_counts,
                score_stride,
            },
        )?;

        self.gated_prep_qk_only(
            q_and_gate,
            q_scratch,
            gate_scratch,
            k_in,
            k_scratch,
            q_norm,
            k_norm,
            rotations,
            heads,
            count,
            rotary_dim,
            eps,
        )?;
        match &mut state.store {
            CudaSparseKvStore::Vram {
                arena,
                block_table,
                num_blocks,
            } => {
                sparse_scratch.host_pos.clear();
                sparse_scratch
                    .host_pos
                    .extend(start_pos as u32..(start_pos + count) as u32);
                sparse_scratch
                    .pos_dev
                    .upload_ids(&sparse_scratch.host_pos)?;
                self.run_paged_kv_write(
                    arena,
                    k_scratch,
                    v_in,
                    &sparse_scratch.seq_dev,
                    &sparse_scratch.pos_dev,
                    block_table,
                    *num_blocks,
                    count,
                )?;
                self.run_paged_sparse_attention(
                    arena,
                    PagedSparseAttnArgs {
                        q: q_scratch,
                        gate: Some(gate_scratch),
                        output,
                        block_table,
                        selected_blocks: &sparse_scratch.sel_blocks,
                        selected_counts: &sparse_scratch.sel_counts,
                        start_pos,
                        count,
                        top_blocks,
                        compress_ratio: cfg.compress_ratio,
                        split_partials: Some(&mut sparse_scratch.split_partials),
                    },
                )
            }
            CudaSparseKvStore::Tiered(kv) => TieredStaging::ensure_write_and_attend(
                &mut sparse_scratch.tiered_staging,
                self,
                kv,
                k_scratch,
                v_in,
                q_scratch,
                Some(gate_scratch),
                output,
                &sparse_scratch.sel_blocks,
                &sparse_scratch.sel_counts,
                start_pos,
                count,
                top_blocks,
                cfg.compress_ratio,
                Some(&mut sparse_scratch.split_partials),
            ),
        }
    }

    fn deltanet_multi_snap(
        &self,
        state: &mut Self::DeltaState,
        args: crate::ops::DeltaNet<'_, Self>,
        snap0: Option<&mut Self::DeltaState>,
        snap1: Option<&mut Self::DeltaState>,
    ) -> Result<bool> {
        if self.is_balanced()
            && (1..=3).contains(&args.count)
            && args.key_head_dim == 128
            && args.value_head_dim == 128
        {
            self.run_deltanet_multi_snap(state, args, snap0, snap1)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn sync_device(&self) -> Result<()> {
        self.synchronize()
    }
}
