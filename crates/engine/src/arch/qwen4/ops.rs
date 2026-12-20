//! Unified CPU/CUDA backend extension trait for Qwen4 (`Hyper-Connections`,
//! `PLE`, `Sparse Attention Indexer + Paged KV`, and MTP rollback primitives).

use crate::{
    Result,
    cpu::attention::sparse_indexer::SparseIndexConfig,
    ops::DeviceBackend,
    ops::Heads,
    runtime::kv::{KvPrecision, SparseKvTier},
};

pub(crate) trait Qwen4Ops: DeviceBackend {
    type SparseAttnState;
    type SparseScratch;
    type DilatedState;
    type IndexerSnap;

    fn supports_cuda_graphs(&self) -> bool {
        false
    }

    fn upload_f32(&self, dst: &mut Self::Buffer, src: &[f32]) -> Result<()>;

    fn copy_row(
        &self,
        src: &Self::Buffer,
        row: usize,
        width: usize,
        dst: &mut Self::Buffer,
    ) -> Result<()>;

    fn write_row(
        &self,
        src: &Self::Buffer,
        row: usize,
        width: usize,
        dst: &mut Self::Buffer,
    ) -> Result<()>;

    fn copy_rows(
        &self,
        src: &Self::Buffer,
        src_row: usize,
        dst: &mut Self::Buffer,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()>;

    fn copy_delta_state(&self, src: &Self::DeltaState, dst: &mut Self::DeltaState) -> Result<()>;

    fn copy_dilated_state(
        &self,
        src: &Self::DilatedState,
        dst: &mut Self::DilatedState,
    ) -> Result<()>;

    fn alloc_indexer_snap(&self, idx_cfg: SparseIndexConfig) -> Result<Self::IndexerSnap>;

    fn capture_indexer_snap(
        &self,
        state: &Self::SparseAttnState,
        dst: &mut Self::IndexerSnap,
    ) -> Result<()>;

    fn restore_indexer(
        &self,
        state: &mut Self::SparseAttnState,
        snap: &Self::IndexerSnap,
    ) -> Result<()>;

    fn append_indexer_k_only(
        &self,
        state: &mut Self::SparseAttnState,
        idx_k_raw: &Self::Buffer,
        idx_k_norm: &Self::Vector,
        freqs: &Self::Vector,
        count: usize,
        eps: f32,
    ) -> Result<()>;

    fn alloc_sparse_scratch(
        &self,
        idx_cfg: SparseIndexConfig,
        cap: usize,
    ) -> Result<Self::SparseScratch>;

    /// Optional batched greedy LM-head scoring for `count` (`1..=4`) hidden rows in
    /// a single output-head read. Returns `Ok(None)` on CPU to fall back row-by-row.
    #[allow(clippy::too_many_arguments)]
    fn batch_greedy_logits(
        &self,
        _matrix: &Self::Matrix,
        _input: &Self::Buffer,
        _batch_values: &mut Self::Buffer,
        _batch_selected: &mut Self::Ids,
        _logits: &Self::Logits,
        _count: usize,
    ) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }

    fn pack_eh_streams(
        &self,
        e_norm: &Self::Buffer,
        h_norm: &Self::Buffer,
        out: &mut Self::Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()>;

    fn alloc_dilated_state(
        &self,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<Self::DilatedState>;

    #[allow(dead_code)] // Used by session pooling/reset.
    fn reset_dilated_state(&self, state: &mut Self::DilatedState) -> Result<()>;

    fn alloc_sparse_attn_state(
        &self,
        heads: Heads,
        context: usize,
        kv_precision: KvPrecision,
        kv_tier: SparseKvTier,
        idx_cfg: SparseIndexConfig,
    ) -> Result<Self::SparseAttnState>;

    #[allow(dead_code)] // Used by session pooling/reset.
    fn reset_sparse_attn_state(&self, state: &mut Self::SparseAttnState) -> Result<()>;

    fn repeat_streams(
        &self,
        input: &Self::Buffer,
        out: &mut Self::Buffer,
        count: usize,
        streams: usize,
        width: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn grouped_rms_norm(
        &self,
        input: &Self::Buffer,
        weight: &Self::Vector,
        out: &mut Self::Buffer,
        count: usize,
        groups: usize,
        group_width: usize,
        eps: f32,
    ) -> Result<()>;

    fn hc_silu_and_inject(
        &self,
        proj: &Self::Buffer,
        low_out: &mut Self::Buffer,
        inject_out: Option<&mut Self::Buffer>,
        count: usize,
        hc_count: usize,
        low_rank: usize,
    ) -> Result<()>;

    fn hc_sigmoid_mean(
        &self,
        up: &Self::Buffer,
        normed: &Self::Buffer,
        mixed: &mut Self::Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()>;

    fn hc_inject_add(
        &self,
        hyper: &mut Self::Buffer,
        branch: &Self::Buffer,
        inject: &Self::Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn ple_gate_value(
        &self,
        key_normed: &Self::Buffer,
        query_normed: &Self::Buffer,
        value: &Self::Buffer,
        gated_out: &mut Self::Buffer,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn dilated_conv_silu_add(
        &self,
        state: &mut Self::DilatedState,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        weight: &Self::Vector,
        out: &mut Self::Buffer,
        count: usize,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<()>;

    fn scale_add_sigmoid_gate(
        &self,
        dst: &mut Self::Buffer,
        src: &Self::Buffer,
        scalar_gate: &Self::Buffer,
        count: usize,
        width: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn sparse_gated_attention(
        &self,
        state: &mut Self::SparseAttnState,
        sparse_scratch: &mut Self::SparseScratch,
        heads: Heads,
        rotary_dim: usize,
        eps: f32,
        start_pos: usize,
        count: usize,
        q_and_gate: &Self::Buffer,
        k_in: &Self::Buffer,
        v_in: &Self::Buffer,
        q_norm: &Self::Vector,
        k_norm: &Self::Vector,
        rotations: &Self::Rotations,
        idx_q_raw: &Self::Buffer,
        idx_k_raw: &Self::Buffer,
        idx_q_norm: &Self::Vector,
        idx_k_norm: &Self::Vector,
        freqs: &Self::Vector,
        q_scratch: &mut Self::Buffer,
        gate_scratch: &mut Self::Buffer,
        k_scratch: &mut Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<()>;

    fn deltanet_multi_snap(
        &self,
        _state: &mut Self::DeltaState,
        _args: crate::ops::DeltaNet<'_, Self>,
        _snap0: Option<&mut Self::DeltaState>,
        _snap1: Option<&mut Self::DeltaState>,
    ) -> Result<bool> {
        Ok(false)
    }

    fn sync_device(&self) -> Result<()> {
        Ok(())
    }
}
