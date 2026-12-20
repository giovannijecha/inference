//! CPU implementation of `Qwen4Ops` delegating to generic `cpu/` primitives.

use super::ops::Qwen4Ops;
use crate::{
    Error, Result,
    cpu::{
        Cpu,
        attention::sparse_indexer::{
            CpuSparseIndexerSnapshot, CpuSparseIndexerState, SparseIndexConfig,
            attend_selected_gated,
        },
        math::{self, hyper},
        recurrent::dilated_conv::DilatedConvState,
    },
    ops::Heads,
    runtime::kv::{KvPrecision, SparseKvTier},
};

/// CPU-side sparse attention KV + indexer state for one full-attention layer.
pub(crate) struct CpuSparseAttnState {
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
    pub(crate) context: usize,
    pub(crate) indexer: CpuSparseIndexerState,
}

impl Qwen4Ops for Cpu {
    type SparseAttnState = CpuSparseAttnState;
    type SparseScratch = ();
    type DilatedState = DilatedConvState;
    type IndexerSnap = CpuSparseIndexerSnapshot;

    fn upload_f32(&self, dst: &mut Vec<f32>, src: &[f32]) -> Result<()> {
        if dst.len() < src.len() {
            return Err(Error::invalid("CPU upload buffer too small"));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn copy_row(&self, src: &Vec<f32>, row: usize, width: usize, dst: &mut Vec<f32>) -> Result<()> {
        dst[..width].copy_from_slice(&src[row * width..(row + 1) * width]);
        Ok(())
    }

    fn write_row(
        &self,
        src: &Vec<f32>,
        row: usize,
        width: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        dst[row * width..(row + 1) * width].copy_from_slice(&src[..width]);
        Ok(())
    }

    fn copy_rows(
        &self,
        src: &Vec<f32>,
        src_row: usize,
        dst: &mut Vec<f32>,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let len = rows * width;
        let s0 = src_row * width;
        let d0 = dst_row * width;
        dst[d0..d0 + len].copy_from_slice(&src[s0..s0 + len]);
        Ok(())
    }

    fn copy_delta_state(&self, src: &Self::DeltaState, dst: &mut Self::DeltaState) -> Result<()> {
        dst.copy_from(src);
        Ok(())
    }

    fn copy_dilated_state(&self, src: &DilatedConvState, dst: &mut DilatedConvState) -> Result<()> {
        dst.restore(&src.snapshot())
    }

    fn alloc_indexer_snap(&self, idx_cfg: SparseIndexConfig) -> Result<CpuSparseIndexerSnapshot> {
        Ok(CpuSparseIndexerSnapshot {
            len: 0,
            tail_k: vec![0.0_f32; idx_cfg.compress_ratio * idx_cfg.head_dim],
        })
    }

    fn capture_indexer_snap(
        &self,
        state: &CpuSparseAttnState,
        dst: &mut CpuSparseIndexerSnapshot,
    ) -> Result<()> {
        *dst = state.indexer.snapshot();
        Ok(())
    }

    fn restore_indexer(
        &self,
        state: &mut CpuSparseAttnState,
        snap: &CpuSparseIndexerSnapshot,
    ) -> Result<()> {
        state.indexer.restore(snap)
    }

    fn append_indexer_k_only(
        &self,
        state: &mut CpuSparseAttnState,
        idx_k_raw: &Vec<f32>,
        idx_k_norm: &Vec<f32>,
        freqs: &Vec<f32>,
        count: usize,
        eps: f32,
    ) -> Result<()> {
        state
            .indexer
            .append_keys(idx_k_raw, idx_k_norm, freqs, count, eps)
    }

    fn alloc_sparse_scratch(&self, _idx_cfg: SparseIndexConfig, _cap: usize) -> Result<()> {
        Ok(())
    }

    fn pack_eh_streams(
        &self,
        e_norm: &Vec<f32>,
        h_norm: &Vec<f32>,
        out: &mut Vec<f32>,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        hyper::pack_eh_streams(e_norm, h_norm, out, count, hc_count, width);
        Ok(())
    }

    fn alloc_dilated_state(
        &self,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<DilatedConvState> {
        DilatedConvState::new(channels, kernel, dilation)
    }

    fn reset_dilated_state(&self, state: &mut DilatedConvState) -> Result<()> {
        state.reset();
        Ok(())
    }

    fn alloc_sparse_attn_state(
        &self,
        heads: Heads,
        context: usize,
        _kv_precision: KvPrecision,
        _kv_tier: SparseKvTier,
        idx_cfg: SparseIndexConfig,
    ) -> Result<CpuSparseAttnState> {
        let kv_len = context
            .checked_mul(heads.kv_width())
            .ok_or_else(|| Error::invalid("CPU sparse KV size overflow"))?;
        Ok(CpuSparseAttnState {
            keys: vec![0.0_f32; kv_len],
            values: vec![0.0_f32; kv_len],
            context,
            indexer: CpuSparseIndexerState::new(idx_cfg, context)?,
        })
    }

    fn reset_sparse_attn_state(&self, state: &mut CpuSparseAttnState) -> Result<()> {
        state.keys.fill(0.0);
        state.values.fill(0.0);
        state.indexer.reset();
        Ok(())
    }

    fn repeat_streams(
        &self,
        input: &Vec<f32>,
        out: &mut Vec<f32>,
        count: usize,
        streams: usize,
        width: usize,
    ) -> Result<()> {
        hyper::repeat_streams(input, out, count, streams, width);
        Ok(())
    }

    fn grouped_rms_norm(
        &self,
        input: &Vec<f32>,
        weight: &Vec<f32>,
        out: &mut Vec<f32>,
        count: usize,
        groups: usize,
        group_width: usize,
        eps: f32,
    ) -> Result<()> {
        hyper::grouped_rms_norm(input, weight, out, count, groups, group_width, eps);
        Ok(())
    }

    fn hc_silu_and_inject(
        &self,
        proj: &Vec<f32>,
        low_out: &mut Vec<f32>,
        inject_out: Option<&mut Vec<f32>>,
        count: usize,
        hc_count: usize,
        low_rank: usize,
    ) -> Result<()> {
        hyper::hc_silu_and_inject(
            proj,
            low_out,
            inject_out.map(Vec::as_mut_slice),
            count,
            hc_count,
            low_rank,
        );
        Ok(())
    }

    fn hc_sigmoid_mean(
        &self,
        up: &Vec<f32>,
        normed: &Vec<f32>,
        mixed: &mut Vec<f32>,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        hyper::hc_sigmoid_mean(up, normed, mixed, count, hc_count, width);
        Ok(())
    }

    fn hc_inject_add(
        &self,
        hyper_buf: &mut Vec<f32>,
        branch: &Vec<f32>,
        inject: &Vec<f32>,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        hyper::hc_inject_add(hyper_buf, branch, inject, count, hc_count, width);
        Ok(())
    }

    fn ple_gate_value(
        &self,
        key_normed: &Vec<f32>,
        query_normed: &Vec<f32>,
        value: &Vec<f32>,
        gated_out: &mut Vec<f32>,
        count: usize,
        hc_count: usize,
        width: usize,
    ) -> Result<()> {
        hyper::ple_gate_value(
            key_normed,
            query_normed,
            value,
            gated_out,
            count,
            hc_count,
            width,
        );
        Ok(())
    }

    fn dilated_conv_silu_add(
        &self,
        state: &mut DilatedConvState,
        input: &Vec<f32>,
        residual: &Vec<f32>,
        weight: &Vec<f32>,
        out: &mut Vec<f32>,
        count: usize,
        _channels: usize,
        _kernel: usize,
        _dilation: usize,
    ) -> Result<()> {
        state.step_silu_add(input, residual, weight, out, count)
    }

    fn scale_add_sigmoid_gate(
        &self,
        dst: &mut Vec<f32>,
        src: &Vec<f32>,
        scalar_gate: &Vec<f32>,
        count: usize,
        width: usize,
    ) -> Result<()> {
        hyper::scale_add_sigmoid_gate(dst, src, scalar_gate, count, width);
        Ok(())
    }

    fn sparse_gated_attention(
        &self,
        state: &mut CpuSparseAttnState,
        _sparse_scratch: &mut (),
        heads: Heads,
        rotary_dim: usize,
        eps: f32,
        start_pos: usize,
        count: usize,
        q_and_gate: &Vec<f32>,
        k_in: &Vec<f32>,
        v_in: &Vec<f32>,
        q_norm: &Vec<f32>,
        k_norm: &Vec<f32>,
        rotations: &Vec<(f32, f32)>,
        idx_q_raw: &Vec<f32>,
        idx_k_raw: &Vec<f32>,
        idx_q_norm: &Vec<f32>,
        idx_k_norm: &Vec<f32>,
        freqs: &Vec<f32>,
        q_scratch: &mut Vec<f32>,
        gate_scratch: &mut Vec<f32>,
        _k_scratch: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        let hd = heads.width;
        let q_stride = heads.query_width();
        let kv_stride = heads.kv_width();
        let pairs = rotary_dim / 2;
        if start_pos + count > state.context {
            return Err(Error::invalid("CPU sparse attention context overflow"));
        }

        state
            .indexer
            .append_keys(idx_k_raw, idx_k_norm, freqs, count, eps)?;

        for t in 0..count {
            let rot = &rotations[t * pairs..(t + 1) * pairs];
            let pos = start_pos + t;
            for h in 0..heads.query {
                let src = &q_and_gate[(t * heads.query + h) * (2 * hd)..];
                let q_dst =
                    &mut q_scratch[(t * heads.query + h) * hd..(t * heads.query + h + 1) * hd];
                let g_dst =
                    &mut gate_scratch[(t * heads.query + h) * hd..(t * heads.query + h + 1) * hd];
                q_dst.copy_from_slice(&src[..hd]);
                g_dst.copy_from_slice(&src[hd..2 * hd]);
                math::rms_norm_in_place(q_dst, q_norm, eps);
                math::rope(&mut q_dst[..rotary_dim], rot);
            }
            let k_dst = &mut state.keys[pos * kv_stride..(pos + 1) * kv_stride];
            let v_dst = &mut state.values[pos * kv_stride..(pos + 1) * kv_stride];
            k_dst.copy_from_slice(&k_in[t * kv_stride..(t + 1) * kv_stride]);
            v_dst.copy_from_slice(&v_in[t * kv_stride..(t + 1) * kv_stride]);
            for h in 0..heads.kv {
                let kh = &mut k_dst[h * hd..(h + 1) * hd];
                math::rms_norm_in_place(kh, k_norm, eps);
                math::rope(&mut kh[..rotary_dim], rot);
            }
        }

        let idx_cfg = state.indexer.config();
        let q_idx_row = idx_cfg.num_q_heads * idx_cfg.head_dim;
        let cr = idx_cfg.compress_ratio;
        for t in 0..count {
            let pos = start_pos + t;
            let sel = state.indexer.select_blocks(
                &idx_q_raw[t * q_idx_row..(t + 1) * q_idx_row],
                idx_q_norm,
                freqs,
                pos,
                eps,
            )?;
            attend_selected_gated(
                heads,
                &q_scratch[t * q_stride..(t + 1) * q_stride],
                Some(&gate_scratch[t * q_stride..(t + 1) * q_stride]),
                &state.keys,
                &state.values,
                pos,
                cr,
                &sel,
                &mut output[t * q_stride..(t + 1) * q_stride],
            );
        }
        Ok(())
    }
}
