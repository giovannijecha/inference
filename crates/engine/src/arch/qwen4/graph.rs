//! Maximal contiguous GPU-segment CUDA Graph capture for Qwen4 decode (`count = 1`)
//! and speculative MTP verification (`count = 2..=3`). Breaks graphs only at
//! position-dependent `FullSparseGqa` attention and Host-RAM CPU MoE layers.

use super::{
    config::LayerKind,
    ops::Qwen4Ops,
    weights::{MixerWeights, Network},
    workspace::{LayerState, Workspace},
};
use crate::{Error, Result, ops::Batch, ops::DeltaNet};

#[derive(Clone, Copy)]
enum GpuUnit {
    Ple(usize),
    PreMixer(usize),
    DeltaNet(usize),
    PostMixerToRouter(usize),
    GpuMoe(usize),
    PostMoe(usize),
}

#[derive(Clone, Copy)]
enum BreakOp {
    SparseAttn(usize),
    CpuMoe(usize),
    End,
}

struct Segment {
    units: Vec<GpuUnit>,
    after: BreakOp,
}

pub(super) struct Qwen4Graphs<D: Qwen4Ops> {
    segments: Vec<Segment>,
    step1: Vec<D::Schedule>,
    verify2: Vec<D::Schedule>,
    verify3: Vec<D::Schedule>,
    primed: [bool; 3],
}

impl<D: Qwen4Ops> Qwen4Graphs<D> {
    pub(super) fn new(layers: &[LayerKind], full_gpu_mask: &[bool]) -> Self {
        let mut segments = Vec::new();
        let mut cur = Vec::new();
        for (idx, &kind) in layers.iter().enumerate() {
            cur.push(GpuUnit::Ple(idx));
            cur.push(GpuUnit::PreMixer(idx));
            match kind {
                LayerKind::DeltaNet => {
                    cur.push(GpuUnit::DeltaNet(idx));
                    cur.push(GpuUnit::PostMixerToRouter(idx));
                }
                LayerKind::FullSparseGqa { .. } => {
                    segments.push(Segment {
                        units: std::mem::take(&mut cur),
                        after: BreakOp::SparseAttn(idx),
                    });
                    cur.push(GpuUnit::PostMixerToRouter(idx));
                }
            }
            if full_gpu_mask.get(idx).copied().unwrap_or(false) {
                cur.push(GpuUnit::GpuMoe(idx));
                cur.push(GpuUnit::PostMoe(idx));
            } else {
                segments.push(Segment {
                    units: std::mem::take(&mut cur),
                    after: BreakOp::CpuMoe(idx),
                });
                cur.push(GpuUnit::PostMoe(idx));
            }
        }
        if !cur.is_empty() {
            segments.push(Segment {
                units: cur,
                after: BreakOp::End,
            });
        }
        let n = segments.len();
        Self {
            segments,
            step1: (0..n).map(|_| D::Schedule::default()).collect(),
            verify2: (0..n).map(|_| D::Schedule::default()).collect(),
            verify3: (0..n).map(|_| D::Schedule::default()).collect(),
            primed: [false; 3],
        }
    }
}

impl<D: Qwen4Ops + 'static> Network<D>
where
    D::Buffer: 'static,
{
    /// Executes all `main_layers` using maximal contiguous CUDA Graph segments for
    /// `count in 1..=3`. When `with_snaps` is true, captures per-token DeltaNet,
    /// PLE-conv, and SparseIndexer snapshots for exact MTP rollback.
    pub(super) fn run_main_layers_graphed(
        &self,
        batch: Batch,
        tokens: &[u32],
        work: &mut Workspace<D>,
        with_snaps: bool,
    ) -> Result<()> {
        let count = batch.count;
        debug_assert!((1..=3).contains(&count));
        let slot_idx = count - 1;
        let use_graph = work.graphs.primed[slot_idx] && self.device.supports_cuda_graphs();
        let n_seg = work.graphs.segments.len();

        let mut scheds = if use_graph {
            match count {
                1 => std::mem::take(&mut work.graphs.step1),
                2 => std::mem::take(&mut work.graphs.verify2),
                _ => std::mem::take(&mut work.graphs.verify3),
            }
        } else {
            Vec::new()
        };

        let prof = std::env::var_os("INFERENCE_QWEN4_TRUNK_PROF").is_some();
        let (mut seg_ns, mut sparse_ns, mut moe_ns) = (0_u64, 0_u64, 0_u64);
        let mut run_res = Ok(());
        #[allow(clippy::needless_range_loop)]
        for s_idx in 0..n_seg {
            let after = work.graphs.segments[s_idx].after;
            let t0 = prof.then(std::time::Instant::now);
            let seg_res = if use_graph {
                let d = &self.device;
                d.execute_schedule(&mut scheds[s_idx], || {
                    self.exec_segment(s_idx, count, with_snaps, work)
                })
            } else {
                self.exec_segment(s_idx, count, with_snaps, work)
            };
            if let Err(err) = seg_res {
                run_res = Err(err);
                break;
            }
            if let Some(ts) = t0 {
                let _ = self.device.sync_device();
                seg_ns += ts.elapsed().as_nanos() as u64;
            }
            let t1 = prof.then(std::time::Instant::now);
            let break_res = match after {
                BreakOp::SparseAttn(idx) => {
                    self.exec_sparse_attn(idx, batch, tokens, with_snaps, work)
                }
                BreakOp::CpuMoe(idx) => self.run_routed_moe(idx, count, &mut work.scratch),
                BreakOp::End => Ok(()),
            };
            if let Err(err) = break_res {
                run_res = Err(err);
                break;
            }
            if let Some(ts) = t1 {
                let _ = self.device.sync_device();
                let dt = ts.elapsed().as_nanos() as u64;
                match after {
                    BreakOp::SparseAttn(_) => sparse_ns += dt,
                    BreakOp::CpuMoe(_) => moe_ns += dt,
                    BreakOp::End => {}
                }
            }
        }
        if prof && batch.start.is_multiple_of(32) {
            eprintln!(
                "TRUNK_PROF pos={} count={} graph={} seg={:.2}ms sparse={:.2}ms moe={:.2}ms sum={:.2}ms",
                batch.start,
                count,
                use_graph,
                seg_ns as f64 / 1e6,
                sparse_ns as f64 / 1e6,
                moe_ns as f64 / 1e6,
                (seg_ns + sparse_ns + moe_ns) as f64 / 1e6,
            );
        }

        if use_graph {
            match count {
                1 => work.graphs.step1 = scheds,
                2 => work.graphs.verify2 = scheds,
                _ => work.graphs.verify3 = scheds,
            }
        }
        run_res?;
        work.graphs.primed[slot_idx] = true;
        Ok(())
    }

    fn exec_segment(
        &self,
        seg_idx: usize,
        count: usize,
        with_snaps: bool,
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let n_units = work.graphs.segments[seg_idx].units.len();
        let has_ple = self.ple_table.is_some();
        let d = &self.device;
        let cfg = &self.config;
        let w = cfg.width;

        for u_idx in 0..n_units {
            let unit = work.graphs.segments[seg_idx].units[u_idx];
            match unit {
                GpuUnit::Ple(idx) => {
                    if has_ple && self.layers[idx].ple.is_some() {
                        if with_snaps {
                            self.run_ple_snaps(idx, count, work)?;
                        } else if let (Some(pw), Some(conv_st)) =
                            (&self.layers[idx].ple, &mut work.ple_conv_states[idx])
                        {
                            self.run_ple(pw, conv_st, count, &mut work.scratch)?;
                        }
                    }
                }
                GpuUnit::PreMixer(idx) => {
                    let layer = &self.layers[idx];
                    self.run_hc_mix(&layer.hc_attn, count, &mut work.scratch)?;
                    match &layer.mixer {
                        MixerWeights::DeltaNet(dw) => {
                            d.project_group(
                                [&dw.qkv_gate, &dw.beta_alpha],
                                &work.scratch.mixed,
                                [&mut work.scratch.qkv_gate, &mut work.scratch.beta_alpha],
                                count,
                            )?;
                        }
                        MixerWeights::FullSparseGqa(aw) => {
                            d.project_group(
                                [&aw.q, &aw.k, &aw.v, &aw.idx_q_proj, &aw.idx_k_proj],
                                &work.scratch.mixed,
                                [
                                    &mut work.scratch.q_and_gate,
                                    &mut work.scratch.k_in,
                                    &mut work.scratch.v_in,
                                    &mut work.scratch.idx_q,
                                    &mut work.scratch.idx_k,
                                ],
                                count,
                            )?;
                        }
                    }
                }
                GpuUnit::DeltaNet(idx) => {
                    let MixerWeights::DeltaNet(dw) = &self.layers[idx].mixer else {
                        return Err(Error::invalid("expected DeltaNet weights"));
                    };
                    let LayerState::DeltaNet(st) = &mut work.states[idx] else {
                        return Err(Error::invalid("expected DeltaNet state"));
                    };
                    if with_snaps {
                        let ms = work.mtp.as_mut().expect("mtp workspace");
                        let qkv_w = cfg.ssm_qkv_gate_dim();
                        let ba_w = 2 * cfg.ssm_num_v_heads;
                        let val_w = cfg.ssm_value_dim();
                        let [s0_vec, s1_vec] = &mut ms.snap_delta;
                        let used_fused = d.deltanet_multi_snap(
                            st,
                            DeltaNet {
                                count,
                                conv_kernel: cfg.ssm_conv_kernel,
                                num_k_heads: cfg.ssm_num_k_heads,
                                num_v_heads: cfg.ssm_num_v_heads,
                                key_head_dim: cfg.ssm_key_head_dim,
                                value_head_dim: cfg.ssm_value_head_dim,
                                cyclic_k_heads: true,
                                sigmoid_gate: true,
                                epsilon: cfg.epsilon,
                                qkv_in: &work.scratch.qkv_gate,
                                qkv_stride: qkv_w,
                                z_in: &work.scratch.qkv_gate,
                                z_stride: qkv_w,
                                z_offset: cfg.ssm_qkv_dim(),
                                beta_in: &work.scratch.beta_alpha,
                                beta_stride: ba_w,
                                beta_offset: 0,
                                alpha_in: &work.scratch.beta_alpha,
                                alpha_stride: ba_w,
                                alpha_offset: cfg.ssm_num_v_heads,
                                conv_weight: &dw.conv1d,
                                ssm_a: &dw.ssm_a,
                                dt_bias: &dw.dt_bias,
                                norm_weight: &dw.norm,
                                conv_scratch: &mut work.scratch.conv_scratch,
                                output: &mut work.scratch.delta_out,
                            },
                            (count > 1).then(|| s0_vec[idx].as_mut()).flatten(),
                            (count > 2).then(|| s1_vec[idx].as_mut()).flatten(),
                        )?;
                        if !used_fused {
                            for t in 0..count {
                                d.copy_row(&work.scratch.qkv_gate, t, qkv_w, &mut ms.row_a)?;
                                d.copy_row(&work.scratch.beta_alpha, t, ba_w, &mut ms.row_b)?;
                                d.deltanet(
                                    st,
                                    DeltaNet {
                                        count: 1,
                                        conv_kernel: cfg.ssm_conv_kernel,
                                        num_k_heads: cfg.ssm_num_k_heads,
                                        num_v_heads: cfg.ssm_num_v_heads,
                                        key_head_dim: cfg.ssm_key_head_dim,
                                        value_head_dim: cfg.ssm_value_head_dim,
                                        cyclic_k_heads: true,
                                        sigmoid_gate: true,
                                        epsilon: cfg.epsilon,
                                        qkv_in: &ms.row_a,
                                        qkv_stride: qkv_w,
                                        z_in: &ms.row_a,
                                        z_stride: qkv_w,
                                        z_offset: cfg.ssm_qkv_dim(),
                                        beta_in: &ms.row_b,
                                        beta_stride: ba_w,
                                        beta_offset: 0,
                                        alpha_in: &ms.row_b,
                                        alpha_stride: ba_w,
                                        alpha_offset: cfg.ssm_num_v_heads,
                                        conv_weight: &dw.conv1d,
                                        ssm_a: &dw.ssm_a,
                                        dt_bias: &dw.dt_bias,
                                        norm_weight: &dw.norm,
                                        conv_scratch: &mut work.scratch.conv_scratch,
                                        output: &mut ms.row_out,
                                    },
                                )?;
                                d.write_row(&ms.row_out, t, val_w, &mut work.scratch.delta_out)?;
                                if t + 1 < count
                                    && let Some(dst) = ms.snap_delta[t][idx].as_mut()
                                {
                                    d.copy_delta_state(st, dst)?;
                                }
                            }
                        }
                    } else {
                        d.deltanet(
                            st,
                            DeltaNet {
                                count,
                                conv_kernel: cfg.ssm_conv_kernel,
                                num_k_heads: cfg.ssm_num_k_heads,
                                num_v_heads: cfg.ssm_num_v_heads,
                                key_head_dim: cfg.ssm_key_head_dim,
                                value_head_dim: cfg.ssm_value_head_dim,
                                cyclic_k_heads: true,
                                sigmoid_gate: true,
                                epsilon: cfg.epsilon,
                                qkv_in: &work.scratch.qkv_gate,
                                qkv_stride: cfg.ssm_qkv_gate_dim(),
                                z_in: &work.scratch.qkv_gate,
                                z_stride: cfg.ssm_qkv_gate_dim(),
                                z_offset: cfg.ssm_qkv_dim(),
                                beta_in: &work.scratch.beta_alpha,
                                beta_stride: 2 * cfg.ssm_num_v_heads,
                                beta_offset: 0,
                                alpha_in: &work.scratch.beta_alpha,
                                alpha_stride: 2 * cfg.ssm_num_v_heads,
                                alpha_offset: cfg.ssm_num_v_heads,
                                conv_weight: &dw.conv1d,
                                ssm_a: &dw.ssm_a,
                                dt_bias: &dw.dt_bias,
                                norm_weight: &dw.norm,
                                conv_scratch: &mut work.scratch.conv_scratch,
                                output: &mut work.scratch.delta_out,
                            },
                        )?;
                    }
                }
                GpuUnit::PostMixerToRouter(idx) => {
                    let layer = &self.layers[idx];
                    match &layer.mixer {
                        MixerWeights::DeltaNet(dw) => {
                            d.project(
                                &dw.out,
                                &work.scratch.delta_out,
                                &mut work.scratch.branch,
                                count,
                            )?;
                        }
                        MixerWeights::FullSparseGqa(aw) => {
                            d.project(
                                &aw.output,
                                &work.scratch.attn_out,
                                &mut work.scratch.branch,
                                count,
                            )?;
                        }
                    }
                    d.hc_inject_add(
                        &mut work.scratch.hyper,
                        &work.scratch.branch,
                        &work.scratch.hc_inject,
                        count,
                        cfg.hc_count,
                        w,
                    )?;
                    self.run_hc_mix(&layer.hc_ffn, count, &mut work.scratch)?;
                    d.project(
                        &layer.router,
                        &work.scratch.mixed,
                        &mut work.scratch.router,
                        count,
                    )?;
                }
                GpuUnit::GpuMoe(idx) => {
                    self.run_routed_moe(idx, count, &mut work.scratch)?;
                }
                GpuUnit::PostMoe(idx) => {
                    let layer = &self.layers[idx];
                    self.run_shared_expert(&layer.shared, count, &mut work.scratch)?;
                    d.hc_inject_add(
                        &mut work.scratch.hyper,
                        &work.scratch.branch,
                        &work.scratch.hc_inject,
                        count,
                        cfg.hc_count,
                        w,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn exec_sparse_attn(
        &self,
        idx: usize,
        batch: Batch,
        _tokens: &[u32],
        with_snaps: bool,
        work: &mut Workspace<D>,
    ) -> Result<()> {
        let d = &self.device;
        let cfg = &self.config;
        let count = batch.count;
        let MixerWeights::FullSparseGqa(aw) = &self.layers[idx].mixer else {
            return Err(Error::invalid("expected FullSparseGqa weights"));
        };
        let LayerState::FullSparseGqa(st) = &mut work.states[idx] else {
            return Err(Error::invalid("expected FullSparseGqa state"));
        };
        if with_snaps {
            let ms = work.mtp.as_mut().expect("mtp workspace");
            if let Some(dst) = ms.snap_indexer[0][idx].as_mut() {
                d.capture_indexer_snap(st, dst)?;
            }
            if let Some(k_buf) = ms.snap_idx_k[idx].as_mut() {
                d.copy_rows(
                    &work.scratch.idx_k,
                    0,
                    k_buf,
                    0,
                    count,
                    cfg.indexer.head_dim,
                )?;
            }
        }
        d.sparse_gated_attention(
            st,
            &mut work.scratch.sparse_scratch,
            cfg.heads,
            cfg.rotary_dim,
            cfg.epsilon,
            batch.start,
            count,
            &work.scratch.q_and_gate,
            &work.scratch.k_in,
            &work.scratch.v_in,
            &aw.q_norm,
            &aw.k_norm,
            &work.scratch.rotations,
            &work.scratch.idx_q,
            &work.scratch.idx_k,
            &aw.idx_q_norm,
            &aw.idx_k_norm,
            &self.rotary_freqs,
            &mut work.scratch.q_scratch,
            &mut work.scratch.gate_scratch,
            &mut work.scratch.k_scratch,
            &mut work.scratch.attn_out,
        )
    }
}
