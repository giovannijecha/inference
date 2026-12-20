//! CPU causal depthwise conv1d + Gated DeltaNet linear-attention recurrence.

use crate::{Error, Result, cpu::Cpu, ops::DeltaNet};

/// F32 causal depthwise convolution + Gated DeltaNet recurrent state on CPU.
pub(crate) struct CpuDeltaState {
    conv_history: Vec<f32>, // [conv_dim, conv_kernel - 1]
    recurrent: Vec<f32>,    // [num_v_heads, key_head_dim, value_head_dim]
}

impl CpuDeltaState {
    pub(crate) fn copy_from(&mut self, src: &Self) {
        self.conv_history.copy_from_slice(&src.conv_history);
        self.recurrent.copy_from_slice(&src.recurrent);
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

pub(crate) fn reset_state(state: &mut CpuDeltaState) {
    state.conv_history.fill(0.0);
    state.recurrent.fill(0.0);
}

pub(crate) fn allocate_state(
    conv_dim: usize,
    conv_kernel: usize,
    num_v_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
) -> Result<CpuDeltaState> {
    let hist_len = conv_dim
        .checked_mul(conv_kernel.saturating_sub(1))
        .ok_or_else(|| Error::invalid("conv state size overflow"))?;
    let rec_len = num_v_heads
        .checked_mul(key_head_dim)
        .and_then(|n| n.checked_mul(value_head_dim))
        .ok_or_else(|| Error::invalid("deltanet state size overflow"))?;
    let mut conv_history = Vec::new();
    conv_history
        .try_reserve_exact(hist_len)
        .map_err(|_| Error::invalid("could not allocate conv history"))?;
    conv_history.resize(hist_len, 0.0);
    let mut recurrent = Vec::new();
    recurrent
        .try_reserve_exact(rec_len)
        .map_err(|_| Error::invalid("could not allocate deltanet state"))?;
    recurrent.resize(rec_len, 0.0);
    Ok(CpuDeltaState {
        conv_history,
        recurrent,
    })
}

pub(crate) fn step(cpu: &Cpu, state: &mut CpuDeltaState, args: DeltaNet<'_, Cpu>) -> Result<()> {
    let count = args.count;
    let conv_k = args.conv_kernel;
    let hist_len = conv_k.saturating_sub(1);
    let nk = args.num_k_heads;
    let nv = args.num_v_heads;
    let kd = args.key_head_dim;
    let vd = args.value_head_dim;
    let key_dim = nk * kd;
    let value_dim = nv * vd;
    let conv_dim = 2 * key_dim + value_dim;
    let eps = args.epsilon;

    if args.conv_scratch.len() < count * conv_dim || args.output.len() < count * value_dim {
        return Err(Error::invalid("deltanet scratch buffer too small"));
    }

    #[derive(Clone, Copy)]
    struct MutPtr(*mut f32);
    impl MutPtr {
        #[inline]
        fn ptr(&self) -> *mut f32 {
            self.0
        }
    }
    // SAFETY: parallel workers always operate on disjoint channel (`c`) or
    // value-head (`vh`) slices across all `t in 0..count`.
    unsafe impl Sync for MutPtr {}

    // 1. Causal depthwise conv1d + SiLU over conv_dim channels (parallel over `c`).
    let hist_ptr = MutPtr(state.conv_history.as_mut_ptr());
    let conv_out_ptr = MutPtr(args.conv_scratch.as_mut_ptr());
    let qkv_in: &[f32] = args.qkv_in;
    let conv_weight: &[f32] = args.conv_weight;
    let qkv_stride = args.qkv_stride;
    let run_conv = |first_c: usize, end_c: usize| {
        for c in first_c..end_c {
            // SAFETY: each worker owns disjoint channel slice `c * hist_len .. (c + 1) * hist_len`.
            let hist = unsafe {
                std::slice::from_raw_parts_mut(hist_ptr.ptr().add(c * hist_len), hist_len)
            };
            let w = &conv_weight[c * conv_k..(c + 1) * conv_k];
            for t in 0..count {
                let x = qkv_in[t * qkv_stride + c];
                let mut acc = 0.0_f32;
                for k in 0..hist_len {
                    acc = hist[k].mul_add(w[k], acc);
                }
                acc = x.mul_add(w[hist_len], acc);
                for k in 0..hist_len.saturating_sub(1) {
                    hist[k] = hist[k + 1];
                }
                if hist_len > 0 {
                    hist[hist_len - 1] = x;
                }
                // SAFETY: each worker writes disjoint column `c` of row `t`.
                unsafe {
                    *conv_out_ptr.ptr().add(t * conv_dim + c) = acc * sigmoid_f32(acc);
                }
            }
        }
    };
    #[cfg(target_arch = "x86_64")]
    if let Some(team) = cpu.team()
        && conv_dim >= 256
    {
        team.parallel_for(conv_dim, &run_conv)?;
    } else {
        run_conv(0, conv_dim);
    }
    #[cfg(not(target_arch = "x86_64"))]
    run_conv(0, conv_dim);

    // 2. Gated DeltaNet F32 recurrence + gated RMSNorm per value head.
    // Looping over `vh` outermost keeps each head's [kd, vd] state matrix L2-hot
    // across all `count` tokens and partitions cleanly across `cpu.team()`.
    let q_scale = (kd as f32).sqrt().recip();
    let group = nv / nk;
    #[cfg(target_arch = "x86_64")]
    let fast_delta = cpu.kernel() == crate::CpuKernel::AvxVnni && vd.is_multiple_of(8);
    #[cfg(not(target_arch = "x86_64"))]
    let fast_delta = false;

    let rec_ptr = MutPtr(state.recurrent.as_mut_ptr());
    let out_ptr = MutPtr(args.output.as_mut_ptr());
    let conv_scratch: &[f32] = args.conv_scratch;
    let z_in: &[f32] = args.z_in;
    let beta_in: &[f32] = args.beta_in;
    let alpha_in: &[f32] = args.alpha_in;
    let ssm_a: &[f32] = args.ssm_a;
    let dt_bias: &[f32] = args.dt_bias;
    let norm_weight: &[f32] = args.norm_weight;
    let z_stride = args.z_stride;
    let z_offset = args.z_offset;
    let beta_stride = args.beta_stride;
    let beta_offset = args.beta_offset;
    let alpha_stride = args.alpha_stride;
    let alpha_offset = args.alpha_offset;
    let cyclic_k_heads = args.cyclic_k_heads;
    let sigmoid_gate = args.sigmoid_gate;

    let run_heads = |first_vh: usize, end_vh: usize| {
        let mut q_buf = [0.0_f32; 256];
        let mut k_buf = [0.0_f32; 256];
        let mut kv_buf = [0.0_f32; 256];
        let mut y_buf = [0.0_f32; 256];
        let mut q_heap;
        let mut k_heap;
        let mut kv_heap;
        let mut y_heap;
        let q_normed: &mut [f32] = if kd <= 256 {
            &mut q_buf[..kd]
        } else {
            q_heap = vec![0.0_f32; kd];
            &mut q_heap
        };
        let k_normed: &mut [f32] = if kd <= 256 {
            &mut k_buf[..kd]
        } else {
            k_heap = vec![0.0_f32; kd];
            &mut k_heap
        };
        let kv_mem: &mut [f32] = if vd <= 256 {
            &mut kv_buf[..vd]
        } else {
            kv_heap = vec![0.0_f32; vd];
            &mut kv_heap
        };
        let y_head: &mut [f32] = if vd <= 256 {
            &mut y_buf[..vd]
        } else {
            y_heap = vec![0.0_f32; vd];
            &mut y_heap
        };

        for vh in first_vh..end_vh {
            let kh = if cyclic_k_heads { vh % nk } else { vh / group };
            let head_elems = kd * vd;
            // SAFETY: `vh` ranges are disjoint across parallel workers.
            let s_mat = unsafe {
                std::slice::from_raw_parts_mut(rec_ptr.ptr().add(vh * head_elems), head_elems)
            };

            for t in 0..count {
                let row = &conv_scratch[t * conv_dim..(t + 1) * conv_dim];
                let z_row = &z_in[t * z_stride + z_offset..];
                let b_row = &beta_in[t * beta_stride + beta_offset..];
                let a_row = &alpha_in[t * alpha_stride + alpha_offset..];

                let q_raw = &row[kh * kd..(kh + 1) * kd];
                let k_raw = &row[key_dim + kh * kd..key_dim + (kh + 1) * kd];
                let v_raw = &row[2 * key_dim + vh * vd..2 * key_dim + (vh + 1) * vd];

                let q_inv = (q_raw.iter().map(|&v| v * v).sum::<f32>() + eps)
                    .sqrt()
                    .recip()
                    * q_scale;
                let k_inv = (k_raw.iter().map(|&v| v * v).sum::<f32>() + eps)
                    .sqrt()
                    .recip();
                for i in 0..kd {
                    q_normed[i] = q_raw[i] * q_inv;
                    k_normed[i] = k_raw[i] * k_inv;
                }

                let beta = sigmoid_f32(b_row[vh]);
                let g = ssm_a[vh] * softplus_f32(a_row[vh] + dt_bias[vh]);
                let decay = g.exp();

                if fast_delta {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `CpuKernel::AvxVnni` validated AVX2 + FMA and `vd % 8 == 0`.
                    unsafe {
                        crate::cpu::math::simd_ops::deltanet_step_avx2(
                            s_mat, k_normed, q_normed, v_raw, decay, beta, kd, vd, kv_mem, y_head,
                        );
                    }
                } else {
                    kv_mem.fill(0.0);
                    for i in 0..kd {
                        let s_row = &mut s_mat[i * vd..(i + 1) * vd];
                        let ki = k_normed[i];
                        for j in 0..vd {
                            let decayed = s_row[j] * decay;
                            s_row[j] = decayed;
                            kv_mem[j] = decayed.mul_add(ki, kv_mem[j]);
                        }
                    }
                    y_head.fill(0.0);
                    for i in 0..kd {
                        let s_row = &mut s_mat[i * vd..(i + 1) * vd];
                        let ki = k_normed[i];
                        let qi = q_normed[i];
                        for j in 0..vd {
                            let delta = (v_raw[j] - kv_mem[j]) * beta;
                            let s_new = ki.mul_add(delta, s_row[j]);
                            s_row[j] = s_new;
                            y_head[j] = s_new.mul_add(qi, y_head[j]);
                        }
                    }
                }

                let rms = (y_head.iter().map(|&v| v * v).sum::<f32>() / (vd as f32) + eps)
                    .sqrt()
                    .recip();
                let z_head = &z_row[vh * vd..(vh + 1) * vd];
                // SAFETY: each worker writes only `vh * vd .. (vh + 1) * vd` in row `t`.
                let dst_head = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.ptr().add(t * value_dim + vh * vd), vd)
                };
                for j in 0..vd {
                    let sig = sigmoid_f32(z_head[j]);
                    let gate = if sigmoid_gate { sig } else { z_head[j] * sig };
                    dst_head[j] = y_head[j] * rms * norm_weight[j] * gate;
                }
            }
        }
    };

    #[cfg(target_arch = "x86_64")]
    if let Some(team) = cpu.team()
        && nv >= 2
    {
        return team.parallel_for(nv, &run_heads);
    }
    run_heads(0, nv);
    Ok(())
}
