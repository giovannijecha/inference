//! CUDA vs CPU scalar parity tests for multi-stream residual (hyper-connection),
//! per-layer embedding gating, and causal dilated 1D convolution primitives.

use super::{close, download, gpu, values};
use crate::{
    cpu::{math::hyper, recurrent::dilated_conv::DilatedConvState},
    ops::Ops,
};

#[test]
#[ignore = "requires a CUDA device"]
fn hyper_connection_and_ple_ops_match_cpu_scalar() {
    let d = gpu();
    let _guard = d.enter().unwrap();

    let count = 5;
    let hc_count = 4;
    let width = 128;
    let low_rank = 32;
    let row_width = hc_count * width;
    let eps = 1e-6_f32;

    // 1. repeat_streams
    let emb = values(count * width, 11);
    let mut cpu_hyper = vec![0.0_f32; count * row_width];
    hyper::repeat_streams(&emb, &mut cpu_hyper, count, hc_count, width);
    let gpu_emb = d.vector(emb).unwrap();
    let mut gpu_hyper = d.scratch(count * row_width).unwrap();
    d.repeat_streams(&gpu_emb, &mut gpu_hyper, count, hc_count, width)
        .unwrap();
    close(&download(&gpu_hyper, cpu_hyper.len()), &cpu_hyper, 0.0);

    // 2. grouped_rms_norm
    let hyper_in = values(count * row_width, 19);
    let norm_w: Vec<f32> = values(row_width, 23)
        .into_iter()
        .map(|v| 1.0 + 0.25 * v)
        .collect();
    let mut cpu_normed = vec![0.0_f32; count * row_width];
    hyper::grouped_rms_norm(
        &hyper_in,
        &norm_w,
        &mut cpu_normed,
        count,
        hc_count,
        width,
        eps,
    );
    let gpu_hyper_in = d.vector(hyper_in).unwrap();
    let gpu_norm_w = d.vector(norm_w).unwrap();
    let mut gpu_normed = d.scratch(count * row_width).unwrap();
    d.grouped_rms_norm(
        &gpu_hyper_in,
        &gpu_norm_w,
        &mut gpu_normed,
        count,
        hc_count,
        width,
        eps,
    )
    .unwrap();
    close(&download(&gpu_normed, cpu_normed.len()), &cpu_normed, 1e-5);

    // 3. hc_silu_and_inject (with and without inject)
    let proj_with = values(count * (low_rank + hc_count), 31);
    let mut cpu_low = vec![0.0_f32; count * low_rank];
    let mut cpu_inj = vec![0.0_f32; count * hc_count];
    hyper::hc_silu_and_inject(
        &proj_with,
        &mut cpu_low,
        Some(&mut cpu_inj),
        count,
        hc_count,
        low_rank,
    );
    let gpu_proj = d.vector(proj_with).unwrap();
    let mut gpu_low = d.scratch(count * low_rank).unwrap();
    let mut gpu_inj = d.scratch(count * hc_count).unwrap();
    d.hc_silu_and_inject(
        &gpu_proj,
        &mut gpu_low,
        Some(&mut gpu_inj),
        count,
        hc_count,
        low_rank,
    )
    .unwrap();
    close(&download(&gpu_low, cpu_low.len()), &cpu_low, 1e-5);
    close(&download(&gpu_inj, cpu_inj.len()), &cpu_inj, 1e-5);

    let proj_only = values(count * low_rank, 37);
    let mut cpu_low_only = vec![0.0_f32; count * low_rank];
    hyper::hc_silu_and_inject(
        &proj_only,
        &mut cpu_low_only,
        None,
        count,
        hc_count,
        low_rank,
    );
    let gpu_proj_only = d.vector(proj_only).unwrap();
    d.hc_silu_and_inject(
        &gpu_proj_only,
        &mut gpu_low,
        None,
        count,
        hc_count,
        low_rank,
    )
    .unwrap();
    close(&download(&gpu_low, cpu_low_only.len()), &cpu_low_only, 1e-5);

    // 4. hc_sigmoid_mean
    let up = values(count * row_width, 41);
    let mut cpu_mixed = vec![0.0_f32; count * width];
    hyper::hc_sigmoid_mean(&up, &cpu_normed, &mut cpu_mixed, count, hc_count, width);
    let gpu_up = d.vector(up).unwrap();
    let mut gpu_mixed = d.scratch(count * width).unwrap();
    d.hc_sigmoid_mean(&gpu_up, &gpu_normed, &mut gpu_mixed, count, hc_count, width)
        .unwrap();
    close(&download(&gpu_mixed, cpu_mixed.len()), &cpu_mixed, 1e-5);

    // 5. hc_inject_add
    let branch = values(count * width, 43);
    let mut cpu_resid = values(count * row_width, 47);
    let mut gpu_resid = d.vector(cpu_resid.clone()).unwrap();
    let gpu_branch = d.vector(branch.clone()).unwrap();
    hyper::hc_inject_add(&mut cpu_resid, &branch, &cpu_inj, count, hc_count, width);
    d.hc_inject_add(
        &mut gpu_resid,
        &gpu_branch,
        &gpu_inj,
        count,
        hc_count,
        width,
    )
    .unwrap();
    close(&download(&gpu_resid, cpu_resid.len()), &cpu_resid, 1e-5);

    // 6. ple_gate_value (including negative, positive, and near-zero dots)
    let key = values(count * row_width, 53);
    let query = values(count * row_width, 59);
    let value = values(count * width, 61);
    let mut cpu_gated = vec![0.0_f32; count * row_width];
    hyper::ple_gate_value(&key, &query, &value, &mut cpu_gated, count, hc_count, width);
    let gpu_key = d.vector(key).unwrap();
    let gpu_query = d.vector(query).unwrap();
    let gpu_value = d.vector(value).unwrap();
    let mut gpu_gated = d.scratch(count * row_width).unwrap();
    d.ple_gate_value(
        &gpu_key,
        &gpu_query,
        &gpu_value,
        &mut gpu_gated,
        count,
        hc_count,
        width,
    )
    .unwrap();
    close(&download(&gpu_gated, cpu_gated.len()), &cpu_gated, 1e-5);
}

#[test]
#[ignore = "requires a CUDA device"]
fn dilated_conv1d_silu_add_matches_cpu_batch_and_incremental() {
    let d = gpu();
    let _guard = d.enter().unwrap();

    let channels = 300;
    let kernel_size = 4;
    let dilation = 3;
    let state_len = (kernel_size - 1) * dilation; // 9
    let total_tokens = 15;

    let input = values(total_tokens * channels, 67);
    let residual = values(total_tokens * channels, 71);
    let weight = values(kernel_size * channels, 73);

    // Batch CPU reference
    let mut cpu_batch_state = DilatedConvState::new(channels, kernel_size, dilation).unwrap();
    let mut cpu_batch_out = vec![0.0_f32; total_tokens * channels];
    cpu_batch_state
        .step_silu_add(&input, &residual, &weight, &mut cpu_batch_out, total_tokens)
        .unwrap();

    // Incremental CPU check (chunks: 1, 4, 2, 8 -> sums to 15) + snapshot/restore
    let mut cpu_inc_state = DilatedConvState::new(channels, kernel_size, dilation).unwrap();
    let mut cpu_inc_out = vec![0.0_f32; total_tokens * channels];
    let mut cursor = 0;
    for chunk in [1, 4, 2, 8] {
        let snap = cpu_inc_state.snapshot();
        cpu_inc_state
            .step_silu_add(
                &input[cursor * channels..(cursor + chunk) * channels],
                &residual[cursor * channels..(cursor + chunk) * channels],
                &weight,
                &mut cpu_inc_out[cursor * channels..(cursor + chunk) * channels],
                chunk,
            )
            .unwrap();
        // Verify restore produces identical output on replay
        cpu_inc_state.restore(&snap).unwrap();
        cpu_inc_state
            .step_silu_add(
                &input[cursor * channels..(cursor + chunk) * channels],
                &residual[cursor * channels..(cursor + chunk) * channels],
                &weight,
                &mut cpu_inc_out[cursor * channels..(cursor + chunk) * channels],
                chunk,
            )
            .unwrap();
        cursor += chunk;
    }
    close(&cpu_inc_out, &cpu_batch_out, 1e-6);

    // Batch GPU check
    let gpu_in = d.vector(input.clone()).unwrap();
    let gpu_res = d.vector(residual.clone()).unwrap();
    let gpu_w = d.vector(weight).unwrap();
    let mut gpu_state = d.scratch(state_len * channels).unwrap();
    gpu_state.clear().unwrap();
    let mut gpu_out = d.scratch(total_tokens * channels).unwrap();
    d.dilated_conv1d_silu_add(
        &gpu_in,
        &gpu_res,
        &gpu_w,
        &mut gpu_state,
        &mut gpu_out,
        total_tokens,
        channels,
        kernel_size,
        dilation,
    )
    .unwrap();
    close(
        &download(&gpu_out, cpu_batch_out.len()),
        &cpu_batch_out,
        1e-5,
    );

    // Incremental GPU check (chunks: 1, 4, 2, 8)
    let mut gpu_inc_state = d.scratch(state_len * channels).unwrap();
    gpu_inc_state.clear().unwrap();
    let mut gpu_inc_out = vec![0.0_f32; total_tokens * channels];
    cursor = 0;
    for chunk in [1, 4, 2, 8] {
        let g_in = d
            .vector(input[cursor * channels..(cursor + chunk) * channels].to_vec())
            .unwrap();
        let g_res = d
            .vector(residual[cursor * channels..(cursor + chunk) * channels].to_vec())
            .unwrap();
        let mut g_out = d.scratch(chunk * channels).unwrap();
        d.dilated_conv1d_silu_add(
            &g_in,
            &g_res,
            &gpu_w,
            &mut gpu_inc_state,
            &mut g_out,
            chunk,
            channels,
            kernel_size,
            dilation,
        )
        .unwrap();
        gpu_inc_out[cursor * channels..(cursor + chunk) * channels]
            .copy_from_slice(&download(&g_out, chunk * channels));
        cursor += chunk;
    }
    close(&gpu_inc_out, &cpu_batch_out, 1e-5);
}
