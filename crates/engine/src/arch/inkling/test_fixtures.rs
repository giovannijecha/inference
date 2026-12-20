//! Synthetic GGUF fixture builder for `inkling2_loop` unit and CUDA parity tests.

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    push_str(buf, k);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
    push_str(buf, k);
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(u8::from(v));
}

fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(buf, v);
}

fn push_kv_str_arr(buf: &mut Vec<u8>, k: &str, vs: &[String]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for s in vs {
        push_str(buf, s);
    }
}

fn push_kv_bool_arr(buf: &mut Vec<u8>, k: &str, vs: &[bool]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &b in vs {
        buf.push(u8::from(b));
    }
}

fn push_kv_u32_arr(buf: &mut Vec<u8>, k: &str, vs: &[u32]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_kv_i32_arr(buf: &mut Vec<u8>, k: &str, vs: &[i32]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn det_f32_bytes(seed: &mut u64, n: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = (((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn det_nvfp4_bytes(seed: &mut u64, cols: usize, rows: usize) -> Vec<u8> {
    let blocks = cols / 64;
    let mut raw = vec![0u8; rows * blocks * 36];
    for r in 0..rows {
        for b in 0..blocks {
            let off = (r * blocks + b) * 36;
            for i in 0..4 {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw[off + i] = 0x18 + ((*seed >> 56) as u8 % 16);
            }
            for i in 4..36 {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw[off + i] = (*seed >> 56) as u8;
            }
        }
    }
    raw
}

pub(super) fn build_synthetic_inkling_gguf(varying: bool, with_vision: bool) -> Vec<u8> {
    build_synthetic_inkling_gguf_ctx(varying, with_vision, 128)
}

pub(super) fn build_synthetic_inkling_gguf_ctx(
    varying: bool,
    with_vision: bool,
    ctx_len: u32,
) -> Vec<u8> {
    let (n_layer, d, ff, nh, nkv, hd, dr, re, swa, lc, ne, top_k, rk, vocab) =
        (4usize, 64, 64, 4, 2, 32, 8, 16, 16, 4, 4, 2, 16, 257);
    let swa_pat = [true, false, true, false];
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let rel_dim = nh * dr;

    let mut seed = 12345_u64;
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    macro_rules! add_f32 {
        ($name:expr, $dims:expr, $scale:expr) => {{
            let dims: Vec<u64> = $dims;
            let n: usize = dims.iter().map(|&v| v as usize).product();
            tensors.push(($name, dims, 0, det_f32_bytes(&mut seed, n, $scale)));
        }};
    }
    macro_rules! add_ones {
        ($name:expr, $dims:expr) => {{
            let dims: Vec<u64> = $dims;
            let n: usize = dims.iter().map(|&v| v as usize).product();
            let mut raw = Vec::with_capacity(n * 4);
            for _ in 0..n {
                raw.extend_from_slice(&1.0f32.to_le_bytes());
            }
            tensors.push(($name, dims, 0, raw));
        }};
    }

    add_f32!(
        "token_embd.weight".into(),
        vec![d as u64, vocab as u64],
        0.3
    );
    add_ones!("token_embd_norm.weight".into(), vec![d as u64]);
    add_f32!("output_res_query.weight".into(), vec![d as u64], 0.2);
    add_ones!("output_norm.weight".into(), vec![d as u64]);
    add_f32!("output.weight".into(), vec![d as u64, vocab as u64], 0.2);
    if with_vision {
        add_f32!("v.patch_embd.weight".into(), vec![16, 16], 0.1);
    }

    for (i, &is_swa) in swa_pat.iter().enumerate().take(n_layer) {
        let p = format!("blk.{i}");
        let is_g = !is_swa;
        if is_g {
            add_f32!(format!("{p}.attn_res_query.weight"), vec![d as u64, 3], 0.2);
            add_ones!(format!("{p}.attn_q_inp_norm.weight"), vec![d as u64]);
            add_ones!(format!("{p}.attn_k_inp_norm.weight"), vec![d as u64]);
            add_ones!(format!("{p}.attn_v_inp_norm.weight"), vec![d as u64]);
            add_f32!(
                format!("{p}.attn_k_conv_proj.weight"),
                vec![d as u64, (nkv * lc) as u64],
                0.1
            );
            add_f32!(
                format!("{p}.attn_v_conv_proj.weight"),
                vec![d as u64, (nkv * lc) as u64],
                0.1
            );
        } else {
            if i > 0 {
                add_f32!(format!("{p}.attn_res_query.weight"), vec![d as u64], 0.2);
            }
            add_ones!(format!("{p}.attn_norm.weight"), vec![d as u64]);
        }
        add_f32!(
            format!("{p}.attn_q.weight"),
            vec![d as u64, q_dim as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_k.weight"),
            vec![d as u64, kv_dim as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_v.weight"),
            vec![d as u64, kv_dim as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_rel.weight"),
            vec![d as u64, rel_dim as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_gate.weight"),
            vec![d as u64, q_dim as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_sink_proj.weight"),
            vec![d as u64, nh as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_output.weight"),
            vec![q_dim as u64, d as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_k_conv.weight"),
            vec![lc as u64, kv_dim as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_v_conv.weight"),
            vec![lc as u64, kv_dim as u64],
            0.15
        );
        add_ones!(
            format!("{p}.attn_q_clip.weight"),
            vec![hd as u64, nh as u64]
        );
        add_ones!(
            format!("{p}.attn_rel_clip.weight"),
            vec![dr as u64, nh as u64]
        );
        add_f32!(
            format!("{p}.attn_rel_bias.weight"),
            vec![dr as u64, re as u64],
            0.15
        );
        add_f32!(
            format!("{p}.attn_post_conv.weight"),
            vec![lc as u64, d as u64],
            0.15
        );
        add_f32!(format!("{p}.ffn_res_query.weight"), vec![d as u64], 0.2);
        add_ones!(format!("{p}.ffn_norm.weight"), vec![d as u64]);
        add_f32!(
            format!("{p}.ffn_gate_inp.weight"),
            vec![d as u64, ne as u64],
            0.2
        );
        let bias_bytes: Vec<u8> = (0..ne)
            .flat_map(|e| ((e as f32) * 0.6).to_le_bytes())
            .collect();
        tensors.push((
            format!("{p}.exp_probs_b.bias"),
            vec![ne as u64],
            0,
            bias_bytes,
        ));
        add_f32!(
            format!("{p}.ffn_post_conv.weight"),
            vec![lc as u64, d as u64],
            0.15
        );

        // Layer 0..2 use NVFP4 + per-expert scales; layer 2..4 use Q8_0 without scales.
        if i < 2 {
            let mut gu_raw = Vec::new();
            let mut dn_raw = Vec::new();
            for _ in 0..ne {
                gu_raw.extend_from_slice(&det_nvfp4_bytes(&mut seed, d, 2 * ff));
                dn_raw.extend_from_slice(&det_nvfp4_bytes(&mut seed, ff, d));
            }
            tensors.push((
                format!("{p}.ffn_gate_up_exps.weight"),
                vec![d as u64, (2 * ff) as u64, ne as u64],
                40,
                gu_raw,
            ));
            tensors.push((
                format!("{p}.ffn_down_exps.weight"),
                vec![ff as u64, d as u64, ne as u64],
                40,
                dn_raw,
            ));
            add_f32!(format!("{p}.ffn_gate_up_exps.scale"), vec![ne as u64], 0.25);
            add_f32!(format!("{p}.ffn_down_exps.scale"), vec![ne as u64], 0.25);
        } else {
            let mut mk_q8 = |cols: usize, rows: usize| {
                let blocks = cols / 32;
                let mut raw = vec![0u8; rows * blocks * 34];
                for r in 0..rows {
                    for b in 0..blocks {
                        let off = (r * blocks + b) * 34;
                        raw[off..off + 2].copy_from_slice(&0x2c00_u16.to_le_bytes());
                        for j in 2..34 {
                            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            raw[off + j] = (((seed >> 56) as i8) / 8) as u8;
                        }
                    }
                }
                raw
            };
            let mut gu_raw = Vec::new();
            let mut dn_raw = Vec::new();
            for _ in 0..ne {
                gu_raw.extend_from_slice(&mk_q8(d, 2 * ff));
                dn_raw.extend_from_slice(&mk_q8(ff, d));
            }
            tensors.push((
                format!("{p}.ffn_gate_up_exps.weight"),
                vec![d as u64, (2 * ff) as u64, ne as u64],
                8,
                gu_raw,
            ));
            tensors.push((
                format!("{p}.ffn_down_exps.weight"),
                vec![ff as u64, d as u64, ne as u64],
                8,
                dn_raw,
            ));
        }

        if i >= 2 {
            add_f32!(format!("{p}.loop_msg_query.weight"), vec![d as u64, 4], 0.2);
            for sub in ["q", "k", "v", "ffn"] {
                add_f32!(
                    format!("{p}.loop_{sub}_ctrl_down.weight"),
                    vec![(2 * d) as u64, rk as u64],
                    0.15
                );
                add_f32!(
                    format!("{p}.loop_{sub}_ctrl_forget.weight"),
                    vec![rk as u64, d as u64],
                    0.15
                );
                add_f32!(
                    format!("{p}.loop_{sub}_ctrl_gain.weight"),
                    vec![rk as u64, d as u64],
                    0.15
                );
            }
        }
    }

    let mut kv = Vec::new();
    let mut nkv_entries = 0u64;
    macro_rules! kv_add {
        ($f:ident, $k:expr, $v:expr) => {{
            $f(&mut kv, $k, $v);
            nkv_entries += 1;
        }};
    }

    kv_add!(push_kv_str, "general.architecture", "inkling2_loop");
    kv_add!(push_kv_str, "general.type", "model");
    kv_add!(push_kv_u32, "inkling2_loop.block_count", n_layer as u32);
    kv_add!(push_kv_u32, "inkling2_loop.context_length", ctx_len);
    kv_add!(push_kv_u32, "inkling2_loop.embedding_length", d as u32);
    kv_add!(
        push_kv_u32,
        "inkling2_loop.expert_feed_forward_length",
        ff as u32
    );
    kv_add!(
        push_kv_u32_arr,
        "inkling2_loop.attention.head_count",
        &vec![nh as u32; n_layer]
    );
    kv_add!(
        push_kv_u32_arr,
        "inkling2_loop.attention.head_count_kv",
        &vec![nkv as u32; n_layer]
    );
    kv_add!(push_kv_u32, "inkling2_loop.attention.key_length", hd as u32);
    kv_add!(
        push_kv_u32,
        "inkling2_loop.attention.value_length",
        hd as u32
    );
    kv_add!(
        push_kv_f32,
        "inkling2_loop.attention.layer_norm_rms_epsilon",
        1e-6
    );
    kv_add!(push_kv_u32, "inkling2_loop.expert_count", ne as u32);
    kv_add!(push_kv_u32, "inkling2_loop.expert_used_count", top_k as u32);
    kv_add!(push_kv_f32, "inkling2_loop.expert_weights_scale", 2.0);
    kv_add!(push_kv_f32, "inkling2_loop.activation.situ_beta", 4.0);
    kv_add!(
        push_kv_f32,
        "inkling2_loop.activation.situ_linear_beta",
        25.0
    );
    kv_add!(push_kv_u32, "inkling2_loop.attn_res.block_size", 2);
    kv_add!(push_kv_f32, "inkling2_loop.final_logit_softcapping", 30.0);
    kv_add!(
        push_kv_u32,
        "inkling2_loop.attention.sliding_window",
        swa as u32
    );
    kv_add!(
        push_kv_bool_arr,
        "inkling2_loop.attention.sliding_window_pattern",
        &swa_pat
    );
    kv_add!(push_kv_u32, "inkling2_loop.shortconv.l_cache", lc as u32);
    kv_add!(
        push_kv_u32,
        "inkling2_loop.attention.relative_length",
        dr as u32
    );
    kv_add!(
        push_kv_u32,
        "inkling2_loop.attention.relative_extent",
        re as u32
    );
    kv_add!(push_kv_f32, "inkling2_loop.attention.qk_clip", 22.627_417);
    kv_add!(push_kv_f32, "inkling2_loop.attention.relative_clip", 8.0);
    kv_add!(push_kv_u32, "inkling2_loop.attention.log_scale_floor", 4);
    kv_add!(push_kv_f32, "inkling2_loop.attention.log_scale_alpha", 0.1);
    kv_add!(push_kv_u32, "inkling2_loop.loop.start", 2);
    kv_add!(push_kv_u32, "inkling2_loop.loop.end", 4);
    kv_add!(push_kv_u32, "inkling2_loop.loop.count", 2);
    kv_add!(push_kv_u32, "inkling2_loop.loop.gate_rank", rk as u32);
    kv_add!(push_kv_bool, "inkling2_loop.loop.varying", varying);
    kv_add!(push_kv_str, "tokenizer.ggml.model", "gpt2");
    kv_add!(push_kv_str, "tokenizer.ggml.pre", "inkling2");
    let mut toks: Vec<String> = Vec::with_capacity(vocab);
    toks.push("<|end_message|>".into());
    let mut extra = 0u32;
    for b in 0u32..256 {
        let ch = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
        {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        toks.push(ch.to_string());
    }
    kv_add!(push_kv_str_arr, "tokenizer.ggml.tokens", &toks);
    let mut tts = vec![1i32; vocab];
    tts[0] = 3;
    kv_add!(push_kv_i32_arr, "tokenizer.ggml.token_type", &tts);
    kv_add!(push_kv_str_arr, "tokenizer.ggml.merges", &[]);
    kv_add!(push_kv_u32, "tokenizer.ggml.eos_token_id", 0);

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&nkv_entries.to_le_bytes());
    out.extend_from_slice(&kv);

    let mut data_off = 0u64;
    for (name, dims, dtype, raw) in &tensors {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &dim in dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&dtype.to_le_bytes());
        out.extend_from_slice(&data_off.to_le_bytes());
        let padded = (raw.len() + 31) & !31;
        data_off += padded as u64;
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    for (_, _, _, raw) in &tensors {
        out.extend_from_slice(raw);
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
    }
    out
}
