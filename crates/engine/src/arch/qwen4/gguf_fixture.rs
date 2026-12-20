//! Minimal synthetic Qwen4 (`qwen4exp`) GGUF v3 fixture builder for load-level
//! policy, routing, setter, and SSD prefix cache regression tests.

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Token ID favored by both trunk and MTP output projections so synthetic MTP
/// drafting deterministically accepts proposed tokens (`counts.1 > 0`).
pub(super) const FAVORED_TOKEN: u32 = 7;

/// Guarded temporary GGUF file removed automatically on drop.
pub(super) struct TempGguf {
    path: PathBuf,
}

impl TempGguf {
    pub(super) fn write(tag: &str, bytes: &[u8]) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "inference_qwen4_policy_{tag}_{}_{id}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write synthetic Qwen4 GGUF");
        Self { path }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct GgufWriter {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    seed: u64,
}

impl GgufWriter {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
            seed: 0x517cc1b727220a95,
        }
    }

    fn next_unit(&mut self) -> f32 {
        self.seed = self
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.seed >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        push_str(&mut self.kv, k);
        self.kv.extend_from_slice(&4u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        push_str(&mut self.kv, k);
        self.kv.extend_from_slice(&6u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }

    fn kv_bool(&mut self, k: &str, v: bool) {
        push_str(&mut self.kv, k);
        self.kv.extend_from_slice(&7u32.to_le_bytes());
        self.kv.push(u8::from(v));
        self.n_kv += 1;
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        push_str(&mut self.kv, k);
        self.kv.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut self.kv, v);
        self.n_kv += 1;
    }

    fn kv_str_arr(&mut self, k: &str, vs: &[String]) {
        push_str(&mut self.kv, k);
        self.kv.extend_from_slice(&9u32.to_le_bytes());
        self.kv.extend_from_slice(&8u32.to_le_bytes());
        self.kv.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for s in vs {
            push_str(&mut self.kv, s);
        }
        self.n_kv += 1;
    }

    fn kv_i32_arr(&mut self, k: &str, vs: &[i32]) {
        push_str(&mut self.kv, k);
        self.kv.extend_from_slice(&9u32.to_le_bytes());
        self.kv.extend_from_slice(&5u32.to_le_bytes());
        self.kv.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for &v in vs {
            self.kv.extend_from_slice(&v.to_le_bytes());
        }
        self.n_kv += 1;
    }

    fn kv_bool_arr(&mut self, k: &str, vs: &[bool]) {
        push_str(&mut self.kv, k);
        self.kv.extend_from_slice(&9u32.to_le_bytes());
        self.kv.extend_from_slice(&7u32.to_le_bytes());
        self.kv.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for &v in vs {
            self.kv.push(u8::from(v));
        }
        self.n_kv += 1;
    }

    fn tensor_raw(&mut self, name: impl Into<String>, dims: &[usize], ty: u32, data: Vec<u8>) {
        self.tensors.push((
            name.into(),
            dims.iter().map(|&d| d as u64).collect(),
            ty,
            data,
        ));
    }

    fn tensor_f32(&mut self, name: impl Into<String>, dims: &[usize], scale: f32) {
        let n: usize = dims.iter().product();
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&(self.next_unit() * scale).to_le_bytes());
        }
        self.tensor_raw(name, dims, 0, out);
    }

    fn tensor_norm(&mut self, name: impl Into<String>, len: usize) {
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            let v = 1.0 + self.next_unit() * 0.05;
            out.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor_raw(name, &[len], 0, out);
    }

    fn tensor_q8_0(&mut self, name: impl Into<String>, dims: &[usize], scale: f32) {
        let n: usize = dims.iter().product();
        assert!(n.is_multiple_of(32));
        let mut out = Vec::with_capacity((n / 32) * 34);
        for _ in 0..(n / 32) {
            let mut block = [0.0_f32; 32];
            let mut max_abs = 0.0_f32;
            for slot in &mut block {
                let v = self.next_unit() * scale;
                *slot = v;
                max_abs = max_abs.max(v.abs());
            }
            let d = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            for v in block {
                out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        self.tensor_raw(name, dims, 8, out);
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kv);

        let mut data_block = Vec::new();
        for (name, dims, ty, bytes) in &self.tensors {
            while !data_block.len().is_multiple_of(32) {
                data_block.push(0);
            }
            let off = data_block.len() as u64;
            data_block.extend_from_slice(bytes);
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend_from_slice(&data_block);
        out
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

/// Builds a compact valid Qwen4 (`qwen4exp`) GGUF v3 checkpoint with 2 main
/// layers (DeltaNet + FullSparseGqa) and an optional `blk.2` native MTP layer.
pub(super) fn build_synthetic_qwen4_gguf(with_mtp: bool) -> Vec<u8> {
    const MAIN_LAYERS: usize = 2;
    const VOCAB: usize = 259;
    const WIDTH: usize = 32;
    const HC_COUNT: usize = 4;
    const SW: usize = HC_COUNT * WIDTH;
    const LR: usize = 8;
    const INJ: usize = LR + HC_COUNT;
    const HEAD_Q: usize = 4;
    const HEAD_KV: usize = 2;
    const HEAD_DIM: usize = 32;
    const QW: usize = HEAD_Q * HEAD_DIM;
    const KVW: usize = HEAD_KV * HEAD_DIM;
    const EXP_COUNT: usize = 8;
    const EXP_USED: usize = 2;
    const EXP_FFN: usize = 32;
    const SH_FFN: usize = 32;
    const SSM_CONV: usize = 4;
    const SSM_K_DIM: usize = 8;
    const SSM_V_DIM: usize = 8;
    const SSM_K_HEADS: usize = 2;
    const SSM_V_HEADS: usize = 4;
    const SSM_INNER: usize = SSM_V_HEADS * SSM_V_DIM;
    const SSM_QKV: usize = 2 * SSM_K_HEADS * SSM_K_DIM + SSM_INNER;
    const SSM_QKV_GATE: usize = SSM_QKV + SSM_INNER;
    const IDX_HEADS: usize = 2;
    const IDX_DIM: usize = 32;

    let nextn = usize::from(with_mtp);
    let total_blocks = MAIN_LAYERS + nextn;

    let mut tokens: Vec<String> = Vec::with_capacity(VOCAB);
    let mut token_types: Vec<i32> = Vec::with_capacity(VOCAB);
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
        tokens.push(ch.to_string());
        token_types.push(1);
    }
    tokens.push("<|im_start|>".to_string());
    token_types.push(3);
    tokens.push("<|im_end|>".to_string());
    token_types.push(3);
    tokens.push("<|endoftext|>".to_string());
    token_types.push(3);

    let mut w = GgufWriter::new();
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.block_count", total_blocks as u32);
    w.kv_u32("qwen4exp.nextn_predict_layers", nextn as u32);
    w.kv_u32("qwen4exp.embedding_length", WIDTH as u32);
    w.kv_u32("qwen4exp.context_length", 2048);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.kv_u32("qwen4exp.attention.head_count", HEAD_Q as u32);
    w.kv_u32("qwen4exp.attention.head_count_kv", HEAD_KV as u32);
    w.kv_u32("qwen4exp.attention.key_length", HEAD_DIM as u32);
    w.kv_u32("qwen4exp.attention.value_length", HEAD_DIM as u32);
    w.kv_u32("qwen4exp.rope.dimension_count", 16);
    w.kv_f32("qwen4exp.rope.freq_base", 10_000.0);
    w.kv_u32("qwen4exp.hyper_connection.count", HC_COUNT as u32);
    w.kv_u32("qwen4exp.hyper_connection.low_rank", LR as u32);
    w.kv_u32("qwen4exp.expert_count", EXP_COUNT as u32);
    w.kv_u32("qwen4exp.expert_used_count", EXP_USED as u32);
    w.kv_u32("qwen4exp.expert_feed_forward_length", EXP_FFN as u32);
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length", SH_FFN as u32);
    w.kv_u32("qwen4exp.ssm.conv_kernel", SSM_CONV as u32);
    w.kv_u32("qwen4exp.ssm.state_size", SSM_K_DIM as u32);
    w.kv_u32("qwen4exp.ssm.group_count", SSM_K_HEADS as u32);
    w.kv_u32("qwen4exp.ssm.time_step_rank", SSM_V_HEADS as u32);
    w.kv_u32("qwen4exp.ssm.inner_size", SSM_INNER as u32);
    w.kv_u32("qwen4exp.attention.indexer.head_count", IDX_HEADS as u32);
    w.kv_u32("qwen4exp.attention.indexer.key_length", IDX_DIM as u32);
    w.kv_u32("qwen4exp.attention.indexer.top_k", 16);
    w.kv_bool_arr("qwen4exp.attention.recurrent_layers", &[true, false]);
    w.kv_i32_arr("qwen4exp.attention.compress_ratios", &[0, 2]);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen4");
    w.kv_bool("tokenizer.ggml.add_bos_token", false);
    w.kv_bool("tokenizer.ggml.add_eos_token", false);
    w.kv_str_arr("tokenizer.ggml.tokens", &tokens);
    w.kv_i32_arr("tokenizer.ggml.token_type", &token_types);
    w.kv_str_arr("tokenizer.ggml.merges", &[]);
    w.kv_u32("tokenizer.ggml.eos_token_id", (VOCAB - 1) as u32);

    let mut emb = Vec::with_capacity(VOCAB * WIDTH * 4);
    for r in 0..VOCAB {
        for c in 0..WIDTH {
            let v = if c == 0 {
                1.0
            } else {
                0.02 * (((r * 13 + c * 7) % 17) as f32 - 8.0) / 8.0
            };
            emb.extend_from_slice(&v.to_le_bytes());
        }
    }
    w.tensor_raw("token_embd.weight", &[WIDTH, VOCAB], 0, emb);
    w.tensor_norm("output_hc_norm.weight", SW);
    w.tensor_f32("output_hc_down.weight", &[SW, LR], 0.05);
    w.tensor_f32("output_hc_up.weight", &[LR, SW], 0.05);

    let mut out_w = Vec::with_capacity(VOCAB * WIDTH * 4);
    for r in 0..VOCAB {
        for c in 0..WIDTH {
            let v = if r == FAVORED_TOKEN as usize {
                if c == 0 { 4.0 } else { 0.5 }
            } else {
                0.01 * (((r * 5 + c * 3) % 11) as f32 - 5.0) / 5.0
            };
            out_w.extend_from_slice(&v.to_le_bytes());
        }
    }
    w.tensor_raw("output.weight", &[WIDTH, VOCAB], 0, out_w);

    for idx in 0..total_blocks {
        let n = |s: &str| format!("blk.{idx}.{s}");
        if idx == MAIN_LAYERS {
            let p = |s: &str| format!("blk.{idx}.nextn.{s}");
            w.tensor_norm(p("enorm.weight"), WIDTH);
            w.tensor_norm(p("hnorm.weight"), SW);
            // Preserve positive c == 0 feature so synthetic MTP head agrees with trunk.
            let mut eh = vec![0.0_f32; 2 * WIDTH * WIDTH];
            eh[0] = 1.0;
            let eh_bytes: Vec<u8> = eh.into_iter().flat_map(f32::to_le_bytes).collect();
            w.tensor_raw(p("eh_proj.weight"), &[2 * WIDTH, WIDTH], 0, eh_bytes);
            w.tensor_norm(p("hc_head_norm.weight"), SW);
            w.tensor_f32(p("hc_head_down.weight"), &[SW, LR], 0.05);
            w.tensor_f32(p("hc_head_up.weight"), &[LR, SW], 0.05);
        }
        w.tensor_norm(n("hc_attn_norm.weight"), SW);
        w.tensor_f32(n("hc_attn_down_inject.weight"), &[SW, INJ], 0.05);
        w.tensor_f32(n("hc_attn_up.weight"), &[LR, SW], 0.05);
        if idx == 0 {
            w.tensor_f32(n("attn_qkv_gate.weight"), &[WIDTH, SSM_QKV_GATE], 0.05);
            w.tensor_f32(n("ssm_beta_alpha.weight"), &[WIDTH, 2 * SSM_V_HEADS], 0.05);
            w.tensor_f32(n("ssm_conv1d.weight"), &[SSM_CONV, SSM_QKV], 0.05);
            w.tensor_f32(n("ssm_a"), &[SSM_V_HEADS], 0.05);
            w.tensor_f32(n("ssm_dt.bias"), &[SSM_V_HEADS], 0.05);
            w.tensor_norm(n("ssm_norm.weight"), SSM_V_DIM);
            w.tensor_f32(n("ssm_out.weight"), &[SSM_INNER, WIDTH], 0.05);
        } else {
            w.tensor_f32(n("attn_q.weight"), &[WIDTH, 2 * QW], 0.05);
            w.tensor_f32(n("attn_k.weight"), &[WIDTH, KVW], 0.05);
            w.tensor_f32(n("attn_v.weight"), &[WIDTH, KVW], 0.05);
            w.tensor_norm(n("attn_q_norm.weight"), HEAD_DIM);
            w.tensor_norm(n("attn_k_norm.weight"), HEAD_DIM);
            w.tensor_f32(n("attn_output.weight"), &[QW, WIDTH], 0.05);
            w.tensor_f32(
                n("indexer.q_proj.weight"),
                &[WIDTH, IDX_HEADS * IDX_DIM],
                0.05,
            );
            w.tensor_f32(n("indexer.k_proj.weight"), &[WIDTH, IDX_DIM], 0.05);
            w.tensor_norm(n("indexer.q_norm.weight"), IDX_DIM);
            w.tensor_norm(n("indexer.k_norm.weight"), IDX_DIM);
        }
        w.tensor_norm(n("hc_ffn_norm.weight"), SW);
        w.tensor_f32(n("hc_ffn_down_inject.weight"), &[SW, INJ], 0.05);
        w.tensor_f32(n("hc_ffn_up.weight"), &[LR, SW], 0.05);
        w.tensor_f32(n("ffn_gate_inp.weight"), &[WIDTH, EXP_COUNT], 0.05);
        w.tensor_f32(n("ffn_gate_inp_shexp.weight"), &[WIDTH], 0.05);
        w.tensor_f32(n("ffn_gate_shexp.weight"), &[WIDTH, SH_FFN], 0.05);
        w.tensor_f32(n("ffn_up_shexp.weight"), &[WIDTH, SH_FFN], 0.05);
        w.tensor_f32(n("ffn_down_shexp.weight"), &[SH_FFN, WIDTH], 0.05);
        w.tensor_q8_0(
            n("ffn_gate_exps.weight"),
            &[WIDTH, EXP_FFN, EXP_COUNT],
            0.05,
        );
        w.tensor_q8_0(n("ffn_up_exps.weight"), &[WIDTH, EXP_FFN, EXP_COUNT], 0.05);
        w.tensor_q8_0(
            n("ffn_down_exps.weight"),
            &[EXP_FFN, WIDTH, EXP_COUNT],
            0.05,
        );
    }

    w.finish()
}
