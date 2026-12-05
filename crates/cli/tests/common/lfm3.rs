//! Tiny tri-hybrid GGUF with the same metadata types as the real checkpoint.

use super::{Checkpoint, Encoding, HEAD, HIDDEN, KV, QUERY, Tensor, WIDTH, u64_at};

pub fn checkpoint(encoding: Encoding, kv_counts: [i32; 3]) -> Checkpoint {
    let mut model = Checkpoint::new(encoding, None);
    model.metadata.retain(|(key, _)| {
        !key.starts_with("qwen3.") && key != "general.architecture" && key != "tokenizer.ggml.pre"
    });
    model.tensors.retain(|t| !t.name.starts_with("blk."));
    model.put_text("general.architecture", "lfm3");
    model.put_text("tokenizer.ggml.pre", "lfm2");
    for (key, value) in [
        ("block_count", 3),
        ("context_length", 32),
        ("embedding_length", WIDTH),
        ("feed_forward_length", HIDDEN),
        ("attention.head_count", QUERY / HEAD),
        ("attention.key_length", HEAD),
        ("attention.value_length", HEAD),
        ("rope.dimension_count", HEAD),
        ("attention.sliding_window", 2),
        ("shortconv.l_cache", 3),
    ] {
        model.put(
            &format!("lfm3.{key}"),
            4,
            (value as u32).to_le_bytes().to_vec(),
        );
    }
    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", 1e-5_f32),
        ("rope.freq_base", 10_000.0),
        ("rope.freq_base_swa", 100.0),
    ] {
        model.put(&format!("lfm3.{key}"), 6, value.to_le_bytes().to_vec());
    }
    let mut heads = 5_u32.to_le_bytes().to_vec();
    u64_at(&mut heads, 3);
    heads.extend(kv_counts.into_iter().flat_map(i32::to_le_bytes));
    model.put("lfm3.attention.head_count_kv", 9, heads);
    let mut pattern = 7_u32.to_le_bytes().to_vec();
    u64_at(&mut pattern, 3);
    pattern.extend([0, 0, 1]);
    model.put("lfm3.attention.sliding_window_pattern", 9, pattern);
    model.tensors.push(Tensor {
        name: "rope_freqs.weight".into(),
        shape: vec![(HEAD / 2) as u64],
        kind: 0,
        bytes: (0..HEAD / 2)
            .flat_map(|i| (if i < HEAD / 4 { 1.0_f32 } else { 1e30_f32 }).to_le_bytes())
            .collect(),
    });
    for index in 0..3 {
        let name = |stem: &str| format!("blk.{index}.{stem}.weight");
        let seed = 3 + index as u32 * 17;
        model.norm(&name("attn_norm"), WIDTH, seed);
        model.norm(&name("post_attention_norm"), WIDTH, seed + 1);
        model.norm(&name("ffn_norm"), WIDTH, seed + 2);
        model.norm(&name("post_ffw_norm"), WIDTH, seed + 3);
        model.matrix(&name("ffn_gate"), WIDTH, HIDDEN, seed + 4, encoding);
        model.matrix(&name("ffn_up"), WIDTH, HIDDEN, seed + 5, encoding);
        model.matrix(&name("ffn_down"), HIDDEN, WIDTH, seed + 6, encoding);
        if index == 0 {
            model.matrix(
                &name("shortconv.in_proj"),
                WIDTH,
                3 * WIDTH,
                seed + 7,
                encoding,
            );
            model.matrix(&name("shortconv.conv"), 3, WIDTH, seed + 8, Encoding::F32);
            model.matrix(
                &name("shortconv.out_proj"),
                WIDTH,
                WIDTH,
                seed + 9,
                encoding,
            );
        } else {
            model.matrix(&name("attn_q"), WIDTH, QUERY, seed + 7, encoding);
            model.matrix(&name("attn_k"), WIDTH, KV, seed + 8, encoding);
            model.matrix(&name("attn_v"), WIDTH, KV, seed + 9, encoding);
            model.norm(&name("attn_q_norm"), HEAD, seed + 10);
            model.norm(&name("attn_k_norm"), HEAD, seed + 11);
            model.matrix(&name("attn_gate"), WIDTH, QUERY / HEAD, seed + 12, encoding);
            model.matrix(&name("attn_output"), QUERY, WIDTH, seed + 13, encoding);
        }
    }
    model
}
