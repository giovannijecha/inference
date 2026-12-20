use inference_engine::json;
use std::{
    env, fs,
    path::PathBuf,
    process,
    sync::atomic::{AtomicU64, Ordering},
};
fn temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("inference-reg-{}-{}-{tag}", process::id(), id));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn byte_to_gpt2_char(b: u8) -> char {
    let mut special = 0x100u32;
    for byte in 0u16..=255 {
        let printable = matches!(byte as u8, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        if byte as u8 == b {
            return char::from_u32(if printable { u32::from(b) } else { special }).unwrap();
        }
        if !printable {
            special += 1;
        }
    }
    unreachable!()
}

pub fn build_tiny_model_dir(tag: &str, seed_init: u64) -> PathBuf {
    let dir = temp_dir(tag);
    let (vocab, width, hidden, hq, hkv, hd) = (260usize, 64usize, 64usize, 2usize, 1usize, 32usize);
    let vocab_entries: Vec<String> = (0u16..256)
        .map(|b| {
            format!(
                "{}:{b}",
                json::quote(&byte_to_gpt2_char(b as u8).to_string())
            )
        })
        .collect();
    let tok_json = format!(
        r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[{{"id":256,"content":"<|endoftext|>","special":true}},{{"id":257,"content":"<|im_start|>","special":true}},{{"id":258,"content":"<|im_end|>","special":true}}],"pre_tokenizer":{{"type":"Split","pattern":{{"Regex":"(?i:'s)|\\p{{N}}|"}}}}}}"#,
        vocab_entries.join(",")
    );
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>"}"#,
    )
    .unwrap();
    fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"nanbeige","vocab_size":{vocab},"hidden_size":{width},"intermediate_size":{hidden},"num_hidden_layers":1,"num_attention_heads":{hq},"num_key_value_heads":{hkv},"head_dim":{hd},"rope_theta":10000.0,"rms_norm_eps":1e-6,"max_position_embeddings":128,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    let mut payload = Vec::<u8>::new();
    let mut header_entries = Vec::<String>::new();
    let mut seed = seed_init;
    let mut add = |name: &str, shape: &[usize]| {
        let count: usize = shape.iter().product();
        let start = payload.len();
        for _ in 0..count {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            payload.extend_from_slice(&((u * 2.0 - 1.0) * 0.05).to_le_bytes());
        }
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        header_entries.push(format!(
            r#"{}:{{"dtype":"F32","shape":[{}],"data_offsets":[{start},{}]}}"#,
            json::quote(name),
            sh.join(","),
            payload.len()
        ));
    };
    add("model.embed_tokens.weight", &[vocab, width]);
    add("model.norm.weight", &[width]);
    add("model.layers.0.input_layernorm.weight", &[width]);
    add("model.layers.0.post_attention_layernorm.weight", &[width]);
    add("model.layers.0.self_attn.q_proj.weight", &[hq * hd, width]);
    add("model.layers.0.self_attn.k_proj.weight", &[hkv * hd, width]);
    add("model.layers.0.self_attn.v_proj.weight", &[hkv * hd, width]);
    add("model.layers.0.self_attn.o_proj.weight", &[width, hq * hd]);
    add("model.layers.0.mlp.gate_proj.weight", &[hidden, width]);
    add("model.layers.0.mlp.up_proj.weight", &[hidden, width]);
    add("model.layers.0.mlp.down_proj.weight", &[width, hidden]);
    let header = format!("{{{}}}", header_entries.join(","));
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header.as_bytes());
    st.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), st).unwrap();
    dir
}
