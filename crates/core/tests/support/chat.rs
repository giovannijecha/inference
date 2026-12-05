//! Synthetic chat token inventory for exercising conversation state only.
//! The embedded template is deliberately unknown to the public API.

use super::{Checkpoint, Encoding, VOCAB, WIDTH, byte_glyph, u64_at};

pub const BOS: u32 = VOCAB as u32;
pub const IM_START: u32 = BOS + 1;
pub const THINK_START: u32 = BOS + 2;
pub const THINK_END: u32 = BOS + 3;
pub const CHAT_VOCAB: usize = VOCAB + 4;

pub fn checkpoint(encoding: Encoding, force_output: Option<u32>) -> Checkpoint {
    let mut model = Checkpoint::new(encoding, None);
    let mut tokens: Vec<_> = (0..=255).map(|id| byte_glyph(id).to_string()).collect();
    tokens.extend([
        "<|im_end|>".into(),
        "<|endoftext|>".into(),
        "ab".into(),
        "<|startoftext|>".into(),
        "<|im_start|>".into(),
        "<think>".into(),
        "</think>".into(),
    ]);
    assert_eq!(tokens.len(), CHAT_VOCAB);
    let mut types = vec![1_i32; CHAT_VOCAB];
    for id in [256, 257, BOS, IM_START] {
        types[id as usize] = 3;
    }
    for id in [THINK_START, THINK_END] {
        types[id as usize] = 4;
    }
    model
        .metadata
        .retain(|(key, _)| key != "tokenizer.ggml.tokens" && key != "tokenizer.ggml.token_type");
    model.put_texts("tokenizer.ggml.tokens", &tokens);
    let mut type_data = 5_u32.to_le_bytes().to_vec();
    u64_at(&mut type_data, CHAT_VOCAB as u64);
    type_data.extend(types.into_iter().flat_map(i32::to_le_bytes));
    model.put("tokenizer.ggml.token_type", 9, type_data);
    model.put_text("tokenizer.chat_template", "synthetic test template");
    let (_, context) = model
        .metadata
        .iter_mut()
        .find(|(key, _)| key == "lfm3.context_length")
        .unwrap();
    context[4..].copy_from_slice(&256_u32.to_le_bytes());

    model
        .tensors
        .retain(|tensor| tensor.name != "token_embd.weight");
    model.matrix("token_embd.weight", WIDTH, CHAT_VOCAB, 1, encoding);
    if let Some(target) = force_output {
        model.force_output_from(THINK_END, target, encoding);
    }
    model
}
