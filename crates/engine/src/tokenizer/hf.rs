//! HuggingFace `tokenizer.json` byte-BPE loader for Safetensors checkpoints.

use std::{fs, path::Path};

use crate::json::{self, Value as JsonValue};

use crate::{
    Error, Result,
    tokenizer::{CONTROL, NORMAL, Pretokenizer, Tokenizer, USER_DEFINED},
};

const MAX_TOKENIZER_BYTES: usize = 64 << 20;
const MAX_TOKENIZER_JSON_DEPTH: usize = 32;
const MAX_TOKENIZER_JSON_VALUES: usize = 4_000_000;

/// Loads a verified byte-level BPE tokenizer from a HuggingFace checkpoint
/// directory (`tokenizer.json` plus `config.json` / `tokenizer_config.json`).
pub(crate) fn load_hf_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let tok_path = dir.join("tokenizer.json");
    let raw = fs::read(&tok_path)?;
    if raw.len() > MAX_TOKENIZER_BYTES {
        return Err(Error::invalid("tokenizer.json exceeds 64 MiB limit"));
    }
    let text = std::str::from_utf8(&raw)
        .map_err(|_| Error::invalid("tokenizer.json is not valid UTF-8"))?;
    let doc = json::parse_with_limits(text, MAX_TOKENIZER_JSON_DEPTH, MAX_TOKENIZER_JSON_VALUES)
        .map_err(|e| Error::invalid(format!("invalid tokenizer.json: {e}")))?;
    let model = doc
        .get("model")
        .ok_or_else(|| Error::invalid("tokenizer.json missing model object"))?;
    if model.get("type").and_then(JsonValue::as_str) != Some("BPE") {
        return Err(Error::unsupported(
            "expected HuggingFace BPE tokenizer.json",
        ));
    }

    let vocab_obj = model
        .get("vocab")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| Error::invalid("tokenizer.json missing model.vocab"))?;
    let added = doc
        .get("added_tokens")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);

    let mut max_id = 0usize;
    for val in vocab_obj.values() {
        let id = val
            .as_usize()
            .ok_or_else(|| Error::invalid("invalid token ID in tokenizer.json vocab"))?;
        max_id = max_id.max(id);
    }
    for entry in added {
        let id = entry
            .get("id")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| Error::invalid("invalid added_tokens id in tokenizer.json"))?;
        max_id = max_id.max(id);
    }
    let total = max_id
        .checked_add(1)
        .ok_or_else(|| Error::invalid("tokenizer vocabulary size overflow"))?
        .max(config_vocab_size(dir)?);
    if total > 1_000_000 {
        return Err(Error::unsupported("tokenizer vocabulary exceeds 1,000,000"));
    }

    let mut tokens = vec![String::new(); total];
    let mut types = vec![5_i32; total]; // UNUSED by default for sparse slots
    for (piece, val) in vocab_obj {
        let id = val.as_usize().unwrap();
        tokens[id] = piece.clone();
        types[id] = NORMAL;
    }
    for entry in added {
        let id = entry.get("id").and_then(JsonValue::as_usize).unwrap();
        let content = entry
            .get("content")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid("added_tokens entry missing content"))?;
        let special = entry
            .get("special")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        tokens[id] = content.to_owned();
        types[id] = if special { CONTROL } else { USER_DEFINED };
    }

    let merges_arr = model
        .get("merges")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| Error::invalid("tokenizer.json missing model.merges"))?;
    let mut merges = Vec::with_capacity(merges_arr.len());
    for entry in merges_arr {
        if let Some(text) = entry.as_str() {
            merges.push(text.to_owned());
        } else if let Some(pair) = entry.as_array() {
            if pair.len() != 2 {
                return Err(Error::invalid("malformed merge pair in tokenizer.json"));
            }
            let a = pair[0]
                .as_str()
                .ok_or_else(|| Error::invalid("merge pair element must be string"))?;
            let b = pair[1]
                .as_str()
                .ok_or_else(|| Error::invalid("merge pair element must be string"))?;
            merges.push(format!("{a} {b}"));
        } else {
            return Err(Error::invalid("unsupported merge entry in tokenizer.json"));
        }
    }

    let eos = resolve_eos_id(dir, &tokens, &types)?;
    let pretokenizer = detect_pretokenizer(&doc)?;
    Tokenizer::new_with_pretokenizer(tokens, types, merges, eos, pretokenizer)
}

fn config_vocab_size(dir: &Path) -> Result<usize> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(0);
    }
    let raw = fs::read(&cfg_path)?;
    let text =
        std::str::from_utf8(&raw).map_err(|_| Error::invalid("config.json is not valid UTF-8"))?;
    let doc = json::parse(text).map_err(|e| Error::invalid(format!("invalid config.json: {e}")))?;
    let text_cfg = doc.get("text_config").unwrap_or(&doc);
    Ok(text_cfg
        .get("vocab_size")
        .or_else(|| doc.get("vocab_size"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(0))
}

fn resolve_eos_id(dir: &Path, tokens: &[String], types: &[i32]) -> Result<u32> {
    let tok_cfg_path = dir.join("tokenizer_config.json");
    if tok_cfg_path.is_file() {
        let raw = fs::read(&tok_cfg_path)?;
        let text = std::str::from_utf8(&raw)
            .map_err(|_| Error::invalid("tokenizer_config.json is not valid UTF-8"))?;
        let doc = json::parse(text)
            .map_err(|e| Error::invalid(format!("invalid tokenizer_config.json: {e}")))?;
        let eos_name = doc.get("eos_token").and_then(|v| {
            v.as_str()
                .or_else(|| v.get("content").and_then(JsonValue::as_str))
        });
        if let Some(name) = eos_name
            && let Some(pos) = tokens
                .iter()
                .zip(types)
                .position(|(t, &k)| k == CONTROL && t == name)
        {
            return Ok(pos as u32);
        }
    }
    let cfg_path = dir.join("config.json");
    if cfg_path.is_file() {
        let raw = fs::read(&cfg_path)?;
        let text = std::str::from_utf8(&raw)
            .map_err(|_| Error::invalid("config.json is not valid UTF-8"))?;
        let doc =
            json::parse(text).map_err(|e| Error::invalid(format!("invalid config.json: {e}")))?;
        let text_cfg = doc.get("text_config").unwrap_or(&doc);
        if let Some(id) = text_cfg
            .get("eos_token_id")
            .or_else(|| doc.get("eos_token_id"))
            .and_then(JsonValue::as_u64)
        {
            return u32::try_from(id).map_err(|_| Error::invalid("eos_token_id overflow"));
        }
    }
    if let Some(pos) = tokens
        .iter()
        .zip(types)
        .position(|(t, &k)| k == CONTROL && (t == "<|im_end|>" || t == "<|endoftext|>"))
    {
        return Ok(pos as u32);
    }
    Err(Error::invalid(
        "could not determine EOS token ID for HF tokenizer",
    ))
}

fn detect_pretokenizer(doc: &JsonValue) -> Result<Pretokenizer> {
    let pre = doc
        .get("pre_tokenizer")
        .ok_or_else(|| Error::invalid("tokenizer.json missing pre_tokenizer"))?;
    let mut patterns = Vec::new();
    collect_regex_patterns(pre, &mut patterns);
    for pat in &patterns {
        if pat.contains("\\p{N}{1,3}") {
            return Ok(Pretokenizer::WholePiece);
        }
        if pat.contains("|\\p{N}|") {
            return Ok(Pretokenizer::SingleDigit);
        }
    }
    Err(Error::unsupported(
        "unrecognized HuggingFace pre_tokenizer pattern",
    ))
}

fn collect_regex_patterns<'a>(val: &'a JsonValue, out: &mut Vec<&'a str>) {
    if let Some(regex) = val
        .get("pattern")
        .and_then(|p| p.get("Regex"))
        .and_then(JsonValue::as_str)
    {
        out.push(regex);
    }
    if let Some(list) = val.get("pretokenizers").and_then(JsonValue::as_array) {
        for item in list {
            collect_regex_patterns(item, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::load_hf_tokenizer;
    use std::{
        env, fs, process,
        sync::atomic::{AtomicU64, Ordering},
    };

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("inference-hftok-{}-{}-{tag}", process::id(), id));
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

    fn base_vocab_json() -> String {
        let mut entries = Vec::new();
        for b in 0u16..256 {
            let sym = byte_to_gpt2_char(b as u8);
            let escaped = crate::json::quote(&sym.to_string());
            entries.push(format!("{escaped}:{b}"));
        }
        entries.push(r#""ab":256"#.into());
        entries.join(",")
    }

    fn minimal_hf_json(merges_json: &str, pre_regex: &str) -> String {
        format!(
            r#"{{
              "model": {{"type":"BPE","vocab":{{{}}},"merges":{merges_json}}},
              "added_tokens": [{{"id":257,"content":"<|im_end|>","special":true}}],
              "pre_tokenizer": {{"type":"Split","pattern":{{"Regex":"{pre_regex}"}}}}
            }}"#,
            base_vocab_json()
        )
    }

    #[test]
    fn loads_valid_hf_bpe_with_string_and_pair_merges() {
        let dir = temp_dir("valid");
        let qwen_regex = r"(?i:'s)|\\p{N}|\\s+";
        fs::write(
            dir.join("tokenizer.json"),
            minimal_hf_json(r#"[["a","b"]]"#, qwen_regex),
        )
        .unwrap();
        let tok = load_hf_tokenizer(&dir).unwrap();
        assert_eq!(tok.eos_id(), 257);
        assert_eq!(tok.encode("ab").unwrap(), vec![256]);

        fs::write(
            dir.join("tokenizer.json"),
            minimal_hf_json(r#"["a b"]"#, qwen_regex),
        )
        .unwrap();
        let tok2 = load_hf_tokenizer(&dir).unwrap();
        assert_eq!(tok2.encode("ab").unwrap(), vec![256]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_untrusted_hf_tokenizer_inputs() {
        let dir = temp_dir("bad");
        let bad_cases: &[(&str, String)] = &[
            ("invalid_json", "{".into()),
            (
                "deep_nesting",
                format!("{}0{}", "[".repeat(40), "]".repeat(40)),
            ),
            (
                "wrong_model_type",
                r#"{"model":{"type":"WordPiece","vocab":{},"merges":[]}}"#.into(),
            ),
            (
                "missing_vocab",
                r#"{"model":{"type":"BPE","merges":[]}}"#.into(),
            ),
            (
                "negative_id",
                r#"{"model":{"type":"BPE","vocab":{"a":-1},"merges":[]}}"#.into(),
            ),
            (
                "bad_merge_pair",
                minimal_hf_json(r#"[["a","b","c"]]"#, r"|\\p{N}|"),
            ),
            (
                "unknown_pretokenizer",
                minimal_hf_json(r#"[]"#, r"unknown_regex"),
            ),
            (
                "missing_eos",
                format!(
                    r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"Split","pattern":{{"Regex":"|\\p{{N}}|"}}}}}}"#,
                    base_vocab_json()
                ),
            ),
        ];
        for (name, payload) in bad_cases {
            fs::write(dir.join("tokenizer.json"), payload).unwrap();
            assert!(
                load_hf_tokenizer(&dir).is_err(),
                "expected untrusted HF tokenizer case {name} to fail"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
