//! Refuse an occupied endpoint or a cache not explicitly reserved for this run.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

use inference_engine::json::{self, Value};

use super::{
    args::{Args, Result},
    plan::MODELS,
};

const MARKER: &str = ".inference-robustness-cache";

pub fn check(args: &Args) -> Result<()> {
    let raw = fs::read_to_string(&args.config).map_err(|e| e.to_string())?;
    let clean = strip_comments(&raw);
    let doc = json::parse(&clean).map_err(|e| format!("invalid JSONC settings: {e}"))?;
    let listen = string(&doc, "listen")?;
    if args.endpoint != format!("http://{listen}") || !listen.starts_with("127.0.0.1:") {
        return Err("settings listen address must equal the loopback endpoint".into());
    }
    if doc.get("allow_lan").and_then(Value::as_bool) == Some(true) {
        return Err("robustness requires loopback-only settings".into());
    }
    if !string(&doc, "device")?.starts_with("cuda:") {
        return Err("robustness requires CUDA placement".into());
    }
    let limits = doc.get("limits").ok_or("settings limits are required")?;
    if number(limits, "max_active")? != 4 || number(limits, "max_batch")? != 4 {
        return Err("settings must specify max_active=4 and max_batch=4".into());
    }
    let default_context = doc
        .get("defaults")
        .and_then(|v| v.get("context"))
        .and_then(Value::as_u64);
    let models = doc
        .get("models")
        .and_then(Value::as_array)
        .ok_or("models array required")?;
    let mut ids = BTreeSet::new();
    for model in models {
        ids.insert(string(model, "id")?);
        let context = model
            .get("context")
            .and_then(Value::as_u64)
            .or(default_context);
        if context != Some(2048) {
            return Err("every model must have context 2048".into());
        }
    }
    if ids != MODELS.into_iter().collect() {
        return Err("settings must register exactly alpha, beta, third, fourth".into());
    }
    let cache = doc.get("cache").ok_or("cache settings required")?;
    if number(cache, "limit_mib")? == 0 {
        return Err("SSD cache limit must be positive".into());
    }
    let configured = PathBuf::from(string(cache, "path")?);
    let configured = if configured.is_absolute() {
        configured
    } else {
        args.config
            .parent()
            .unwrap_or(Path::new("."))
            .join(configured)
    };
    fs::create_dir_all(&args.cache_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&args.out).map_err(|e| e.to_string())?;
    let configured = configured
        .canonicalize()
        .map_err(|e| format!("configured cache path: {e}"))?;
    let cache_dir = args.cache_dir.canonicalize().map_err(|e| e.to_string())?;
    let out = args.out.canonicalize().map_err(|e| e.to_string())?;
    if configured != cache_dir {
        return Err("--cache-dir does not match settings cache.path".into());
    }
    if out.starts_with(&cache_dir) || cache_dir.starts_with(&out) {
        return Err("evidence and SSD cache directories must be separate".into());
    }
    let metadata = fs::symlink_metadata(&cache_dir).map_err(|e| e.to_string())?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err("SSD cache must be a real directory".into());
    }
    let marker = cache_dir.join(MARKER);
    if marker.exists() {
        if !fs::read_to_string(&marker)
            .map_err(|e| e.to_string())?
            .starts_with("Inference robustness cache\n")
        {
            return Err("invalid robustness cache marker".into());
        }
    } else {
        if fs::read_dir(&cache_dir)
            .map_err(|e| e.to_string())?
            .next()
            .is_some()
        {
            return Err("SSD cache contains data without a robustness marker".into());
        }
        fs::write(&marker, "Inference robustness cache\n").map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn string<'a>(value: &'a Value<'_>, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string {key}"))
}

fn number(value: &Value<'_>, key: &str) -> Result<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing integer {key}"))
}

fn strip_comments(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = bytes.to_vec();
    let mut in_string = false;
    let mut escaped = false;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else if byte == b'"' {
            in_string = true;
        } else if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
            while index < bytes.len() && bytes[index] != b'\n' {
                if bytes[index] != b'\r' {
                    out[index] = b' ';
                }
                index += 1;
            }
        }
        index += 1;
    }
    String::from_utf8(out).expect("JSONC input was UTF-8")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comment_strip_preserves_strings_and_lines() {
        let input = "{\"path\":\"http://host\", // comment\n\"n\":1}";
        let clean = strip_comments(input);
        assert_eq!(
            json::parse(&clean)
                .unwrap()
                .get("path")
                .and_then(Value::as_str),
            Some("http://host")
        );
        assert_eq!(clean.len(), input.len());
    }
}
