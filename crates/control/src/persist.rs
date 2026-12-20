//! Atomic edits of settings values while retaining handwritten comments.

use std::{fs, io, path::Path};

use inference_engine::json;

use crate::settings::{ModelEntry, Settings};

pub(crate) fn stage_models(
    raw: &str,
    config_dir: &Path,
    models: &[ModelEntry],
) -> io::Result<String> {
    let mut rendered = String::from("[");
    for (i, model) in models.iter().enumerate() {
        if i != 0 {
            rendered.push(',');
        }
        let stored = crate::settings_path::persist_path(config_dir, &model.path);
        rendered.push_str("\n    {\"id\": ");
        rendered.push_str(&json::quote(&model.id));
        rendered.push_str(", \"path\": ");
        rendered.push_str(&json::quote(&stored.to_string_lossy()));
        if let Some(context) = model.context {
            rendered.push_str(&format!(", \"context\": {context}"));
        }
        rendered.push_str(&format!(", \"max_new_tokens\": {}, \"temperature\": {}, \"top_k\": {}, \"top_p\": {}, \"seed\": {}", model.generation.max_new_tokens, model.generation.sampling.temperature, model.generation.sampling.top_k, model.generation.sampling.top_p, model.generation.sampling.seed));
        if let Some(repo) = &model.repo {
            rendered.push_str(", \"repo\": ");
            rendered.push_str(&json::quote(repo));
        }
        if let Some(revision) = &model.revision {
            rendered.push_str(", \"revision\": ");
            rendered.push_str(&json::quote(revision));
        }
        if !model.files.is_empty() {
            rendered.push_str(", \"files\": [");
            for (file_index, file) in model.files.iter().enumerate() {
                if file_index != 0 {
                    rendered.push(',');
                }
                rendered.push_str("{\"name\": ");
                rendered.push_str(&json::quote(&file.name));
                rendered.push_str(", \"sha256\": ");
                rendered.push_str(&json::quote(&file.sha256));
                rendered.push('}');
            }
            rendered.push(']');
        }
        rendered.push('}');
    }
    rendered.push_str("\n  ]");
    replace(raw, "models", &rendered)
}

pub(crate) fn stage_cache_limit(raw: &str, limit_mib: usize) -> io::Result<String> {
    let Some((cache_start, cache_end)) = span(raw, "cache")? else {
        return replace(raw, "cache", &format!(r#"{{"limit_mib":{limit_mib}}}"#));
    };
    let old = &raw[cache_start..cache_end];
    let updated = replace(old, "limit_mib", &limit_mib.to_string())?;
    let mut result = raw.to_owned();
    result.replace_range(cache_start..cache_end, &updated);
    Ok(result)
}

pub(crate) fn commit(path: &Path, updated: &str) -> io::Result<()> {
    Settings::parse(path, updated)?;
    if !fs::symlink_metadata(path)?.file_type().is_file() {
        return Err(invalid("settings must be a regular file"));
    }
    let parent = crate::settings_path::parent_dir(path);
    let mut temp = parent.join(format!(".inference-{}.tmp", std::process::id()));
    for n in 0..100u32 {
        if n != 0 {
            temp = parent.join(format!(".inference-{}-{n}.tmp", std::process::id()));
        }
        match crate::credentials::create_private(&temp, updated.as_bytes()) {
            Ok(()) => {
                let result = fs::rename(&temp, path);
                if result.is_err() {
                    let _ = fs::remove_file(&temp);
                }
                return result;
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "cannot reserve settings temp file",
    ))
}

fn replace(raw: &str, key: &str, value: &str) -> io::Result<String> {
    if let Some((start, end)) = span(raw, key)? {
        let preserved = comments(&raw[start..end])?;
        let mut result = raw.to_owned();
        let replacement = if preserved.is_empty() {
            value.to_owned()
        } else {
            // Keep comments from edited values in a JSONC-safe position.
            format!("{value}\n{preserved}\n")
        };
        result.replace_range(start..end, &replacement);
        Ok(result)
    } else {
        let clean = crate::jsonc::strip_comments(raw)?;
        let close = clean
            .rfind('}')
            .ok_or_else(|| invalid("settings must be an object"))?;
        let before = &clean[..close];
        let comma = if before.trim_end().ends_with('{') {
            ""
        } else {
            ","
        };
        let mut result = raw.to_owned();
        result.insert_str(
            close,
            &format!("{comma}\n  {}: {value}\n", json::quote(key)),
        );
        Ok(result)
    }
}

fn span(raw: &str, key: &str) -> io::Result<Option<(usize, usize)>> {
    let clean = crate::jsonc::strip_comments(raw)?;
    let b = clean.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => {
                let start = i + 1;
                i = string_end(b, i)?;
                if depth == 1 && &clean[start..i - 1] == key {
                    let mut at = i;
                    while b.get(at).is_some_and(u8::is_ascii_whitespace) {
                        at += 1;
                    }
                    if b.get(at) != Some(&b':') {
                        continue;
                    }
                    at += 1;
                    while b.get(at).is_some_and(u8::is_ascii_whitespace) {
                        at += 1;
                    }
                    let end = value_end(b, at)?;
                    return Ok(Some((at, end)));
                }
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            _ => i += 1,
        }
    }
    Ok(None)
}

fn string_end(b: &[u8], mut i: usize) -> io::Result<usize> {
    i += 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'"' => return Ok(i + 1),
            _ => i += 1,
        }
    }
    Err(invalid("unterminated string"))
}

fn value_end(b: &[u8], start: usize) -> io::Result<usize> {
    let mut i = start;
    let mut depth = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => i = string_end(b, i)?,
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' if depth == 0 => break,
            b'}' | b']' => {
                depth -= 1;
                i += 1;
            }
            b',' if depth == 0 => break,
            _ => i += 1,
        }
    }
    Ok(i)
}

fn comments(raw: &str) -> io::Result<String> {
    let clean = crate::jsonc::strip_comments(raw)?;
    let b = raw.as_bytes();
    let c = clean.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] == b'/' && b[i + 1] == b'/' && c[i] == b' ' {
            let end = b[i..]
                .iter()
                .position(|v| *v == b'\n')
                .map(|n| i + n)
                .unwrap_or(b.len());
            out.push_str(&raw[i..end]);
            out.push('\n');
            i = end;
        } else {
            i += 1;
        }
    }
    Ok(out)
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_keep_comments_and_parse_cleanly() {
        let raw = "{\n // heading\n \"version\": 1,\n \"models\": [ // models\n ],\n \"cache\": {\"limit_mib\": 5} // cache note\n}\n";
        let updated = stage_models(raw, Path::new("/tmp/config"), &[]).unwrap();
        let updated = stage_cache_limit(&updated, 9).unwrap();
        assert!(updated.contains("// heading"));
        assert!(updated.contains("// models"));
        assert!(updated.contains("// cache note"));
        let settings = Settings::parse(Path::new("/tmp/config/inference.jsonc"), &updated).unwrap();
        assert_eq!(settings.cache_limit_mib, Some(9));
    }
}

#[test]
fn first_cache_ceiling_preserves_minimal_settings() {
    let updated = stage_cache_limit("{\n// limits are optional\n\"version\":1\n}", 42).unwrap();
    assert!(updated.contains("// limits are optional"));
    let clean = crate::jsonc::strip_comments(&updated).unwrap();
    assert_eq!(
        json::parse(&clean)
            .unwrap()
            .get("cache")
            .unwrap()
            .get("limit_mib")
            .unwrap()
            .as_usize(),
        Some(42)
    );
}
