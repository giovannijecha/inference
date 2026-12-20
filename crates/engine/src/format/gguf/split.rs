//! Multi-shard GGUF filename resolution (`...-00001-of-0000N.gguf`).

use std::path::{Path, PathBuf};

use crate::{Error, Result};

/// Resolves sibling shard paths for a multi-shard GGUF file.
/// Expects `<stem>-00001-of-0000N.gguf` (1-based 5-digit indices).
pub(super) fn resolve_gguf_shards(
    path: &Path,
    split_no: u32,
    split_count: u32,
) -> Result<Vec<PathBuf>> {
    if split_count == 0 || split_count > 128 || split_no >= split_count {
        return Err(Error::invalid("invalid split GGUF shard index or count"));
    }
    if split_count == 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    if split_no != 0 {
        return Err(Error::invalid(
            "open shard 00001 of a multi-shard GGUF checkpoint",
        ));
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::invalid("split GGUF path must be valid UTF-8"))?;
    let expected_suffix = format!("-00001-of-{split_count:05}.gguf");
    let prefix = name.strip_suffix(&expected_suffix).ok_or_else(|| {
        Error::invalid(format!(
            "split GGUF filename must end with {expected_suffix}"
        ))
    })?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(split_count as usize);
    for idx in 1..=split_count {
        let shard_path = parent.join(format!("{prefix}-{idx:05}-of-{split_count:05}.gguf"));
        if !shard_path.is_file() {
            return Err(Error::invalid(format!(
                "missing GGUF shard {}",
                shard_path.display()
            )));
        }
        out.push(shard_path);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::resolve_gguf_shards;
    use std::{
        env, fs, process,
        sync::atomic::{AtomicU64, Ordering},
    };

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("inference-split-{}-{}-{tag}", process::id(), id));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolves_valid_shards_and_rejects_untrusted_split_metadata() {
        let dir = temp_dir("cases");
        let s1 = dir.join("model-00001-of-00002.gguf");
        let s2 = dir.join("model-00002-of-00002.gguf");
        fs::write(&s1, b"GGUF").unwrap();

        // Single-shard passes through directly.
        assert_eq!(resolve_gguf_shards(&s1, 0, 1).unwrap(), vec![s1.clone()]);

        // Invalid count / index bounds.
        assert!(resolve_gguf_shards(&s1, 0, 0).is_err());
        assert!(resolve_gguf_shards(&s1, 0, 129).is_err());
        assert!(resolve_gguf_shards(&s1, 2, 2).is_err());
        assert!(resolve_gguf_shards(&s1, 1, 2).is_err());

        // Bad filename suffix for split_count = 2.
        let bad_name = dir.join("model.gguf");
        fs::write(&bad_name, b"GGUF").unwrap();
        assert!(resolve_gguf_shards(&bad_name, 0, 2).is_err());

        // Missing sibling shard 00002.
        assert!(resolve_gguf_shards(&s1, 0, 2).is_err());

        // Present sibling shard 00002 succeeds.
        fs::write(&s2, b"GGUF").unwrap();
        assert_eq!(resolve_gguf_shards(&s1, 0, 2).unwrap(), vec![s1, s2]);

        let _ = fs::remove_dir_all(&dir);
    }
}
