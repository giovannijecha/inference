//! Unified checkpoint format detection and bounded opening for GGUF and Safetensors.

use std::path::Path;

use crate::{
    Error, Result,
    format::{gguf::Gguf, safetensors::SafeTensors},
};

/// Supported on-disk checkpoint container formats.
pub(crate) enum Checkpoint {
    Gguf(Gguf),
    Safetensors {
        dir: std::path::PathBuf,
        tensors: SafeTensors,
    },
}

impl Checkpoint {
    /// Opens either a GGUF file (single or multi-shard, memory-mapped) or a
    /// HuggingFace Safetensors checkpoint directory.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        if path.is_dir() {
            let tensors = SafeTensors::open(path)?;
            return Ok(Self::Safetensors {
                dir: path.to_path_buf(),
                tensors,
            });
        }
        if path.is_file() {
            if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                let dir = path
                    .parent()
                    .ok_or_else(|| Error::invalid("safetensors file has no parent directory"))?
                    .to_path_buf();
                let tensors = SafeTensors::open(path)?;
                return Ok(Self::Safetensors { dir, tensors });
            }
            return Ok(Self::Gguf(Gguf::open_mapped(path)?));
        }
        Err(Error::invalid(format!(
            "checkpoint path does not exist: {}",
            path.display()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::Checkpoint;
    use std::{
        env, fs, process,
        sync::atomic::{AtomicU64, Ordering},
    };

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("inference-loader-{}-{}-{tag}", process::id(), id));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dispatches_valid_safetensors_and_rejects_untrusted_paths() {
        let dir = temp_dir("dispatch");
        assert!(Checkpoint::open(&dir.join("missing.gguf")).is_err());
        assert!(Checkpoint::open(&dir).is_err());

        let bad_gguf = dir.join("bad.gguf");
        fs::write(&bad_gguf, b"NOT_GGUF").unwrap();
        assert!(Checkpoint::open(&bad_gguf).is_err());

        let hdr = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(hdr.as_bytes());
        st_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        let st_path = dir.join("model.safetensors");
        fs::write(&st_path, &st_bytes).unwrap();

        assert!(matches!(
            Checkpoint::open(&st_path).unwrap(),
            Checkpoint::Safetensors { .. }
        ));
        assert!(matches!(
            Checkpoint::open(&dir).unwrap(),
            Checkpoint::Safetensors { .. }
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
