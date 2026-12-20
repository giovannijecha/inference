//! Local artifact registration and model identifier validation.

use crate::error::{ApiError, Result};
use std::{fs, path::Path};

pub(super) fn validate_model_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:/".contains(&b))
    {
        Err(ApiError::new(
            400,
            "invalid_model_id",
            "model ID must be a nonempty ASCII identifier (at most 128 bytes)",
        ))
    } else {
        Ok(())
    }
}

pub(super) fn artifact_bytes(path: &Path) -> Option<usize> {
    let meta = fs::metadata(path).ok()?;
    if meta.is_file() {
        return Some(meta.len() as usize);
    }
    if meta.is_dir() {
        let mut total = 0usize;
        for entry in fs::read_dir(path).ok()?.flatten() {
            if let Ok(m) = entry.metadata()
                && m.is_file()
            {
                total = total.saturating_add(m.len() as usize);
            }
        }
        return Some(total.max(1));
    }
    None
}
