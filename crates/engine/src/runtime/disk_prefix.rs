//! Checkpoint fingerprinting and session-level dispatch into the persistent
//! content-addressed SSD prefix cache across all supported architectures.

use super::{LoadOptions, Session};
use crate::{
    Result,
    runtime::kv::{
        BLOCK_TOKENS,
        disk_cache::{
            DEFAULT_DISK_CACHE_MIB, DiskCacheConfig, DiskPrefixCache, default_disk_cache_dir,
        },
        sha256::Sha256,
    },
};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Minimum aligned prefix length persisted to SSD (`1,024` tokens); shorter
/// prompts use the in-memory Radix prefix cache with zero SSD write overhead.
pub(super) const MIN_DISK_CACHE_TOKENS: usize = 1_024;

/// Opens the persistent SSD prefix cache according to `LoadOptions`.
/// `disk_cache_mib == Some(0)` explicitly disables persistent caching.
pub(super) fn open_disk_cache(options: &LoadOptions) -> Result<Option<DiskPrefixCache>> {
    let mib = options.disk_cache_mib.unwrap_or(DEFAULT_DISK_CACHE_MIB);
    if mib == 0 {
        return Ok(None);
    }
    let dir = options
        .disk_cache_dir
        .clone()
        .unwrap_or_else(default_disk_cache_dir);
    let max_bytes = (mib as u64).saturating_mul(1024 * 1024);
    DiskPrefixCache::open(DiskCacheConfig { dir, max_bytes })
}

/// Computes a fast deterministic SHA-256 checkpoint fingerprint from file
/// length and head/tail samples (GGUF file or HuggingFace Safetensors directory).
pub(super) fn compute_model_fingerprint(path: &Path) -> Result<[u8; 32]> {
    let mut sha = Sha256::new();
    if path.is_dir() {
        sha.update(b"DIR-V1");
        let mut names = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
                && (name.ends_with(".safetensors")
                    || name == "config.json"
                    || name == "model.safetensors.index.json"
                    || name == "tokenizer.json")
            {
                names.push((name.to_string(), p));
            }
        }
        names.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, p) in names {
            sha.update(name.as_bytes());
            hash_file_sample(&p, &mut sha)?;
        }
    } else {
        sha.update(b"FILE-V1");
        hash_file_sample(path, &mut sha)?;
    }
    Ok(sha.finalize())
}

fn hash_file_sample(path: &Path, sha: &mut Sha256) -> Result<()> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    sha.update(&len.to_le_bytes());
    let sample = (len.min(65_536)) as usize;
    if sample > 0 {
        let mut buf = vec![0u8; sample];
        f.read_exact(&mut buf)?;
        sha.update(&buf);
        if len > 65_536 {
            f.seek(SeekFrom::Start(len - sample as u64))?;
            f.read_exact(&mut buf)?;
            sha.update(&buf);
        }
    }
    Ok(())
}

/// Computes periodic checkpoint positions for partial suffix invalidation,
/// capped to `<= 8` intermediate points plus any caller hint and `save_boundary`.
pub(super) fn periodic_disk_checkpoints(save_boundary: usize, checkpoints: &mut Vec<usize>) {
    if save_boundary < 4_096 {
        return;
    }
    let stride = if save_boundary <= 32_768 {
        4_096
    } else if save_boundary <= 131_072 {
        16_384
    } else if save_boundary <= 524_288 {
        65_536
    } else {
        131_072
    };
    let mut pos = stride;
    while pos < save_boundary {
        let aligned = (pos / BLOCK_TOKENS) * BLOCK_TOKENS;
        if aligned >= BLOCK_TOKENS && !checkpoints.contains(&aligned) {
            checkpoints.push(aligned);
        }
        pos = pos.saturating_add(stride);
    }
    // Also place a near-tail checkpoint (`save_boundary - 128`) so small edits
    // to the closing user turn/template suffix still hit ~99.9% of the prefix.
    if save_boundary >= 1_024 {
        let near_tail = ((save_boundary - 128) / BLOCK_TOKENS) * BLOCK_TOKENS;
        if near_tail >= BLOCK_TOKENS && !checkpoints.contains(&near_tail) {
            checkpoints.push(near_tail);
        }
    }
    checkpoints.sort_unstable();
}

impl Session<'_> {
    /// Probes the model's in-memory Radix and persistent SSD prefix caches (`B = 16`)
    /// on a fresh session (`position == 0`) and restores the longest matched prefix.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<usize> {
        use super::kv::disk_prefix::RestoreOutcome;
        self.check_state()?;
        if self.position != 0 || tokens.len() <= BLOCK_TOKENS {
            return Ok(0);
        }
        #[cfg(feature = "cuda")]
        let matched = match self.forward.restore_prefix(tokens) {
            Ok(n) => n,
            Err(err) => {
                self.invalidate();
                return Err(err);
            }
        };
        #[cfg(not(feature = "cuda"))]
        let matched = 0;
        let outcome = match self.restore_from_disk(tokens, matched) {
            Ok(outcome) => outcome,
            Err(err) => {
                self.invalidate();
                return Err(err);
            }
        };
        let best = match outcome {
            RestoreOutcome::NotAttempted => matched,
            RestoreOutcome::Restored(pos) => pos,
            RestoreOutcome::ResetOnFailure => {
                // Failed longer SSD restore invalidated and reset workspace state to 0;
                // reinstall any still-valid RAM prefix cleanly, or fall back to a cold miss.
                #[cfg(feature = "cuda")]
                match self.forward.restore_prefix(tokens) {
                    Ok(reinstalled) => reinstalled,
                    Err(err) => {
                        self.invalidate();
                        return Err(err);
                    }
                }
                #[cfg(not(feature = "cuda"))]
                0
            }
        };
        if best > 0 && best < tokens.len() && best < self.context {
            self.position = best;
            if matches!(outcome, RestoreOutcome::Restored(_)) {
                self.record_disk_checkpoint()?;
            }
            Ok(best)
        } else {
            Ok(0)
        }
    }

    /// Saves completed `B = 16`-aligned prefix state at `self.position` into
    /// both the in-memory Radix and persistent SSD prefix caches.
    pub fn save_prefix(&mut self, tokens: &[u32]) -> Result<()> {
        self.save_prefix_inner(tokens, true)
    }

    pub(crate) fn save_prefix_inner(&mut self, tokens: &[u32], flush_disk: bool) -> Result<()> {
        self.check_state()?;
        if tokens.len() != self.position
            || tokens.len() < BLOCK_TOKENS
            || !tokens.len().is_multiple_of(BLOCK_TOKENS)
        {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        self.forward.publish_prefix(tokens)?;
        if flush_disk {
            self.flush_to_disk(tokens)?;
        } else {
            self.record_disk_checkpoint()?;
        }
        Ok(())
    }

    /// Captures a lightweight point-in-time recurrent/sliding/PLE checkpoint at
    /// `self.position` (kept in RAM until `save_disk_prefix` flushes at prompt end).
    pub(crate) fn record_disk_checkpoint(&mut self) -> Result<()> {
        if self.disk_cache.is_none()
            || self.position < BLOCK_TOKENS
            || !self.position.is_multiple_of(BLOCK_TOKENS)
        {
            return Ok(());
        }
        if self
            .disk_checkpoints
            .iter()
            .any(|c| c.token_pos as usize == self.position)
        {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        let rec = self.forward.disk_checkpoint(self.position)?;
        #[cfg(not(feature = "cuda"))]
        let rec = None;
        if let Some(cp) = rec {
            self.disk_checkpoints.push(cp);
        }
        Ok(())
    }

    /// Probes and restores from the persistent SSD prefix cache if it beats `ram_hit`.
    pub(super) fn restore_from_disk(
        &mut self,
        tokens: &[u32],
        ram_hit: usize,
    ) -> Result<super::kv::disk_prefix::RestoreOutcome> {
        use super::kv::disk_prefix::RestoreOutcome;
        let Some(cache) = self.disk_cache else {
            return Ok(RestoreOutcome::NotAttempted);
        };
        if tokens.len() <= BLOCK_TOKENS {
            return Ok(RestoreOutcome::NotAttempted);
        }
        #[cfg(feature = "cuda")]
        let outcome = self.forward.with_disk_state(|state| {
            super::kv::disk_prefix::restore(
                state,
                cache,
                self.model_fingerprint,
                self.profile,
                tokens,
                ram_hit,
            )
        })?;
        #[cfg(not(feature = "cuda"))]
        let outcome = {
            let _ = (cache, ram_hit);
            RestoreOutcome::NotAttempted
        };
        Ok(outcome)
    }

    /// Persists the completed prefix KV + all recorded checkpoints to SSD asynchronously.
    /// May be called after decode has advanced past `tokens.len()`, because prefix
    /// KV blocks `0..tokens.len()` and checkpoints at `tokens.len()` are immutable.
    pub(crate) fn flush_to_disk(&mut self, tokens: &[u32]) -> Result<()> {
        let Some(cache) = self.disk_cache else {
            return Ok(());
        };
        if self.failed
            || tokens.len() > self.position
            || tokens.len() < MIN_DISK_CACHE_TOKENS
            || !tokens.len().is_multiple_of(BLOCK_TOKENS)
        {
            return Ok(());
        }
        if tokens.len() == self.position {
            self.record_disk_checkpoint()?;
        }
        if self.disk_checkpoints.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        let _saved = self.forward.with_disk_state(|state| {
            super::kv::disk_prefix::save(
                state,
                cache,
                self.model_fingerprint,
                self.profile,
                tokens,
                &self.disk_checkpoints,
            )
        })?;
        #[cfg(not(feature = "cuda"))]
        let _ = cache;
        Ok(())
    }
}

impl Session<'_> {
    /// Prefill up to the next reusable boundary, leaving the final prompt
    /// token for selection. The caller submits the last checkpoint after output.
    pub(super) fn retain_checkpoint(
        &mut self,
        prompt: &[u32],
        checkpoints: &[usize],
        evaluated: &mut usize,
        limit: usize,
        save: &mut Option<usize>,
    ) -> Result<bool> {
        let Some(next) = checkpoints.iter().copied().find(|&p| p > *evaluated) else {
            return Ok(false);
        };
        let end = evaluated.saturating_add(limit).min(next);
        self.retain(&prompt[*evaluated..end])?;
        *evaluated = end;
        if end == next {
            self.save_prefix_inner(&prompt[..end], false)?;
            if self.disk_cache.is_some() && checkpoints.last() == Some(&end) {
                *save = Some(end);
            }
        }
        Ok(true)
    }
}
