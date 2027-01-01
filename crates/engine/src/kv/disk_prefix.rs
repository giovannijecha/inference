//! Shared persistent-prefix transaction over architecture-owned state slices.

use super::{
    BLOCK_TOKENS,
    disk_cache::DiskPrefixCache,
    disk_cache_format::{CheckpointRecord, DiskPrefixKey, KvSliceEntry, KvSliceSpec},
    disk_cache_io::{BulkExtentWriter, IO_BUF_BYTES, VerifiedExtentReader},
};
use crate::{ComputeProfile, Result};

/// Architecture-owned bytes and storage layout; the transaction owns matching,
/// save and restore order, integrity handling, and checkpoint selection.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) trait DiskPrefixState {
    fn key(&self, fingerprint: [u8; 32], profile: ComputeProfile) -> Result<DiskPrefixKey>;
    fn context(&self) -> usize;
    fn can_probe(&self) -> bool {
        true
    }
    fn describe(&self, tokens: usize) -> Result<Option<Vec<KvSliceSpec>>>;
    fn fallback_checkpoint(&self, _pos: usize) -> Result<Option<CheckpointRecord>> {
        Ok(None)
    }
    fn write_slices(
        &self,
        tokens: usize,
        writer: &mut BulkExtentWriter<'_>,
        bounce: &mut [u8],
    ) -> Result<()>;
    fn prepare_restore(&mut self, _pos: usize) -> Result<bool> {
        Ok(true)
    }
    fn read_slice(
        &mut self,
        slice: &KvSliceEntry,
        prefix_bytes: u64,
        reader: &mut VerifiedExtentReader<'_>,
    ) -> Result<bool>;
    fn apply_checkpoint(&mut self, pos: usize, payload: &[u8]) -> Result<bool>;
    fn complete_restore(&mut self, _pos: usize, _tokens: &[u32]) {}
    fn invalidate_restore(&mut self) {}
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn save<S: DiskPrefixState + ?Sized>(
    state: &S,
    cache: &DiskPrefixCache,
    fingerprint: [u8; 32],
    profile: ComputeProfile,
    tokens: &[u32],
    checkpoints: &[CheckpointRecord],
) -> Result<bool> {
    if tokens.len() < BLOCK_TOKENS || !tokens.len().is_multiple_of(BLOCK_TOKENS) {
        return Ok(false);
    }
    let Some(specs) = state.describe(tokens.len())? else {
        return Ok(false);
    };
    let fallback;
    let cps = if checkpoints.is_empty() {
        let Some(cp) = state.fallback_checkpoint(tokens.len())? else {
            return Ok(false);
        };
        fallback = [cp];
        &fallback[..]
    } else {
        checkpoints
    };
    let key = state.key(fingerprint, profile)?;
    let mut bounce = vec![0_u8; IO_BUF_BYTES];
    cache.save(key, tokens, cps, &specs, |writer| {
        state.write_slices(tokens.len(), writer, &mut bounce)
    })
}

/// Outcome of an attempted persistent SSD prefix restore.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum RestoreOutcome {
    /// Restore did not begin mutating the workspace; any existing RAM prefix
    /// state installed on the workspace remains valid and untouched.
    #[default]
    NotAttempted,
    /// Restore succeeded completely through `pos` tokens.
    Restored(usize),
    /// Restore mutated or prepared the workspace, then encountered invalid or
    /// corrupted cached data and reset the workspace cleanly back to position 0.
    ResetOnFailure,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn restore<S: DiskPrefixState + ?Sized>(
    state: &mut S,
    cache: &DiskPrefixCache,
    fingerprint: [u8; 32],
    profile: ComputeProfile,
    tokens: &[u32],
    min_tokens: usize,
) -> Result<RestoreOutcome> {
    if tokens.len() <= BLOCK_TOKENS || !state.can_probe() {
        return Ok(RestoreOutcome::NotAttempted);
    }
    let key = state.key(fingerprint, profile)?;
    let Some(matched) = cache.probe(&key, tokens, state.context().saturating_sub(1)) else {
        return Ok(RestoreOutcome::NotAttempted);
    };
    let pos = matched.matched_tokens;
    if pos <= min_tokens || !pos.is_multiple_of(BLOCK_TOKENS) {
        return Ok(RestoreOutcome::NotAttempted);
    }
    match state.prepare_restore(pos) {
        Ok(true) => {}
        Ok(false) => return Ok(RestoreOutcome::NotAttempted),
        Err(err) => {
            state.invalidate_restore();
            return Err(err);
        }
    }
    let mut checkpoint = Vec::new();
    let ok = match cache.restore(
        &matched,
        |bytes| {
            checkpoint.extend_from_slice(bytes);
            Ok(())
        },
        |slice, prefix_bytes, reader| state.read_slice(slice, prefix_bytes, reader),
    ) {
        Ok(ok) => ok,
        Err(err) => {
            state.invalidate_restore();
            return Err(err);
        }
    };
    if !ok {
        state.invalidate_restore();
        return Ok(RestoreOutcome::ResetOnFailure);
    }
    match state.apply_checkpoint(pos, &checkpoint) {
        Ok(true) => {
            state.complete_restore(pos, tokens);
            Ok(RestoreOutcome::Restored(pos))
        }
        Ok(false) => {
            state.invalidate_restore();
            Ok(RestoreOutcome::ResetOnFailure)
        }
        Err(err) => {
            state.invalidate_restore();
            Err(err)
        }
    }
}

#[cfg(test)]
#[path = "disk_prefix_tests.rs"]
mod tests;
