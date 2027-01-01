//! Persistent content-addressed SSD prefix cache with LRU budget enforcement,
//! partial suffix invalidation via periodic checkpoints, and untrusted-file
//! quarantine on corruption.
#![cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]

use super::{
    BLOCK_TOKENS,
    disk_cache_bg::{BackgroundWriter, stream_slices_to_bg},
    disk_cache_format::{
        CheckpointEntry, CheckpointRecord, DiskHeader, DiskPrefixKey, KvSliceEntry, KvSliceSpec,
        parse_and_validate_header,
    },
    disk_cache_io::{BulkExtentWriter, OwnedWriteMeta, VerifiedExtentReader},
    sha256::{Sha256, chain_sha256_blocks},
};
use crate::Result;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

/// Default persistent SSD prefix cache budget (`50 GiB`, `METHOD.md §7.2`).
pub const DEFAULT_DISK_CACHE_MIB: usize = 51_200;

/// Configuration for the persistent SSD prefix cache (`max_bytes == 0` disables it).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiskCacheConfig {
    pub dir: PathBuf,
    pub max_bytes: u64,
}

impl Default for DiskCacheConfig {
    fn default() -> Self {
        Self {
            dir: default_disk_cache_dir(),
            max_bytes: (DEFAULT_DISK_CACHE_MIB as u64) * 1024 * 1024,
        }
    }
}

/// Default persistent prefix cache path (`~/.local/share/inference/cache/prefix`
/// on Linux, `%LOCALAPPDATA%\inference\cache\prefix` on Windows).
pub fn default_disk_cache_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local)
                .join("inference")
                .join("cache")
                .join("prefix");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("inference")
            .join("cache")
            .join("prefix");
    }
    std::env::temp_dir().join("inference-prefix-cache")
}

/// Live telemetry for the persistent SSD prefix cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DiskCacheStats {
    pub entries: usize,
    pub total_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub saves: u64,
    pub evictions: u64,
    pub pending_saves: u64,
    pub dropped_saves: u64,
    pub save_errors: u64,
}

/// Matched persistent prefix entry ready for verified streaming restore.
#[derive(Clone, Debug)]
pub(crate) struct DiskMatch {
    pub(crate) id: [u8; 16],
    pub(crate) path: PathBuf,
    pub(crate) matched_tokens: usize,
    pub(crate) checkpoint: CheckpointEntry,
    pub(crate) header: DiskHeader,
}

pub(crate) struct IndexedEntry {
    pub(crate) id: [u8; 16],
    pub(crate) path: PathBuf,
    pub(crate) bytes: u64,
    pub(crate) last_used: u64,
    pub(crate) header: DiskHeader,
}

pub(crate) struct CacheState {
    max_bytes: u64,
    pub(crate) entries: HashMap<[u8; 16], IndexedEntry>,
    pub(crate) total_bytes: u64,
    pub(crate) clock: u64,
    pub(crate) stats: DiskCacheStats,
}

/// Thread-safe persistent content-addressed SSD prefix cache.
pub(crate) struct DiskPrefixCache {
    dir: PathBuf,
    state: Arc<Mutex<CacheState>>,
    bg: BackgroundWriter,
}

impl DiskPrefixCache {
    /// Opens or creates the cache directory, cleans up orphan `.tmp` files,
    /// scans and validates existing `.infcache` entries, and enforces `max_bytes`.
    pub(crate) fn open(config: DiskCacheConfig) -> Result<Option<Self>> {
        if config.max_bytes == 0 {
            return Ok(None);
        }
        fs::create_dir_all(&config.dir)?;
        let meta = fs::symlink_metadata(&config.dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(crate::Error::invalid(
                "disk prefix cache path must be a real directory, not a symlink",
            ));
        }

        let mut loaded = Vec::new();
        for entry in fs::read_dir(&config.dir)? {
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.ends_with(".tmp") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if !name.ends_with(".infcache") {
                continue;
            }
            let file_len = meta.len();
            let valid = File::open(&path)
                .ok()
                .and_then(|mut f| parse_and_validate_header(&mut f, file_len));
            let Some(header) = valid else {
                // Corrupt or incompatible untrusted cache file -> evict cleanly.
                let _ = fs::remove_file(&path);
                continue;
            };
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            let id = entry_id(&header);
            loaded.push((mtime, id, path, file_len, header));
        }
        loaded.sort_by_key(|(mtime, _, _, _, _)| *mtime);

        let mut state = CacheState {
            max_bytes: config.max_bytes,
            entries: HashMap::new(),
            total_bytes: 0,
            clock: 0,
            stats: DiskCacheStats::default(),
        };
        for (_, id, path, bytes, header) in loaded {
            state.clock += 1;
            let last_used = state.clock;
            if let Some(old) = state.entries.insert(
                id,
                IndexedEntry {
                    id,
                    path,
                    bytes,
                    last_used,
                    header,
                },
            ) {
                state.total_bytes = state.total_bytes.saturating_sub(old.bytes);
            }
            state.total_bytes = state.total_bytes.saturating_add(bytes);
        }
        evict_to_budget(&mut state);
        state.stats.entries = state.entries.len();
        state.stats.total_bytes = state.total_bytes;

        let state = Arc::new(Mutex::new(state));
        let bg = BackgroundWriter::start(Arc::clone(&state));
        Ok(Some(Self {
            dir: config.dir,
            state,
            bg,
        }))
    }

    #[cfg(test)]
    pub(crate) fn wait_idle(&self) {
        self.bg.wait_idle();
    }

    pub(crate) fn set_limit(&self, bytes: u64) -> Result<()> {
        let mut s = self.state.lock().expect("disk cache lock");
        s.max_bytes = bytes;
        evict_to_budget(&mut s);
        s.stats.entries = s.entries.len();
        s.stats.total_bytes = s.total_bytes;
        if s.total_bytes > bytes {
            return Err(crate::Error::invalid("could not trim disk cache"));
        }
        Ok(())
    }

    pub(crate) fn stats(&self) -> DiskCacheStats {
        let s = self.state.lock().expect("disk cache lock");
        s.stats
    }

    /// Probes for the longest matching checkpoint (`<= min(prompt_prefix, max_tokens)`).
    /// Supports both exact full-prefix resume and partial suffix invalidation.
    pub(crate) fn probe(
        &self,
        key: &DiskPrefixKey,
        tokens: &[u32],
        max_tokens: usize,
    ) -> Option<DiskMatch> {
        let cap = tokens.len().saturating_sub(1).min(max_tokens);
        if cap < BLOCK_TOKENS {
            return None;
        }
        let seed = key.seed_hash();
        let query_hashes = chain_sha256_blocks(&seed, &tokens[..cap]);
        if query_hashes.is_empty() {
            return None;
        }

        let mut state = self.state.lock().expect("disk cache lock");
        let mut best: Option<(usize, [u8; 16], CheckpointEntry)> = None;
        for entry in state.entries.values() {
            if entry.header.key != *key {
                continue;
            }
            let max_blocks = query_hashes.len().min(entry.header.block_hashes.len());
            let mut matched_blocks = 0usize;
            while matched_blocks < max_blocks
                && query_hashes[matched_blocks] == entry.header.block_hashes[matched_blocks]
            {
                matched_blocks += 1;
            }
            if matched_blocks == 0 {
                continue;
            }
            let matched_tokens = matched_blocks * BLOCK_TOKENS;
            let Some(cp) = entry
                .header
                .checkpoints
                .iter()
                .copied()
                .filter(|c| (c.token_pos as usize) <= matched_tokens)
                .max_by_key(|c| c.token_pos)
            else {
                continue;
            };
            let pos = cp.token_pos as usize;
            if best.as_ref().is_none_or(|(b, _, _)| pos > *b) {
                best = Some((pos, entry.id, cp));
            }
        }
        let Some((matched_tokens, id, checkpoint)) = best else {
            state.stats.misses += 1;
            return None;
        };
        state.clock += 1;
        let clock = state.clock;
        let entry = state.entries.get_mut(&id)?;
        entry.last_used = clock;
        Some(DiskMatch {
            id,
            path: entry.path.clone(),
            matched_tokens,
            checkpoint,
            header: entry.header.clone(),
        })
    }

    /// Streams verified checkpoint and KV slice prefixes from disk.
    /// Returns `Ok(false)` and removes the entry if any integrity check fails.
    pub(crate) fn restore(
        &self,
        matched: &DiskMatch,
        on_checkpoint: impl FnOnce(&[u8]) -> Result<()>,
        mut on_slice: impl FnMut(&KvSliceEntry, u64, &mut VerifiedExtentReader<'_>) -> Result<bool>,
    ) -> Result<bool> {
        let result = (|| -> Result<bool> {
            let meta = match fs::symlink_metadata(&matched.path) {
                Ok(m) if !m.file_type().is_symlink() && m.is_file() => m,
                _ => return Ok(false),
            };
            let mut file = match File::open(&matched.path) {
                Ok(f) => f,
                Err(_) => return Ok(false),
            };
            // Re-validate header against live file size in case modified on disk.
            let Some(live_header) = parse_and_validate_header(&mut file, meta.len()) else {
                return Ok(false);
            };
            if live_header.key != matched.header.key
                || live_header.token_count != matched.header.token_count
                || live_header.slices.len() != matched.header.slices.len()
            {
                return Ok(false);
            }
            let cp = matched.checkpoint;
            if file.seek(SeekFrom::Start(cp.offset)).is_err() {
                return Ok(false);
            }
            let mut cp_buf = vec![0u8; cp.len as usize];
            if file.read_exact(&mut cp_buf).is_err() || Sha256::digest(&cp_buf) != cp.sha256 {
                return Ok(false);
            }
            let mut reader = VerifiedExtentReader::new(&mut file, &live_header);
            for slice in &live_header.slices {
                let Some(prefix_bytes) = slice
                    .spec
                    .prefix_bytes(cp.token_pos, live_header.token_count)
                else {
                    return Ok(false);
                };
                if !on_slice(slice, prefix_bytes, &mut reader)? {
                    return Ok(false);
                }
            }
            on_checkpoint(&cp_buf)?;
            Ok(true)
        })();

        match result {
            Ok(true) => {
                let mut s = self.state.lock().expect("disk cache lock");
                s.stats.hits += 1;
                Ok(true)
            }
            Ok(false) => {
                self.quarantine_entry(matched.id, &matched.path);
                Ok(false)
            }
            Err(err) => Err(err),
        }
    }

    /// Saves a new prefix entry atomically, updating LRU state and enforcing `max_bytes`.
    pub(crate) fn save(
        &self,
        key: DiskPrefixKey,
        tokens: &[u32],
        checkpoints: &[CheckpointRecord],
        slices: &[KvSliceSpec],
        write_slices: impl FnOnce(&mut BulkExtentWriter<'_>) -> Result<()>,
    ) -> Result<bool> {
        if tokens.len() < BLOCK_TOKENS
            || !tokens.len().is_multiple_of(BLOCK_TOKENS)
            || checkpoints.is_empty()
        {
            return Ok(false);
        }
        let est_bulk: u64 = slices
            .iter()
            .try_fold(0u64, |acc, s| acc.checked_add(s.total_bytes()?))
            .unwrap_or(u64::MAX);
        let seed = key.seed_hash();
        let block_hashes = chain_sha256_blocks(&seed, tokens);
        let tail = block_hashes.last().expect("non-empty blocks");
        let mut id = [0u8; 16];
        id.copy_from_slice(&tail[..16]);

        {
            let state = self.state.lock().expect("disk cache lock");
            if est_bulk >= state.max_bytes {
                return Ok(false);
            }
            if state.entries.contains_key(&id) {
                return Ok(true);
            }
        }

        let hex = hex16(&id);
        let final_path = self.dir.join(format!("{hex}.infcache"));
        let pid = std::process::id();
        let tmp_path = self.dir.join(format!("{hex}.{pid}.tmp"));
        let meta = OwnedWriteMeta {
            key,
            token_count: tokens.len() as u32,
            block_hashes,
            checkpoints: checkpoints.to_vec(),
            slices: slices.to_vec(),
        };
        let Some(session) = self.bg.try_begin(id, tmp_path, final_path, meta) else {
            return Ok(false);
        };
        stream_slices_to_bg(session, slices, write_slices)
    }

    fn quarantine_entry(&self, id: [u8; 16], path: &Path) {
        let _ = fs::remove_file(path);
        let mut state = self.state.lock().expect("disk cache lock");
        if let Some(old) = state.entries.remove(&id) {
            state.total_bytes = state.total_bytes.saturating_sub(old.bytes);
            state.stats.evictions += 1;
        }
        state.stats.misses += 1;
        state.stats.entries = state.entries.len();
        state.stats.total_bytes = state.total_bytes;
    }
}

pub(crate) fn evict_to_budget(state: &mut CacheState) {
    while state.total_bytes > state.max_bytes && !state.entries.is_empty() {
        let Some((&victim_id, _)) = state.entries.iter().min_by_key(|(_, e)| e.last_used) else {
            break;
        };
        if let Some(victim) = state.entries.remove(&victim_id) {
            if let Err(e) = fs::remove_file(&victim.path)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                state.entries.insert(victim_id, victim);
                state.stats.save_errors += 1;
                break;
            }
            state.total_bytes = state.total_bytes.saturating_sub(victim.bytes);
            state.stats.evictions += 1;
        }
    }
}

fn entry_id(header: &DiskHeader) -> [u8; 16] {
    let mut id = [0u8; 16];
    if let Some(last) = header.block_hashes.last() {
        id.copy_from_slice(&last[..16]);
    }
    id
}

fn hex16(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
