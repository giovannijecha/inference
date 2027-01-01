//! On-disk v1 header layout, serialization, and strict untrusted-input validation
//! for the persistent content-addressed SSD prefix cache.
#![cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]

use super::{BLOCK_TOKENS, sha256::Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

pub(crate) const MAGIC: [u8; 8] = *b"INFCACHE";
pub(crate) const FORMAT_VERSION: u32 = 1;
/// Sequential NVMe extent alignment & integrity chunk size (`4 MiB`).
pub(crate) const EXTENT_ALIGN: u64 = 4 * 1024 * 1024;
pub(crate) const CHUNK_SIZE: usize = 4 * 1024 * 1024;
pub(crate) const FIXED_HEADER_BYTES: usize = 8 + 4 + 32 + 4 * 9 + 8 * 2 + 32; // 128 bytes
const MAX_BLOCKS: usize = 1_048_576 / BLOCK_TOKENS;
const MAX_CHECKPOINTS: usize = 256;
const MAX_SLICES: usize = 4096;
const MAX_CHUNKS: usize = 16_384; // up to 64 GiB per single entry
const MAX_CHECKPOINT_BYTES: u64 = 512 * 1024 * 1024;

/// Content-addressing namespace committing to model weights, architecture, KV
/// precision, and numerical compute profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct DiskPrefixKey {
    pub(crate) model_fingerprint: [u8; 32],
    pub(crate) arch_id: u32,
    pub(crate) kv_precision: u32,
    pub(crate) compute_profile: u32,
}

impl DiskPrefixKey {
    /// Deterministic SHA-256 root seed for chained block hashing.
    pub(crate) fn seed_hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(&MAGIC);
        h.update(&FORMAT_VERSION.to_le_bytes());
        h.update(&self.model_fingerprint);
        h.update(&self.arch_id.to_le_bytes());
        h.update(&self.kv_precision.to_le_bytes());
        h.update(&self.compute_profile.to_le_bytes());
        h.finalize()
    }
}

/// Compact point-in-time recurrent / sliding / PLE snapshot at `token_pos`.
#[derive(Clone, Debug)]
pub(crate) struct CheckpointRecord {
    pub(crate) token_pos: u32,
    pub(crate) payload: Vec<u8>,
}

/// Descriptor for one append-only bulk KV or indexer slice stored in the extent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct KvSliceSpec {
    pub(crate) tag: u32,
    pub(crate) layer: u32,
    /// Bytes per logical unit (token, block, or compressed indexer slot).
    pub(crate) unit_bytes: u64,
    /// Total logical units corresponding to `token_count`.
    pub(crate) units_total: u32,
}

impl KvSliceSpec {
    pub(crate) fn total_bytes(&self) -> Option<u64> {
        self.unit_bytes.checked_mul(u64::from(self.units_total))
    }

    pub(crate) fn prefix_bytes(&self, prefix_tokens: u32, total_tokens: u32) -> Option<u64> {
        if total_tokens == 0 || prefix_tokens > total_tokens {
            return None;
        }
        let num = u64::from(self.units_total).checked_mul(u64::from(prefix_tokens))?;
        if !num.is_multiple_of(u64::from(total_tokens)) {
            return None;
        }
        let units = num / u64::from(total_tokens);
        units.checked_mul(self.unit_bytes)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CheckpointEntry {
    pub(crate) token_pos: u32,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    pub(crate) sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct KvSliceEntry {
    pub(crate) spec: KvSliceSpec,
    pub(crate) offset: u64,
    pub(crate) total_bytes: u64,
}

/// Validated metadata loaded from an on-disk `.infcache` entry.
#[derive(Clone, Debug)]
pub(crate) struct DiskHeader {
    pub(crate) key: DiskPrefixKey,
    pub(crate) token_count: u32,
    pub(crate) bulk_offset: u64,
    pub(crate) bulk_bytes: u64,
    pub(crate) block_hashes: Vec<[u8; 32]>,
    pub(crate) checkpoints: Vec<CheckpointEntry>,
    pub(crate) slices: Vec<KvSliceEntry>,
    pub(crate) chunk_tags: Vec<[u8; 16]>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_header(
    key: DiskPrefixKey,
    token_count: u32,
    bulk_offset: u64,
    bulk_bytes: u64,
    block_hashes: &[[u8; 32]],
    checkpoints: &[CheckpointEntry],
    slices: &[KvSliceEntry],
    chunk_tags: &[[u8; 16]],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        FIXED_HEADER_BYTES
            + block_hashes.len() * 32
            + checkpoints.len() * 52
            + slices.len() * 36
            + chunk_tags.len() * 16,
    );
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&key.model_fingerprint);
    out.extend_from_slice(&key.arch_id.to_le_bytes());
    out.extend_from_slice(&key.kv_precision.to_le_bytes());
    out.extend_from_slice(&key.compute_profile.to_le_bytes());
    out.extend_from_slice(&token_count.to_le_bytes());
    out.extend_from_slice(&(block_hashes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(checkpoints.len() as u32).to_le_bytes());
    out.extend_from_slice(&(slices.len() as u32).to_le_bytes());
    out.extend_from_slice(&(chunk_tags.len() as u32).to_le_bytes());
    out.extend_from_slice(&(CHUNK_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&bulk_offset.to_le_bytes());
    out.extend_from_slice(&bulk_bytes.to_le_bytes());
    let digest_pos = out.len();
    out.extend_from_slice(&[0u8; 32]);
    for h in block_hashes {
        out.extend_from_slice(h);
    }
    for cp in checkpoints {
        out.extend_from_slice(&cp.token_pos.to_le_bytes());
        out.extend_from_slice(&cp.offset.to_le_bytes());
        out.extend_from_slice(&cp.len.to_le_bytes());
        out.extend_from_slice(&cp.sha256);
    }
    for s in slices {
        out.extend_from_slice(&s.spec.tag.to_le_bytes());
        out.extend_from_slice(&s.spec.layer.to_le_bytes());
        out.extend_from_slice(&s.spec.unit_bytes.to_le_bytes());
        out.extend_from_slice(&s.spec.units_total.to_le_bytes());
        out.extend_from_slice(&s.offset.to_le_bytes());
        out.extend_from_slice(&s.total_bytes.to_le_bytes());
    }
    for tag in chunk_tags {
        out.extend_from_slice(tag);
    }
    let mut sha = Sha256::new();
    sha.update(&out[..digest_pos]);
    sha.update(&out[digest_pos + 32..]);
    let digest = sha.finalize();
    out[digest_pos..digest_pos + 32].copy_from_slice(&digest);
    out
}

/// Strictly parses and validates an untrusted `.infcache` header. Returns `None`
/// on any malformed field, truncation, overflow, alignment error, or hash mismatch.
pub(crate) fn parse_and_validate_header(file: &mut File, file_len: u64) -> Option<DiskHeader> {
    if file_len < FIXED_HEADER_BYTES as u64 {
        return None;
    }
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut fixed = [0u8; FIXED_HEADER_BYTES];
    file.read_exact(&mut fixed).ok()?;
    if fixed[0..8] != MAGIC || rd_u32(&fixed, 8) != FORMAT_VERSION {
        return None;
    }
    let mut model_fingerprint = [0u8; 32];
    model_fingerprint.copy_from_slice(&fixed[12..44]);
    let key = DiskPrefixKey {
        model_fingerprint,
        arch_id: rd_u32(&fixed, 44),
        kv_precision: rd_u32(&fixed, 48),
        compute_profile: rd_u32(&fixed, 52),
    };
    let token_count = rd_u32(&fixed, 56);
    let block_count = rd_u32(&fixed, 60) as usize;
    let checkpoint_count = rd_u32(&fixed, 64) as usize;
    let slice_count = rd_u32(&fixed, 68) as usize;
    let chunk_count = rd_u32(&fixed, 72) as usize;
    let chunk_size = rd_u32(&fixed, 76) as usize;
    let bulk_offset = rd_u64(&fixed, 80);
    let bulk_bytes = rd_u64(&fixed, 88);
    let mut stored_digest = [0u8; 32];
    stored_digest.copy_from_slice(&fixed[96..128]);

    if chunk_size != CHUNK_SIZE
        || token_count == 0
        || !(token_count as usize).is_multiple_of(BLOCK_TOKENS)
        || block_count != (token_count as usize) / BLOCK_TOKENS
        || block_count > MAX_BLOCKS
        || checkpoint_count == 0
        || checkpoint_count > MAX_CHECKPOINTS
        || slice_count > MAX_SLICES
        || chunk_count > MAX_CHUNKS
        || !bulk_offset.is_multiple_of(EXTENT_ALIGN)
    {
        return None;
    }
    let expected_chunks = if bulk_bytes == 0 {
        0
    } else {
        bulk_bytes.div_ceil(CHUNK_SIZE as u64) as usize
    };
    let expected_end = bulk_offset.checked_add(bulk_bytes)?;
    if chunk_count != expected_chunks || expected_end != file_len {
        return None;
    }
    let var_bytes = block_count
        .checked_mul(32)?
        .checked_add(checkpoint_count.checked_mul(52)?)?
        .checked_add(slice_count.checked_mul(36)?)?
        .checked_add(chunk_count.checked_mul(16)?)?;
    let header_end = (FIXED_HEADER_BYTES as u64).checked_add(var_bytes as u64)?;
    if header_end > bulk_offset || var_bytes > 64 * 1024 * 1024 {
        return None;
    }

    let mut var = vec![0u8; var_bytes];
    file.read_exact(&mut var).ok()?;
    let mut sha = Sha256::new();
    sha.update(&fixed[..96]);
    sha.update(&var);
    if sha.finalize() != stored_digest {
        return None;
    }

    let mut pos = 0usize;
    let mut block_hashes = Vec::with_capacity(block_count);
    for _ in 0..block_count {
        let mut h = [0u8; 32];
        h.copy_from_slice(&var[pos..pos + 32]);
        block_hashes.push(h);
        pos += 32;
    }
    let mut checkpoints = Vec::with_capacity(checkpoint_count);
    for _ in 0..checkpoint_count {
        let token_pos = rd_u32(&var, pos);
        let offset = rd_u64(&var, pos + 4);
        let len = rd_u64(&var, pos + 12);
        let mut h = [0u8; 32];
        h.copy_from_slice(&var[pos + 20..pos + 52]);
        pos += 52;
        if token_pos == 0
            || token_pos > token_count
            || !(token_pos as usize).is_multiple_of(BLOCK_TOKENS)
            || len > MAX_CHECKPOINT_BYTES
            || offset < header_end
            || offset.checked_add(len)? > bulk_offset
        {
            return None;
        }
        checkpoints.push(CheckpointEntry {
            token_pos,
            offset,
            len,
            sha256: h,
        });
    }
    let mut slices = Vec::with_capacity(slice_count);
    let mut expected_slice_off = bulk_offset;
    for _ in 0..slice_count {
        let spec = KvSliceSpec {
            tag: rd_u32(&var, pos),
            layer: rd_u32(&var, pos + 4),
            unit_bytes: rd_u64(&var, pos + 8),
            units_total: rd_u32(&var, pos + 16),
        };
        let offset = rd_u64(&var, pos + 20);
        let total_bytes = rd_u64(&var, pos + 28);
        pos += 36;
        if spec.total_bytes()? != total_bytes || offset != expected_slice_off {
            return None;
        }
        expected_slice_off = expected_slice_off.checked_add(total_bytes)?;
        slices.push(KvSliceEntry {
            spec,
            offset,
            total_bytes,
        });
    }
    if expected_slice_off != expected_end {
        return None;
    }
    let mut chunk_tags = Vec::with_capacity(chunk_count);
    for _ in 0..chunk_count {
        let mut t = [0u8; 16];
        t.copy_from_slice(&var[pos..pos + 16]);
        chunk_tags.push(t);
        pos += 16;
    }
    Some(DiskHeader {
        key,
        token_count,
        bulk_offset,
        bulk_bytes,
        block_hashes,
        checkpoints,
        slices,
        chunk_tags,
    })
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}
