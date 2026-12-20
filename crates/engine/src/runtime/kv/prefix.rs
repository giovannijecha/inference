//! Chained 128-bit block hashing and observability stats for the Radix prefix cache.

use super::BLOCK_TOKENS;

/// Seed constant for the root (empty prefix) hash.
pub const ROOT_HASH: u128 = 0x9e37_79b9_7f4a_7c15_6c62_272e_07bb_0142;

/// Deterministic chained 128-bit content hash `H(parent_hash, block[0..16])`.
/// Uses two independent SplitMix64 avalanche lanes with cross-lane rotation
/// mixing so identical token prefixes always map to the same key across OSes.
pub fn chain_block_hash(parent: u128, tokens: &[u32; BLOCK_TOKENS]) -> u128 {
    let mut lo = (parent as u64) ^ 0xa076_1d64_78bd_642f;
    let mut hi = ((parent >> 64) as u64) ^ 0xe703_7ed1_a0b4_28db;
    for chunk in tokens.chunks_exact(2) {
        let w = (u64::from(chunk[0])) | (u64::from(chunk[1]) << 32);
        lo = mix64(lo ^ w);
        hi = mix64(hi.rotate_left(19) ^ w.wrapping_mul(0x94d0_49bb_1331_11eb));
        lo ^= hi.rotate_right(27);
        hi = hi.wrapping_add(lo);
    }
    lo = mix64(lo ^ 0x2545_f491_4f6c_dd1d);
    hi = mix64(hi ^ 0xbf58_476d_1ce4_e5b9);
    (u128::from(hi) << 64) | u128::from(lo)
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Live prefix-cache and KV-block pool telemetry exposed in `/health`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrefixCacheStats {
    pub total_blocks: usize,
    pub active_blocks: usize,
    pub cached_unreferenced_blocks: usize,
    pub free_blocks: usize,
    pub probe_requests: u64,
    pub probe_hit_requests: u64,
    pub cached_tokens_served: u64,
    pub total_prompt_tokens: u64,
    pub evictions: u64,
}

impl PrefixCacheStats {
    pub fn hit_rate(&self) -> f64 {
        if self.total_prompt_tokens == 0 {
            0.0
        } else {
            self.cached_tokens_served as f64 / self.total_prompt_tokens as f64
        }
    }

    pub fn kv_utilization(&self) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            self.active_blocks as f64 / self.total_blocks as f64
        }
    }
}
