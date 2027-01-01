//! O(1) prompt-lookup / rolling n-gram drafter over recent prompt and generated
//! tokens (`n = 4`, then `n = 3`, then `n = 2`) at zero GPU cost.

#![cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]

use std::collections::HashMap;

/// Maximum rolling history indexed by `NgramDrafter` (`65,536` tokens = `256 KiB`).
const MAX_INDEX_TOKENS: usize = 65_536;
const MAX_HASH_ENTRIES: usize = 65_536;

/// O(1) prompt-lookup / n-gram drafter over recent prompt and generated tokens.
#[derive(Clone, Debug, Default)]
pub(crate) struct NgramDrafter {
    history: Vec<u32>,
    idx4: HashMap<u64, u32>,
    idx3: HashMap<u64, u32>,
    idx2: HashMap<u64, u32>,
}

impl NgramDrafter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn clear(&mut self) {
        self.history.clear();
        self.idx4.clear();
        self.idx3.clear();
        self.idx2.clear();
    }

    /// Indexes a slice of committed tokens (prompt tail or newly emitted tokens).
    /// Bounds resident memory to the most recent `MAX_INDEX_TOKENS` tokens.
    pub(crate) fn observe(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let slice = if tokens.len() > MAX_INDEX_TOKENS {
            self.clear();
            &tokens[tokens.len() - MAX_INDEX_TOKENS..]
        } else {
            if self.history.len() + tokens.len() > MAX_INDEX_TOKENS {
                let keep = MAX_INDEX_TOKENS / 2;
                let tail: Vec<u32> = self
                    .history
                    .iter()
                    .rev()
                    .take(keep.saturating_sub(tokens.len()))
                    .copied()
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                self.clear();
                self.observe(&tail);
            }
            tokens
        };
        for &tok in slice {
            let pos = self.history.len();
            self.history.push(tok);
            if pos >= 2 {
                let k2 = hash2(self.history[pos - 2], self.history[pos - 1]);
                if self.idx2.len() < MAX_HASH_ENTRIES {
                    self.idx2.insert(k2, pos as u32);
                } else if let Some(slot) = self.idx2.get_mut(&k2) {
                    *slot = pos as u32;
                }
            }
            if pos >= 3 {
                let k3 = hash3(
                    self.history[pos - 3],
                    self.history[pos - 2],
                    self.history[pos - 1],
                );
                if self.idx3.len() < MAX_HASH_ENTRIES {
                    self.idx3.insert(k3, pos as u32);
                } else if let Some(slot) = self.idx3.get_mut(&k3) {
                    *slot = pos as u32;
                }
            }
            if pos >= 4 {
                let k4 = hash4(
                    self.history[pos - 4],
                    self.history[pos - 3],
                    self.history[pos - 2],
                    self.history[pos - 1],
                );
                if self.idx4.len() < MAX_HASH_ENTRIES {
                    self.idx4.insert(k4, pos as u32);
                } else if let Some(slot) = self.idx4.get_mut(&k4) {
                    *slot = pos as u32;
                }
            }
        }
    }

    /// Proposes up to `max_k` continuation tokens matching the longest suffix
    /// (`n = 4`, then `n = 3` if `min_n <= 3`, then `n = 2` if `min_n <= 2`).
    /// Never proposes a token matching `is_stop`.
    pub(crate) fn propose_min_n(
        &self,
        max_k: usize,
        min_n: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Vec<u32> {
        let len = self.history.len();
        if max_k == 0 || len < min_n.max(2) {
            return Vec::new();
        }
        let mut match_pos: Option<usize> = None;
        if len >= 4 {
            let k4 = hash4(
                self.history[len - 4],
                self.history[len - 3],
                self.history[len - 2],
                self.history[len - 1],
            );
            if let Some(&pos) = self.idx4.get(&k4) {
                let p = pos as usize;
                if p >= 4 && p < len && self.history[p - 4..p] == self.history[len - 4..len] {
                    match_pos = Some(p);
                }
            }
        }
        if match_pos.is_none() && min_n <= 3 && len >= 3 {
            let k3 = hash3(
                self.history[len - 3],
                self.history[len - 2],
                self.history[len - 1],
            );
            if let Some(&pos) = self.idx3.get(&k3) {
                let p = pos as usize;
                if p >= 3 && p < len && self.history[p - 3..p] == self.history[len - 3..len] {
                    match_pos = Some(p);
                }
            }
        }
        if match_pos.is_none() && min_n <= 2 && len >= 2 {
            let k2 = hash2(self.history[len - 2], self.history[len - 1]);
            if let Some(&pos) = self.idx2.get(&k2) {
                let p = pos as usize;
                if p >= 2 && p < len && self.history[p - 2..p] == self.history[len - 2..len] {
                    match_pos = Some(p);
                }
            }
        }
        let Some(start) = match_pos else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(max_k);
        for &tok in self.history[start..].iter().take(max_k) {
            if is_stop(tok) {
                break;
            }
            out.push(tok);
        }
        out
    }

    pub(crate) fn propose(
        &self,
        max_k: usize,
        allow_bigram: bool,
        is_stop: impl Fn(u32) -> bool,
    ) -> Vec<u32> {
        self.propose_min_n(max_k, if allow_bigram { 2 } else { 3 }, is_stop)
    }
}

#[inline]
const fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
const fn hash2(a: u32, b: u32) -> u64 {
    mix(((a as u64) << 32) | (b as u64))
}

#[inline]
const fn hash3(a: u32, b: u32, c: u32) -> u64 {
    mix(hash2(a, b) ^ (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
const fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
    mix(hash3(a, b, c) ^ (d as u64).wrapping_mul(0xa076_1d64_78bd_642f))
}
