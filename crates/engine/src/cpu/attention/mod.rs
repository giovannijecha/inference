//! Grouped-query attention over an explicit causal slice of the KV cache.

use super::{CpuKernel, dot, softmax};
use crate::{Error, Result};

use crate::ops::Heads;

#[cfg(target_arch = "x86_64")]
mod packed;
pub(crate) mod sparse_indexer;

#[cfg(test)]
std::thread_local! {
    static PAIR_PROBE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn set_pair_probe(enabled: bool) {
    PAIR_PROBE.with(|probe| probe.set(enabled));
}

#[cfg(test)]
pub(crate) fn pair_probe() -> bool {
    PAIR_PROBE.with(std::cell::Cell::get)
}

/// When the current tile would evict keys needed by its first query, read
/// its normalized K/V directly from the projection buffers until commit.
#[derive(Clone, Copy)]
pub(super) struct Tail<'a> {
    pub(super) start: usize,
    pub(super) keys: &'a [f32],
    pub(super) values: &'a [f32],
}

#[derive(Clone, Copy)]
pub(super) struct History<'a> {
    pub(super) cache: &'a KvCache,
    pub(super) tail: Option<Tail<'a>>,
}

impl Heads {
    /// Compute attention over `first..first + scores.len()` in sequence order.
    #[cfg(test)]
    pub(crate) fn attend(
        self,
        cache: &KvCache,
        first: usize,
        queries: &[f32],
        scores: &mut [f32],
        dst: &mut [f32],
    ) {
        let width = self.width;
        for (head, (query, out)) in queries
            .chunks_exact(width)
            .zip(dst.chunks_exact_mut(width))
            .enumerate()
        {
            self.attend_head(
                History { cache, tail: None },
                first,
                head,
                query,
                scores,
                out,
            );
        }
    }

    /// One independent head, retaining the serial dot and value reduction order.
    #[inline(always)]
    pub(super) fn attend_head(
        self,
        history: History<'_>,
        first: usize,
        head: usize,
        query: &[f32],
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let width = self.width;
        let stride = self.kv_width();
        let scale = (width as f32).sqrt().recip();
        let group = self.query / self.kv;
        let cache = history.cache;
        let capacity = cache.capacity(stride);
        debug_assert!(scores.len() <= capacity);
        let lane = (head / group) * width;
        let past = history.tail.map_or(scores.len(), |t| {
            t.start.saturating_sub(first).min(scores.len())
        });
        cache.scores(first, stride, lane, query, scale, &mut scores[..past]);
        let offset = history
            .tail
            .map_or(0, |t| first.saturating_sub(t.start) * stride);
        if let Some(tail) = history.tail {
            for (score, row) in scores[past..]
                .iter_mut()
                .zip(tail.keys[offset..].chunks_exact(stride))
            {
                *score = dot(query, &row[lane..lane + width]) * scale;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if cache.fast_math {
            // SAFETY: fast_math is set only when CpuKernel::AvxVnni (AVX2 + FMA) is available.
            unsafe { super::math::simd_ops::softmax_avx2(scores) };
        } else {
            softmax(scores);
        }
        #[cfg(not(target_arch = "x86_64"))]
        softmax(scores);
        out.fill(0.0);
        #[cfg(target_arch = "x86_64")]
        if cache.packed_keys && width.is_multiple_of(32) && scores.len() >= 32 {
            // SAFETY: packed_keys requires AVX2 and the cache and optional
            // staged slice together cover every requested absolute position.
            unsafe { packed::values(history, first, stride, lane, scores, past, out) };
            return;
        }
        let mut slot = first % capacity;
        for &prob in &scores[..past] {
            let offset = slot * stride + lane;
            weighted_values(out, prob, &cache.values[offset..offset + width]);
            slot += 1;
            if slot == capacity {
                slot = 0;
            }
        }
        if let Some(tail) = history.tail {
            for (&prob, row) in scores[past..]
                .iter()
                .zip(tail.values[offset..].chunks_exact(stride))
            {
                weighted_values(out, prob, &row[lane..lane + width]);
            }
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    pub(super) fn attend_pair(
        self,
        history: History<'_>,
        first: usize,
        head: usize,
        queries: [&[f32]; 2],
        scores: [&mut [f32]; 2],
        outputs: [&mut [f32]; 2],
    ) {
        let [left, right] = queries;
        let [scores_left, scores_right] = scores;
        let [out_left, out_right] = outputs;
        debug_assert_eq!(left.len(), self.width);
        debug_assert_eq!(right.len(), self.width);
        debug_assert_eq!(scores_left.len(), scores_right.len());
        let stride = self.kv_width();
        let group = self.query / self.kv;
        let lane = (head / group) * self.width;
        debug_assert_eq!((head + 1) / group, head / group);
        let len = scores_left.len();
        let past = history
            .tail
            .map_or(len, |t| t.start.saturating_sub(first).min(len));
        let scale = (self.width as f32).sqrt().recip();
        if history.cache.packed_keys && self.width.is_multiple_of(32) && len >= 32 {
            unsafe {
                packed::scores_pair(
                    &history.cache.keys,
                    first % history.cache.capacity(stride),
                    stride,
                    lane,
                    [left, right],
                    scale,
                    [&mut scores_left[..past], &mut scores_right[..past]],
                )
            };
            if let Some(tail) = history.tail {
                let offset = first.saturating_sub(tail.start) * stride;
                for ((a, b), row) in scores_left[past..]
                    .iter_mut()
                    .zip(&mut scores_right[past..])
                    .zip(tail.keys[offset..].chunks_exact(stride))
                {
                    *a = dot(left, &row[lane..lane + self.width]) * scale;
                    *b = dot(right, &row[lane..lane + self.width]) * scale;
                }
            }
            softmax(scores_left);
            softmax(scores_right);
            out_left.fill(0.0);
            out_right.fill(0.0);
            unsafe {
                packed::values_pair(
                    history,
                    first,
                    stride,
                    lane,
                    [scores_left, scores_right],
                    past,
                    [out_left, out_right],
                )
            };
        } else {
            self.attend_head(history, first, head, left, scores_left, out_left);
            self.attend_head(history, first, head + 1, right, scores_right, out_right);
        }
    }
}

#[inline]
fn weighted_values(out: &mut [f32], probability: f32, values: &[f32]) {
    for (out, &value) in out.iter_mut().zip(values) {
        *out += probability * value;
    }
}

pub(super) fn gate(out: &mut [f32], value: f32) {
    let scale = (1.0 + (-value).exp()).recip();
    for x in out {
        *x *= scale;
    }
}

#[cfg_attr(test, derive(Clone))]
pub(crate) struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    #[cfg(target_arch = "x86_64")]
    packed_keys: bool,
    #[cfg(target_arch = "x86_64")]
    fast_math: bool,
}

impl KvCache {
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) fn pair_ready(&self) -> bool {
        self.packed_keys
    }

    #[cfg(test)]
    pub(crate) fn new(context: usize, heads: Heads) -> Result<Self> {
        Self::for_kernel(context, heads, CpuKernel::Scalar)
    }

    pub(super) fn for_kernel(context: usize, heads: Heads, kernel: CpuKernel) -> Result<Self> {
        let len = context
            .checked_mul(heads.kv_width())
            .filter(|&len| len > 0)
            .ok_or_else(|| Error::invalid("invalid KV cache capacity"))?;
        #[cfg(not(target_arch = "x86_64"))]
        let _ = kernel;
        Ok(Self {
            keys: zeroed(len)?,
            values: zeroed(len)?,
            #[cfg(target_arch = "x86_64")]
            packed_keys: matches!(kernel, CpuKernel::Avx2Packed | CpuKernel::AvxVnni)
                && kernel.is_available()
                && context.is_multiple_of(8),
            #[cfg(target_arch = "x86_64")]
            fast_math: kernel == CpuKernel::AvxVnni && kernel.is_available(),
        })
    }

    pub(crate) fn store(&mut self, position: usize, key: &[f32], value: &[f32]) {
        debug_assert_eq!(key.len(), value.len());
        let slot = position % self.capacity(key.len());
        let offset = slot * key.len();
        self.values[offset..offset + value.len()].copy_from_slice(value);
        #[cfg(target_arch = "x86_64")]
        if self.packed_keys {
            let begin = (slot / 8) * (8 * key.len());
            for (column, &value) in self.keys[begin..begin + 8 * key.len()]
                .chunks_exact_mut(8)
                .zip(key)
            {
                column[slot % 8] = value;
            }
            return;
        }
        self.keys[offset..offset + key.len()].copy_from_slice(key);
    }

    pub(crate) fn capacity(&self, stride: usize) -> usize {
        self.keys.len() / stride
    }

    fn scores(
        &self,
        first: usize,
        stride: usize,
        head: usize,
        query: &[f32],
        scale: f32,
        scores: &mut [f32],
    ) {
        let mut slot = first % self.capacity(stride);
        #[cfg(target_arch = "x86_64")]
        if self.packed_keys {
            // SAFETY: this layout is constructed only for the detected AVX2
            // kernel and a whole number of eight-position groups.
            unsafe { packed::scores(&self.keys, slot, stride, head, query, scale, scores) };
            return;
        }
        let capacity = self.capacity(stride);
        for score in scores {
            let offset = slot * stride + head;
            *score = dot(query, &self.keys[offset..offset + query.len()]) * scale;
            slot += 1;
            if slot == capacity {
                slot = 0;
            }
        }
    }
}

fn zeroed(len: usize) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| Error::invalid("could not allocate the KV cache"))?;
    values.resize(len, 0.0);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_keys_match_scalar_at_partial_groups_and_after_multiple_wraps() {
        if !CpuKernel::Avx2Packed.is_available() {
            return;
        }
        for width in [13, 64] {
            packed_head_wraps(width);
        }
    }

    fn packed_head_wraps(width: usize) {
        let heads = Heads {
            query: 4,
            kv: 2,
            width,
        };
        let mut scalar = KvCache::new(72, heads).unwrap();
        let mut packed = KvCache::for_kernel(72, heads, CpuKernel::Avx2Packed).unwrap();
        let mut seed = 0x58ab0fd2_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) / i32::MAX as f32
        };
        let width = heads.kv_width();
        for position in 0..157_usize {
            let key: Vec<_> = (0..width).map(|_| next()).collect();
            let value: Vec<_> = (0..width).map(|_| next()).collect();
            let query: Vec<_> = (0..heads.query_width()).map(|_| next()).collect();
            scalar.store(position, &key, &value);
            packed.store(position, &key, &value);
            for window in [1, 7, 8, 9, 17, 24, 31, 32, 33, 65, 72] {
                let len = (position + 1).min(window);
                let first = position + 1 - len;
                let output = |cache: &KvCache| {
                    let mut scores = vec![0.0; len];
                    let mut out = vec![0.0; query.len()];
                    heads.attend(cache, first, &query, &mut scores, &mut out);
                    out.into_iter()
                        .chain(scores)
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    output(&scalar),
                    output(&packed),
                    "position {position}, window {window}"
                );
            }
        }
    }

    #[test]
    fn attention_slice_excludes_older_tokens_for_each_query_group() {
        let heads = Heads {
            query: 4,
            kv: 2,
            width: 1,
        };
        let mut cache = KvCache::new(4, heads).unwrap();
        cache.store(0, &[0.0, 0.0], &[88.0, -88.0]);
        cache.store(1, &[0.0, 0.0], &[2.0, 4.0]);
        cache.store(2, &[0.0, 0.0], &[4.0, 8.0]);
        cache.store(3, &[0.0, 0.0], &[-88.0, 88.0]);
        let mut dst = [0.0; 4];
        heads.attend(&cache, 1, &[0.0; 4], &mut [0.0; 2], &mut dst);
        assert_eq!(dst, [3.0, 3.0, 6.0, 6.0]);
    }

    #[test]
    fn wrapped_window_preserves_absolute_causal_order_and_grouped_query_bits() {
        let heads = Heads {
            query: 4,
            kv: 2,
            width: 1,
        };
        let mut full = KvCache::new(12, heads).unwrap();
        let mut ring = KvCache::new(3, heads).unwrap();
        for position in 0..10 {
            let key = [position as f32 * 0.125, position as f32 * -0.25];
            let value = [position as f32 * 0.5, position as f32 * -0.75];
            full.store(position, &key, &value);
            ring.store(position, &key, &value);
            let first = (position + 1).saturating_sub(3);
            let mut expected = [0.0; 4];
            let mut actual = [0.0; 4];
            let query = [0.25, 0.25, -0.5, -0.5];
            heads.attend(
                &full,
                first,
                &query,
                &mut [0.0; 3][..position + 1 - first],
                &mut expected,
            );
            heads.attend(
                &ring,
                first,
                &query,
                &mut [0.0; 3][..position + 1 - first],
                &mut actual,
            );
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
        }
    }
}
