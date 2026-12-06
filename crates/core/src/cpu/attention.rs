//! Grouped-query attention over an explicit causal slice of the KV cache.

use super::{dot, softmax};
use crate::{Error, Result};

use crate::ops::Heads;

impl Heads {
    /// Compute attention over `first..first + scores.len()` in sequence order.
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
            self.attend_head(cache, first, head, query, scores, out);
        }
    }

    /// One independent head, retaining the serial dot and value reduction order.
    #[inline(always)]
    pub(crate) fn attend_head(
        self,
        cache: &KvCache,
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
        let start = first * stride + (head / group) * width;
        for (time, score) in scores.iter_mut().enumerate() {
            let offset = start + time * stride;
            *score = dot(query, &cache.keys[offset..offset + width]) * scale;
        }
        softmax(scores);
        out.fill(0.0);
        for (time, &prob) in scores.iter().enumerate() {
            let offset = start + time * stride;
            for (out, &value) in out.iter_mut().zip(&cache.values[offset..offset + width]) {
                *out += prob * value;
            }
        }
    }
}

pub(crate) struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl KvCache {
    pub(crate) fn new(context: usize, heads: Heads) -> Result<Self> {
        let len = context * heads.kv_width();
        Ok(Self {
            keys: zeroed(len)?,
            values: zeroed(len)?,
        })
    }

    pub(crate) fn store(&mut self, position: usize, key: &[f32], value: &[f32]) {
        let offset = position * key.len();
        self.keys[offset..offset + key.len()].copy_from_slice(key);
        self.values[offset..offset + value.len()].copy_from_slice(value);
    }

    pub(crate) fn capacity(&self, stride: usize) -> usize {
        self.keys.len() / stride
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
}
