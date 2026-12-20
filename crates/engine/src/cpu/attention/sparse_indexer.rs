//! Generic block-compressed sparse attention indexer, Q4_0 KV reference
//! quantizer, and selected-row causal gated GQA oracle on CPU.

#![allow(dead_code)] // Optional device operation.

use crate::{
    Error, Result,
    cpu::math::{dot, half, rms_norm_in_place, rotary_pair, softmax},
    ops::Heads,
};

/// Convert an `f32` to IEEE-754 binary16 (round-to-nearest-even).
pub(crate) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let mant = (frac | 0x80_0000) >> (shift + 13);
        return sign | (mant as u16);
    }
    let half_exp = ((unbiased + 15) as u16) << 10;
    let round_bit = 0x1000_u32;
    let rounded = frac + round_bit + ((frac >> 13) & 1) - 1;
    if rounded >= 0x80_0000 {
        sign | (half_exp + 0x0400)
    } else {
        sign | half_exp | ((rounded >> 13) as u16)
    }
}

/// Quantize one 32-element block into GGML-compatible Q4_0 (`16` packed nibble bytes + `f16` scale).
pub(crate) fn quantize_q4_0_group(src: &[f32; 32], dst_q: &mut [u8; 16]) -> u16 {
    let mut max_val = 0.0_f32;
    let mut max_abs = 0.0_f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs || (a == max_abs && v > max_val) {
            max_abs = a;
            max_val = v;
        }
    }
    let d = max_val / -8.0_f32;
    let id = if d != 0.0_f32 { 1.0_f32 / d } else { 0.0_f32 };
    for j in 0..16 {
        let lo = (src[j] * id + 8.5_f32).clamp(0.0, 15.0) as u8;
        let hi = (src[j + 16] * id + 8.5_f32).clamp(0.0, 15.0) as u8;
        dst_q[j] = (lo & 0x0f) | ((hi & 0x0f) << 4);
    }
    f32_to_f16(d)
}

/// Dequantize one 32-element Q4_0 block back to `f32`.
pub(crate) fn dequantize_q4_0_group(src_q: &[u8; 16], scale_bits: u16, dst: &mut [f32; 32]) {
    let d = half(scale_bits);
    for j in 0..16 {
        let byte = src_q[j];
        dst[j] = ((byte & 0x0f) as i32 - 8) as f32 * d;
        dst[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
    }
}

/// Configuration for a block-compressed sparse attention indexer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SparseIndexConfig {
    pub(crate) num_q_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rotary_dim: usize,
    pub(crate) compress_ratio: usize,
    pub(crate) top_k_tokens: usize,
}

impl SparseIndexConfig {
    pub(crate) fn validate(self) -> Result<()> {
        if self.num_q_heads == 0
            || self.head_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
            || self.compress_ratio == 0
            || self.top_k_tokens == 0
            || !self.top_k_tokens.is_multiple_of(self.compress_ratio)
        {
            return Err(Error::invalid("invalid sparse indexer configuration"));
        }
        Ok(())
    }

    pub(crate) const fn top_blocks(self) -> usize {
        self.top_k_tokens / self.compress_ratio
    }
}

/// Apply split-half partial RoPE to the first `rotary_dim` elements of `vec`.
fn apply_partial_rope(vec: &mut [f32], freqs: &[f32], pos: usize, rotary_dim: usize) {
    let half_rot = rotary_dim / 2;
    debug_assert!(freqs.len() >= half_rot);
    for d in 0..half_rot {
        let angle = (pos as f64 * freqs[d] as f64) as f32;
        let (s, c) = rotary_pair(angle);
        let a = vec[d];
        let b = vec[d + half_rot];
        vec[d] = a * c - b * s;
        vec[d + half_rot] = b * c + a * s;
    }
}

/// Snapshot of a `CpuSparseIndexerState` tail for speculative rollback.
#[derive(Clone, Debug)]
pub(crate) struct CpuSparseIndexerSnapshot {
    pub(crate) len: usize,
    pub(crate) tail_k: Vec<f32>,
}

/// Per-layer CPU state for block-compressed sparse attention indexing.
#[derive(Clone, Debug)]
pub(crate) struct CpuSparseIndexerState {
    config: SparseIndexConfig,
    /// Compressed keys `[num_complete_blocks, head_dim]`.
    pub(crate) comp_k: Vec<f32>,
    /// Uncompressed trailing raw keys `[compress_ratio, head_dim]` (only first `len % compress_ratio` active).
    tail_k: Vec<f32>,
    len: usize,
}

impl CpuSparseIndexerState {
    pub(crate) fn new(config: SparseIndexConfig, max_tokens: usize) -> Result<Self> {
        config.validate()?;
        let max_blocks = max_tokens / config.compress_ratio;
        let mut comp_k = Vec::new();
        comp_k
            .try_reserve_exact(max_blocks * config.head_dim)
            .map_err(|_| Error::invalid("could not allocate sparse indexer key cache"))?;
        Ok(Self {
            config,
            comp_k,
            tail_k: vec![0.0_f32; config.compress_ratio * config.head_dim],
            len: 0,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn compress_ratio(&self) -> usize {
        self.config.compress_ratio
    }

    pub(crate) fn config(&self) -> SparseIndexConfig {
        self.config
    }

    pub(crate) fn reset(&mut self) {
        self.comp_k.clear();
        self.tail_k.fill(0.0);
        self.len = 0;
    }

    pub(crate) fn snapshot(&self) -> CpuSparseIndexerSnapshot {
        CpuSparseIndexerSnapshot {
            len: self.len,
            tail_k: self.tail_k.clone(),
        }
    }

    pub(crate) fn restore(&mut self, snap: &CpuSparseIndexerSnapshot) -> Result<()> {
        if snap.tail_k.len() != self.tail_k.len() {
            return Err(Error::invalid("sparse indexer snapshot mismatch"));
        }
        self.len = snap.len;
        let complete = snap.len / self.config.compress_ratio;
        self.comp_k.truncate(complete * self.config.head_dim);
        self.tail_k.copy_from_slice(&snap.tail_k);
        Ok(())
    }

    /// Appends `count` raw projected indexer keys `[count, head_dim]` starting at `self.len`.
    /// Each completed `compress_ratio`-token group is mean-pooled, RMS-normalized,
    /// and partial-RoPE rotated at its group start position `block_idx * compress_ratio`.
    pub(crate) fn append_keys(
        &mut self,
        raw_k: &[f32],
        k_norm: &[f32],
        freqs: &[f32],
        count: usize,
        eps: f32,
    ) -> Result<()> {
        let d = self.config.head_dim;
        let cr = self.config.compress_ratio;
        if raw_k.len() < count * d || k_norm.len() != d {
            return Err(Error::invalid("sparse indexer key dimension mismatch"));
        }
        let inv_cr = 1.0_f32 / cr as f32;
        let mut block_vec = vec![0.0_f32; d];
        for t in 0..count {
            let slot = self.len % cr;
            self.tail_k[slot * d..(slot + 1) * d].copy_from_slice(&raw_k[t * d..(t + 1) * d]);
            self.len += 1;
            if self.len.is_multiple_of(cr) {
                let block_idx = self.len / cr - 1;
                block_vec.fill(0.0);
                for s in 0..cr {
                    let row = &self.tail_k[s * d..(s + 1) * d];
                    for (acc, &v) in block_vec.iter_mut().zip(row) {
                        *acc += v;
                    }
                }
                for v in &mut block_vec {
                    *v *= inv_cr;
                }
                rms_norm_in_place(&mut block_vec, k_norm, eps);
                apply_partial_rope(
                    &mut block_vec,
                    freqs,
                    block_idx * cr,
                    self.config.rotary_dim,
                );
                self.comp_k.extend_from_slice(&block_vec);
            }
        }
        Ok(())
    }

    /// Scores all complete causal blocks `0..((q_pos + 1) / compress_ratio)` for query `q_raw`
    /// (`[num_q_heads * head_dim]`) at token position `q_pos`, returning selected block indices
    /// in ascending order (exact tie-break: smaller block index wins).
    pub(crate) fn select_blocks(
        &self,
        q_raw: &[f32],
        q_norm: &[f32],
        freqs: &[f32],
        q_pos: usize,
        eps: f32,
    ) -> Result<Vec<u32>> {
        let d = self.config.head_dim;
        let hq = self.config.num_q_heads;
        let cr = self.config.compress_ratio;
        if q_raw.len() < hq * d || q_norm.len() != d {
            return Err(Error::invalid("sparse indexer query dimension mismatch"));
        }
        let complete_blocks = (q_pos + 1) / cr;
        if complete_blocks * d > self.comp_k.len() {
            return Err(Error::invalid(
                "sparse indexer cache shorter than query pos",
            ));
        }
        let top_blocks = self.config.top_blocks();
        if complete_blocks <= top_blocks {
            return Ok((0..complete_blocks as u32).collect());
        }

        let mut q_prepped = vec![0.0_f32; hq * d];
        for h in 0..hq {
            let dst = &mut q_prepped[h * d..(h + 1) * d];
            dst.copy_from_slice(&q_raw[h * d..(h + 1) * d]);
            rms_norm_in_place(dst, q_norm, eps);
            apply_partial_rope(dst, freqs, q_pos, self.config.rotary_dim);
        }

        let inv_sqrt_d = 1.0_f32 / (d as f32).sqrt();
        let mut scored: Vec<(f32, u32)> = (0..complete_blocks)
            .map(|g| {
                let k = &self.comp_k[g * d..(g + 1) * d];
                let mut sum = 0.0_f32;
                for h in 0..hq {
                    let qh = &q_prepped[h * d..(h + 1) * d];
                    sum += dot(qh, k).max(0.0_f32);
                }
                (sum * inv_sqrt_d, g as u32)
            })
            .collect();

        // Higher score first; smaller block index breaks ties deterministically.
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut selected: Vec<u32> = scored
            .into_iter()
            .take(top_blocks)
            .map(|(_, g)| g)
            .collect();
        selected.sort_unstable();
        Ok(selected)
    }
}

/// Selected-row causal gated GQA reference on CPU for one query token at `q_pos`.
/// Attends over all tokens in `selected_blocks` (`[g*cr .. g*cr + cr)`) plus the
/// causal trailing tokens `[(complete_blocks * cr) ..= q_pos]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_selected_gated(
    heads: Heads,
    q: &[f32],
    gate: Option<&[f32]>,
    keys: &[f32],
    values: &[f32],
    q_pos: usize,
    compress_ratio: usize,
    selected_blocks: &[u32],
    out: &mut [f32],
) {
    let hd = heads.width;
    let kv_stride = heads.kv_width();
    let group = heads.query / heads.kv;
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let complete_blocks = (q_pos + 1) / compress_ratio;
    let tail_start = complete_blocks * compress_ratio;

    let mut positions = Vec::with_capacity(selected_blocks.len() * compress_ratio + compress_ratio);
    for &g in selected_blocks {
        let base = g as usize * compress_ratio;
        for off in 0..compress_ratio {
            positions.push(base + off);
        }
    }
    for p in tail_start..=q_pos {
        positions.push(p);
    }

    let mut scores = vec![0.0_f32; positions.len()];
    for h in 0..heads.query {
        let qh = &q[h * hd..(h + 1) * hd];
        let kv_lane = (h / group) * hd;
        for (slot, &pos) in positions.iter().enumerate() {
            let kh = &keys[pos * kv_stride + kv_lane..pos * kv_stride + kv_lane + hd];
            scores[slot] = dot(qh, kh) * scale;
        }
        softmax(&mut scores);
        let oh = &mut out[h * hd..(h + 1) * hd];
        oh.fill(0.0);
        for (&prob, &pos) in scores.iter().zip(&positions) {
            let vh = &values[pos * kv_stride + kv_lane..pos * kv_stride + kv_lane + hd];
            for (dst, &vv) in oh.iter_mut().zip(vh) {
                *dst += prob * vv;
            }
        }
        if let Some(g) = gate {
            let gh = &g[h * hd..(h + 1) * hd];
            for (dst, &gv) in oh.iter_mut().zip(gh) {
                *dst *= 1.0_f32 / (1.0_f32 + (-gv).exp());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_roundtrip_bounds_error_and_handles_zero_block() {
        let zero = [0.0_f32; 32];
        let mut packed = [0_u8; 16];
        let scale = quantize_q4_0_group(&zero, &mut packed);
        let mut out = [1.0_f32; 32];
        dequantize_q4_0_group(&packed, scale, &mut out);
        assert_eq!(out, [0.0_f32; 32]);

        let mut src = [0.0_f32; 32];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = (i as f32 - 15.5) * 0.125;
        }
        let scale = quantize_q4_0_group(&src, &mut packed);
        dequantize_q4_0_group(&packed, scale, &mut out);
        // Q4_0 encodes [-8..+7] * d, so the opposite extreme clips at 7/8 * max_abs (error <= max_abs / 8).
        let bound = 15.5_f32 * 0.125 / 8.0 + 1e-3;
        for (a, b) in src.iter().zip(&out) {
            assert!((a - b).abs() <= bound, "{a} vs {b} (bound {bound})");
        }
    }

    #[test]
    fn sparse_indexer_incremental_matches_batch_and_breaks_ties_by_index() {
        let cfg = SparseIndexConfig {
            num_q_heads: 4,
            head_dim: 32,
            rotary_dim: 16,
            compress_ratio: 4,
            top_k_tokens: 16,
        };
        let freqs: Vec<f32> = (0..8)
            .map(|i| 10000.0_f32.powf(-(i as f32) / 8.0))
            .collect();
        let k_norm = vec![1.0_f32; 32];
        let q_norm = vec![1.0_f32; 32];
        let total = 42;
        let raw_k: Vec<f32> = (0..total * 32)
            .map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) / 50.0)
            .collect();

        let mut batch = CpuSparseIndexerState::new(cfg, 64).unwrap();
        batch
            .append_keys(&raw_k, &k_norm, &freqs, total, 1e-6)
            .unwrap();

        let mut inc = CpuSparseIndexerState::new(cfg, 64).unwrap();
        let mut cur = 0;
        for chunk in [1, 2, 3, 5, 11, 20] {
            let snap = inc.snapshot();
            inc.append_keys(&raw_k[cur * 32..], &k_norm, &freqs, chunk, 1e-6)
                .unwrap();
            inc.restore(&snap).unwrap();
            inc.append_keys(&raw_k[cur * 32..], &k_norm, &freqs, chunk, 1e-6)
                .unwrap();
            cur += chunk;
        }
        assert_eq!(batch.comp_k, inc.comp_k);

        // Zero query creates all-zero scores -> deterministic tie-break picks [0, 1, 2, 3].
        let zero_q = vec![0.0_f32; 4 * 32];
        let sel = batch
            .select_blocks(&zero_q, &q_norm, &freqs, total - 1, 1e-6)
            .unwrap();
        assert_eq!(sel, vec![0, 1, 2, 3]);
    }
}
