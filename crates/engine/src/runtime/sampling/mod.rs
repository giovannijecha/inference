//! Deterministic token sampling over finite vocabulary logits.

use std::cmp::Ordering;

use crate::{Error, Result};

/// Sampling controls. Zero temperature selects the first maximum logit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingOptions {
    pub temperature: f64,
    /// Keep the highest scoring tokens; zero disables this filter.
    pub top_k: usize,
    /// Keep the smallest score-ordered prefix whose probability reaches this mass.
    pub top_p: f64,
    pub seed: u64,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

impl SamplingOptions {
    /// Rejects unsupported numeric settings and filters before evaluation.
    pub fn validate(self, vocab_size: usize) -> Result<()> {
        if vocab_size == 0 || u32::try_from(vocab_size - 1).is_err() {
            return Err(Error::invalid(
                "vocabulary size must fit nonempty u32 token IDs",
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(Error::invalid("temperature must be finite and nonnegative"));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(Error::invalid("top_p must be finite and within (0, 1]"));
        }
        if self.top_k > vocab_size {
            return Err(Error::invalid("top_k exceeds vocabulary size"));
        }
        Ok(())
    }
}

struct Candidate {
    id: u32,
    score: f32,
    weight: f64,
}

fn score_order(left: &Candidate, right: &Candidate) -> Ordering {
    // Both scores are finite. A lower token ID wins an exact score tie.
    right
        .score
        .partial_cmp(&left.score)
        .expect("validated finite logits")
        .then_with(|| left.id.cmp(&right.id))
}

fn sift_up_worst(heap: &mut [Candidate], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) / 2;
        if score_order(&heap[idx], &heap[parent]) == Ordering::Greater {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

fn sift_down_worst(heap: &mut [Candidate], mut idx: usize) {
    let len = heap.len();
    loop {
        let left = 2 * idx + 1;
        let right = left + 1;
        let mut worst = idx;
        if left < len && score_order(&heap[left], &heap[worst]) == Ordering::Greater {
            worst = left;
        }
        if right < len && score_order(&heap[right], &heap[worst]) == Ordering::Greater {
            worst = right;
        }
        if worst == idx {
            break;
        }
        heap.swap(idx, worst);
        idx = worst;
    }
}

/// Owned sampling state; scratch never grows beyond the validated vocabulary.
pub(crate) struct Sampler {
    options: SamplingOptions,
    vocab_size: usize,
    random_state: u64,
    candidates: Vec<Candidate>,
}

impl Sampler {
    /// Use one draw for either a device selection or its host fallback.
    pub(crate) fn select_output<D: crate::ops::Ops>(
        &mut self,
        device: &D,
        logits: &D::Logits,
        host: &mut [f32],
    ) -> Result<u32> {
        let draw = (!self.is_greedy()).then(|| (self.options(), self.draw_unit()));
        match device.read_output(logits, host, draw.is_none(), draw)? {
            Some(id) => Ok(id),
            None => match draw {
                Some((_, u)) => self.sample_with_draw(host, u),
                None => Ok(argmax(host)),
            },
        }
    }

    pub(crate) fn new(options: SamplingOptions, vocab_size: usize) -> Result<Self> {
        options.validate(vocab_size)?;
        Ok(Self {
            options,
            vocab_size,
            random_state: options.seed,
            candidates: Vec::new(),
        })
    }

    pub(crate) fn is_greedy(&self) -> bool {
        self.options.temperature == 0.0 || self.options.top_k == 1
    }

    pub(crate) fn options(&self) -> SamplingOptions {
        self.options
    }

    pub(crate) fn draw_unit(&mut self) -> f64 {
        self.next_unit()
    }

    pub(crate) fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        if logits.len() != self.vocab_size {
            return Err(Error::invalid(format!(
                "expected {} logits, received {}",
                self.vocab_size,
                logits.len()
            )));
        }
        if logits.iter().any(|score| !score.is_finite()) {
            return Err(Error::invalid("logits must be finite"));
        }
        self.sample_checked(logits, None)
    }

    /// Samples from already-validated finite logits using a pre-drawn unit
    /// sample in `[0, 1)`. Used when a device sampler requests host fallback.
    pub(crate) fn sample_with_draw(&mut self, logits: &[f32], draw: f64) -> Result<u32> {
        if logits.len() != self.vocab_size {
            return Err(Error::invalid(format!(
                "expected {} logits, received {}",
                self.vocab_size,
                logits.len()
            )));
        }
        if logits.iter().any(|score| !score.is_finite()) {
            return Err(Error::invalid("logits must be finite"));
        }
        self.sample_checked(logits, Some(draw))
    }

    /// Samples from logits where disallowed tokens may be masked to `-inf`.
    /// Rejects `NaN`, `+inf`, and all-masked logit vectors.
    pub(crate) fn sample_masked(&mut self, logits: &[f32]) -> Result<u32> {
        if logits.len() != self.vocab_size {
            return Err(Error::invalid(format!(
                "expected {} logits, received {}",
                self.vocab_size,
                logits.len()
            )));
        }
        let mut any_finite = false;
        for &score in logits {
            if score.is_nan() || score == f32::INFINITY {
                return Err(Error::invalid("logits must not contain NaN or +inf"));
            }
            if score.is_finite() {
                any_finite = true;
            }
        }
        if !any_finite {
            return Err(Error::invalid("all vocabulary logits were masked"));
        }
        self.sample_checked(logits, None)
    }

    /// Computes the exact ID-sorted sparse probability distribution `(token_id, prob)`
    /// induced by `self.options` over finite vocabulary logits.
    pub(crate) fn distribution(&mut self, logits: &[f32]) -> Result<Vec<(u32, f64)>> {
        if logits.len() != self.vocab_size {
            return Err(Error::invalid(format!(
                "expected {} logits, received {}",
                self.vocab_size,
                logits.len()
            )));
        }
        if logits.iter().any(|score| !score.is_finite()) {
            return Err(Error::invalid("logits must be finite"));
        }
        if self.is_greedy() {
            return Ok(vec![(argmax(logits), 1.0)]);
        }
        let total = self.prepare_candidates(logits);
        let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
        let mut dist: Vec<(u32, f64)> = self
            .candidates
            .iter()
            .filter(|c| c.weight > 0.0)
            .map(|c| (c.id, c.weight * inv))
            .collect();
        dist.sort_unstable_by_key(|&(id, _)| id);
        if dist.is_empty() {
            dist.push((argmax(logits), 1.0));
        }
        Ok(dist)
    }

    fn sample_checked(&mut self, logits: &[f32], preset_draw: Option<f64>) -> Result<u32> {
        if self.is_greedy() {
            return Ok(argmax(logits));
        }
        let total = self.prepare_candidates(logits);
        Ok(self.draw_from_candidates(total, preset_draw))
    }

    fn prepare_candidates(&mut self, logits: &[f32]) -> f64 {
        self.candidates.clear();
        let count = self.options.top_k;
        if count > 0 && count <= 1024 && count < self.vocab_size {
            // Single-pass fixed-size worst-at-root min-heap avoids copying and
            // partitioning the entire vocabulary while preserving exact ties.
            for (id, &score) in logits.iter().enumerate() {
                if !score.is_finite() {
                    continue;
                }
                let cand = Candidate {
                    id: id as u32,
                    score,
                    weight: 0.0,
                };
                if self.candidates.len() < count {
                    self.candidates.push(cand);
                    let last = self.candidates.len() - 1;
                    sift_up_worst(&mut self.candidates, last);
                } else if score_order(&cand, &self.candidates[0]) == Ordering::Less {
                    self.candidates[0] = cand;
                    sift_down_worst(&mut self.candidates, 0);
                }
            }
        } else if count == 0 && self.options.top_p < 1.0 {
            let max_score = logits
                .iter()
                .copied()
                .filter(|s| s.is_finite())
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let inv_t = 1.0 / self.options.temperature;
            // Exact two-stage nucleus filter: compute exact softmax denominator
            // while collecting only the near-peak window (within 16*T of max);
            // fall back to full scan only if that window does not cover top_p.
            let fast_cut = (max_score - 16.0 * self.options.temperature) as f32;
            let exact_cut = (max_score - 45.0 * self.options.temperature) as f32;
            let mut total = 0.0_f64;
            for (id, &score) in logits.iter().enumerate() {
                if !score.is_finite() || score < exact_cut {
                    continue;
                }
                let weight = ((score as f64 - max_score) * inv_t).exp();
                total += weight;
                if score >= fast_cut {
                    self.candidates.push(Candidate {
                        id: id as u32,
                        score,
                        weight,
                    });
                }
            }
            self.candidates.sort_unstable_by(score_order);
            let threshold = total * self.options.top_p;
            let mut mass = 0.0_f64;
            let mut keep = None;
            for (index, candidate) in self.candidates.iter().enumerate() {
                mass += candidate.weight;
                if mass >= threshold {
                    keep = Some(index + 1);
                    break;
                }
            }
            if let Some(k) = keep {
                self.candidates.truncate(k);
                return mass;
            }
            // Rare flat-distribution fallback: include all finite logits.
            self.candidates.clear();
            self.candidates.extend(
                logits
                    .iter()
                    .enumerate()
                    .filter(|(_, score)| score.is_finite())
                    .map(|(id, &score)| Candidate {
                        id: id as u32,
                        score,
                        weight: 0.0,
                    }),
            );
        } else {
            self.candidates.extend(
                logits
                    .iter()
                    .enumerate()
                    .filter(|(_, score)| score.is_finite())
                    .map(|(id, &score)| Candidate {
                        id: id as u32,
                        score,
                        weight: 0.0,
                    }),
            );
            if count > 0 && count < self.candidates.len() {
                self.candidates.select_nth_unstable_by(count, score_order);
                self.candidates.truncate(count);
            }
        }

        if self.options.top_p < 1.0 {
            self.candidates.sort_unstable_by(score_order);
        } else if count > 0 && count < self.vocab_size {
            // Without nucleus filtering, use vocabulary order for the selected set.
            self.candidates
                .sort_unstable_by_key(|candidate| candidate.id);
        }

        let maximum = self
            .candidates
            .iter()
            .map(|candidate| candidate.score)
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut total = 0.0;
        for candidate in &mut self.candidates {
            candidate.weight =
                ((candidate.score as f64 - maximum) / self.options.temperature).exp();
            total += candidate.weight;
        }

        if self.options.top_p < 1.0 {
            let threshold = total * self.options.top_p;
            let mut mass = 0.0;
            let mut keep = self.candidates.len();
            for (index, candidate) in self.candidates.iter().enumerate() {
                mass += candidate.weight;
                if mass >= threshold {
                    keep = index + 1;
                    break;
                }
            }
            self.candidates.truncate(keep);
            total = mass;
        }

        total
    }

    fn draw_from_candidates(&mut self, total: f64, preset_draw: Option<f64>) -> u32 {
        let draw = preset_draw.unwrap_or_else(|| self.next_unit()) * total;
        let mut cumulative = 0.0;
        for candidate in &self.candidates {
            cumulative += candidate.weight;
            if draw < cumulative {
                return candidate.id;
            }
        }
        // Rounding can put a draw on the final cumulative boundary.
        self.candidates
            .iter()
            .rfind(|candidate| candidate.weight > 0.0)
            .expect("maximum has unit weight")
            .id
    }

    fn next_unit(&mut self) -> f64 {
        // SplitMix64: fixed integer arithmetic, with 53 high bits mapped to [0, 1).
        self.random_state = self.random_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut bits = self.random_state;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        bits ^= bits >> 31;
        ((bits >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// Returns the first maximum. Callers provide nonempty, finite scores.
pub(crate) fn argmax(scores: &[f32]) -> u32 {
    let mut winner = 0;
    for index in 1..scores.len() {
        if scores[index] > scores[winner] {
            winner = index;
        }
    }
    winner as u32
}

#[cfg(test)]
mod tests;
