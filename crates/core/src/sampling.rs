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

/// Owned sampling state; scratch never grows beyond the validated vocabulary.
pub(crate) struct Sampler {
    options: SamplingOptions,
    vocab_size: usize,
    random_state: u64,
    candidates: Vec<Candidate>,
}

impl Sampler {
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
        if self.is_greedy() {
            return Ok(argmax(logits));
        }

        self.candidates.clear();
        self.candidates
            .extend(logits.iter().enumerate().map(|(id, &score)| Candidate {
                id: id as u32,
                score,
                weight: 0.0,
            }));

        let count = self.options.top_k;
        if count > 0 && count < self.vocab_size {
            self.candidates.select_nth_unstable_by(count, score_order);
            self.candidates.truncate(count);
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

        let draw = self.next_unit() * total;
        let mut cumulative = 0.0;
        for candidate in &self.candidates {
            cumulative += candidate.weight;
            if draw < cumulative {
                return Ok(candidate.id);
            }
        }
        // Rounding can put a draw on the final cumulative boundary.
        Ok(self
            .candidates
            .iter()
            .rfind(|candidate| candidate.weight > 0.0)
            .expect("maximum has unit weight")
            .id)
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
#[path = "sampling/tests.rs"]
mod tests;
