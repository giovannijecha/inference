//! Lossless speculative rejection sampling (Leviathan et al. / Chen et al.).
//!
//! Preserves the exact target distribution `p(x)` for any draft proposal
//! distribution `q(x)`:
//! - Accept draft token `x ~ q` with probability `min(1, p(x) / q(x))`.
//! - On rejection, draw a replacement token from the normalized residual
//!   distribution `r(v) = max(0, p(v) - q(v)) / sum_w max(0, p(w) - q(w))`.
//!
//! Both `target` and `draft` are sparse, ID-sorted `(token_id, probability)`
//! slices summing to `1.0`.

/// Draws one token from an ID-sorted `(token_id, probability)` distribution
/// using a uniform `draw` in `[0, 1)`.
pub(crate) fn sample_from_dist(dist: &[(u32, f64)], draw: f64) -> u32 {
    debug_assert!(!dist.is_empty());
    let mut cumulative = 0.0_f64;
    for &(id, prob) in dist {
        cumulative += prob;
        if draw < cumulative {
            return id;
        }
    }
    dist.iter()
        .rfind(|&&(_, p)| p > 0.0)
        .map(|&(id, _)| id)
        .unwrap_or(dist[0].0)
}

fn prob_of(dist: &[(u32, f64)], token: u32) -> f64 {
    dist.binary_search_by_key(&token, |&(id, _)| id)
        .map(|idx| dist[idx].1)
        .unwrap_or(0.0)
}

/// Verifies a draft token `draft_id` drawn from `draft` against `target`.
///
/// Returns `(true, draft_id)` when accepted, or `(false, replacement_id)` drawn
/// from the exact normalized residual `max(0, p - q)` when rejected.
pub(crate) fn verify_draft_token(
    target: &[(u32, f64)],
    draft: &[(u32, f64)],
    draft_id: u32,
    u_accept: f64,
    u_residual: f64,
) -> (bool, u32) {
    let p_x = prob_of(target, draft_id);
    let q_x = prob_of(draft, draft_id);
    if q_x > 0.0 && (p_x >= q_x || u_accept * q_x < p_x) {
        return (true, draft_id);
    }

    // Two-pointer merge over ID-sorted sparse supports to compute total residual mass.
    let mut residual_mass = 0.0_f64;
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < target.len() {
        let (tid, tp) = target[i];
        while j < draft.len() && draft[j].0 < tid {
            j += 1;
        }
        let qp = if j < draft.len() && draft[j].0 == tid {
            draft[j].1
        } else {
            0.0
        };
        if tp > qp {
            residual_mass += tp - qp;
        }
        i += 1;
    }

    if residual_mass <= 0.0 {
        return (false, sample_from_dist(target, u_residual));
    }

    let threshold = u_residual * residual_mass;
    let mut cumulative = 0.0_f64;
    let mut last_positive = target[0].0;
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < target.len() {
        let (tid, tp) = target[i];
        while j < draft.len() && draft[j].0 < tid {
            j += 1;
        }
        let qp = if j < draft.len() && draft[j].0 == tid {
            draft[j].1
        } else {
            0.0
        };
        if tp > qp {
            last_positive = tid;
            cumulative += tp - qp;
            if threshold < cumulative {
                return (false, tid);
            }
        }
        i += 1;
    }
    (false, last_positive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SamplingOptions, execution::sampling::Sampler};

    /// Fixed-seed statistical verification that lossless speculative rejection
    /// sampling preserves the exact target distribution across multiple
    /// temperature, top-k, top-p, and support-mismatch regimes.
    #[test]
    fn rejection_sampling_preserves_target_distribution_statistically() {
        const SAMPLES: usize = 40_000;

        struct Case {
            name: &'static str,
            opts: SamplingOptions,
            target: [f32; 8],
            draft: [f32; 8],
            seed: u64,
        }
        let cases = [
            Case {
                name: "full_vocab_skewed_T0.8",
                opts: SamplingOptions {
                    temperature: 0.8,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 0x51a7_0001,
                },
                target: [2.4, 1.8, 1.2, 0.7, 0.3, -0.2, -0.8, -1.5],
                draft: [1.1, 2.5, 0.9, 1.5, -0.4, 0.8, -0.3, -1.0],
                seed: 0x51a7_0001,
            },
            Case {
                name: "top_k_5_T1.0",
                opts: SamplingOptions {
                    temperature: 1.0,
                    top_k: 5,
                    top_p: 1.0,
                    seed: 0x51a7_0002,
                },
                target: [3.0, 2.2, 1.9, 1.1, 0.6, -2.0, -3.0, -4.0],
                draft: [1.5, 1.0, 2.8, 0.2, -1.0, 2.1, 0.9, -2.0],
                seed: 0x51a7_0002,
            },
            Case {
                name: "top_p_0.9_T0.7",
                opts: SamplingOptions {
                    temperature: 0.7,
                    top_k: 0,
                    top_p: 0.9,
                    seed: 0x51a7_0003,
                },
                target: [2.6, 2.3, 1.7, 1.2, 0.5, 0.1, -0.5, -1.2],
                draft: [1.9, 2.9, 0.8, 1.6, 1.1, -0.4, 0.3, -0.9],
                seed: 0x51a7_0003,
            },
            Case {
                name: "disjoint_support_heavy_rejection",
                opts: SamplingOptions {
                    temperature: 0.9,
                    top_k: 4,
                    top_p: 1.0,
                    seed: 0x51a7_0004,
                },
                target: [3.2, 2.8, 2.4, 2.0, -4.0, -4.5, -5.0, -5.5],
                draft: [-4.0, -3.5, 2.1, 2.6, 3.0, 2.5, -4.5, -5.0],
                seed: 0x51a7_0004,
            },
        ];

        for Case {
            name,
            opts,
            target: target_logits,
            draft: draft_logits,
            seed,
        } in cases
        {
            let mut dist_sampler = Sampler::new(opts, 8).unwrap();
            let p = dist_sampler.distribution(&target_logits).unwrap();
            let q = dist_sampler.distribution(&draft_logits).unwrap();

            let mut rng = Sampler::new(SamplingOptions { seed, ..opts }, 8).unwrap();
            let mut counts = [0_usize; 8];
            let mut accepted = 0_usize;
            for _ in 0..SAMPLES {
                let draft_id = sample_from_dist(&q, rng.draw_unit());
                let (ok, emitted) =
                    verify_draft_token(&p, &q, draft_id, rng.draw_unit(), rng.draw_unit());
                if ok {
                    accepted += 1;
                }
                counts[emitted as usize] += 1;
            }

            // Expected acceptance rate = sum_v min(p(v), q(v)).
            let expected_accept: f64 = (0..8u32)
                .map(|id| prob_of(&p, id).min(prob_of(&q, id)))
                .sum();
            let observed_accept = accepted as f64 / SAMPLES as f64;
            assert!(
                (observed_accept - expected_accept).abs() < 0.015,
                "{name}: acceptance rate drift observed={observed_accept:.4} expected={expected_accept:.4}"
            );

            // Exact support check (zero-probability tokens must never be emitted)
            // + Pearson chi-square & Total Variation Distance over active bins.
            let mut chi2 = 0.0_f64;
            let mut tvd = 0.0_f64;
            let mut active_bins = 0_usize;
            for id in 0..8u32 {
                let expected_p = prob_of(&p, id);
                let obs = counts[id as usize] as f64;
                if expected_p == 0.0 {
                    assert_eq!(
                        counts[id as usize], 0,
                        "{name}: zero-prob token {id} emitted"
                    );
                } else {
                    let expected_n = expected_p * SAMPLES as f64;
                    chi2 += (obs - expected_n).powi(2) / expected_n;
                    tvd += 0.5 * (obs / SAMPLES as f64 - expected_p).abs();
                    active_bins += 1;
                }
            }
            // Critical value for df <= 7 at alpha = 0.001 is 24.32 (df=3: 16.27).
            let df = active_bins.saturating_sub(1);
            let chi2_limit = match df {
                0..=1 => 10.83,
                2 => 13.82,
                3 => 16.27,
                4 => 18.47,
                5 => 20.52,
                6 => 22.46,
                _ => 24.32,
            };
            assert!(
                chi2 < chi2_limit && tvd < 0.01,
                "{name}: chi2={chi2:.2} (limit={chi2_limit}) tvd={tvd:.5} N={SAMPLES}"
            );
        }
    }
}
