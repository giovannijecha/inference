use super::{
    adaptive::{
        AdaptiveController, AdaptiveSpeculator, DraftSource, NgramDrafter, SpeculationMode,
    },
    rejection::verify_draft_token,
};
use crate::SamplingOptions;
use crate::execution::sampling::Sampler;

#[test]
fn ngram_drafter_matches_longest_recent_suffix_and_skips_novel_prose() {
    let mut d = NgramDrafter::new();
    // Prompt with repeated code-like pattern, where the second occurrence has a newer continuation.
    d.observe(&[
        10, 20, 30, 40, 100, 101, 102, 5, 10, 20, 30, 40, 200, 201, 202, 203,
    ]);
    d.observe(&[99, 10, 20, 30, 40]);
    let prop = d.propose(4, true, |t| t == 999);
    assert_eq!(prop, vec![200, 201, 202, 203]);

    // Stop token truncates proposal cleanly.
    let prop_stop = d.propose(4, true, |t| t == 202);
    assert_eq!(prop_stop, vec![200, 201]);

    // Novel prose with no n-gram match proposes nothing (zero wasted verify pass).
    d.observe(&[500, 501, 502, 503]);
    assert!(d.propose(4, true, |_| false).is_empty());
}

#[test]
fn adaptive_controller_throttles_on_low_acceptance_and_itl_pressure() {
    let mut c = AdaptiveController::new(SpeculationMode::Auto);
    // Steps 0 & 1 calibrate steady-state plain-trunk latency (ignoring step-0 warmup).
    assert_eq!(c.choose_mtp_k(2), 0);
    assert_eq!(c.choose_ngram_k(3), (0, false));
    c.record_step(DraftSource::None, 0, 0, 28.0);
    assert_eq!(c.choose_mtp_k(2), 0);
    assert_eq!(c.choose_ngram_k(3), (0, false));
    c.record_step(DraftSource::None, 0, 0, 15.0);
    assert_eq!(c.choose_mtp_k(2), 2);
    // Slow-start K=1 probe for n-gram before ramping up.
    assert_eq!(c.choose_ngram_k(3), (1, false));

    // Repeated rejections on free-form prose -> throttles to K=0 with hysteresis cooldown (64).
    for _ in 0..8 {
        if c.is_mtp_paused() {
            break;
        }
        c.record_step(DraftSource::Mtp, 2, 0, 25.0);
    }
    assert!(c.is_mtp_paused());
    assert_eq!(c.choose_mtp_k(2), 0, "must drop to K=0 on low acceptance");

    // Exhaust remaining first cooldown (63) -> gentle probe, then ramps back on profitable acceptance.
    for _ in 0..63 {
        assert_eq!(c.choose_mtp_k(2), 0);
    }
    assert!(c.choose_mtp_k(2) >= 1);
    for _ in 0..6 {
        c.record_step(DraftSource::Mtp, 2, 2, 20.0);
    }
    assert_eq!(c.choose_mtp_k(2), 2);

    // ITL p95 pressure guard throttles down from K=2 when verify step is >2.2x base step.
    let mut c_itl = AdaptiveController::new(SpeculationMode::Auto);
    for _ in 0..5 {
        c_itl.record_step(DraftSource::None, 0, 0, 10.0);
    }
    for _ in 0..5 {
        c_itl.record_step(DraftSource::Mtp, 2, 1, 25.0);
    }
    assert!(c_itl.choose_mtp_k(2) <= 1);

    // Mode::Off disables both ngram and mtp unconditionally.
    let mut c_off = AdaptiveController::new(SpeculationMode::Off);
    assert_eq!(c_off.choose_ngram_k(4), (0, false));
    assert_eq!(c_off.choose_mtp_k(2), 0);
    assert_eq!(c_off.stats().plain_steps, 0);
}

#[test]
fn adaptive_ngram_disables_expensive_verify_and_uses_hysteresis() {
    // 1. Expensive verify (like dense 32K: base=27ms, K=1 verify=90ms -> 3.33x cost,
    //    even 100% acceptance = 2/3.33 = 0.60x < 1.10x): disables permanently after 1 probe!
    let mut c_32k = AdaptiveController::new(SpeculationMode::Auto);
    c_32k.record_step(DraftSource::None, 0, 0, 40.0);
    c_32k.record_step(DraftSource::None, 0, 0, 27.0);
    assert_eq!(c_32k.choose_ngram_k(3), (1, false));
    c_32k.record_step(DraftSource::Ngram, 1, 1, 90.0);
    for _ in 0..300 {
        assert_eq!(c_32k.choose_ngram_k(3), (0, false));
    }

    // 2. Marginal/unprofitable verify (like dense 4K: base=12ms, K=1 verify=25ms, 0 acc):
    //    exponential hysteresis backoff 32 -> 128 -> disabled, no oscillation.
    let mut c_4k = AdaptiveController::new(SpeculationMode::Auto);
    c_4k.record_step(DraftSource::None, 0, 0, 22.0);
    c_4k.record_step(DraftSource::None, 0, 0, 12.0);
    assert_eq!(c_4k.choose_ngram_k(3), (1, false));
    c_4k.record_step(DraftSource::Ngram, 1, 0, 25.0);
    for _ in 0..32 {
        assert_eq!(c_4k.choose_ngram_k(3), (0, false));
    }
    assert_eq!(c_4k.choose_ngram_k(3), (1, false));
    c_4k.record_step(DraftSource::Ngram, 1, 0, 25.0);
    for _ in 0..128 {
        assert_eq!(c_4k.choose_ngram_k(3), (0, false));
    }
    assert_eq!(c_4k.choose_ngram_k(3), (1, false));
    c_4k.record_step(DraftSource::Ngram, 1, 0, 25.0);
    for _ in 0..300 {
        assert_eq!(c_4k.choose_ngram_k(3), (0, false));
    }

    // 3. Cheap verify + high acceptance (e.g. code edit: base=12ms, K=1 verify=14ms, 1/1 acc):
    //    ramps up to max_k cleanly!
    let mut c_fast = AdaptiveController::new(SpeculationMode::Auto);
    c_fast.record_step(DraftSource::None, 0, 0, 12.0);
    c_fast.record_step(DraftSource::None, 0, 0, 12.0);
    assert_eq!(c_fast.choose_ngram_k(3), (1, false));
    c_fast.record_step(DraftSource::Ngram, 1, 1, 14.0);
    assert_eq!(c_fast.choose_ngram_k(3), (3, false));
}

#[test]
fn ngram_rejection_sampling_preserves_exact_target_distribution() {
    // Verify that using deterministic n-gram proposal (point-mass q(d)=1) inside
    // lossless rejection sampling preserves the exact target distribution p(x) at T > 0.
    let target_logits = [1.8_f32, 0.9, 0.2, -0.5, -1.2, 0.4];
    let vocab = target_logits.len();
    let opts = SamplingOptions {
        temperature: 0.85,
        top_k: 0,
        top_p: 1.0,
        seed: 20_261_212,
    };
    let mut s_ref = Sampler::new(opts, vocab).unwrap();
    let mut s_spec = Sampler::new(opts, vocab).unwrap();
    let mut counts_ref = vec![0usize; vocab];
    let mut counts_spec = vec![0usize; vocab];

    let mut spec = AdaptiveSpeculator::new(SpeculationMode::Ngram);
    spec.observe(&[0, 1, 2, 3, 1, 0, 1, 2, 3]);
    let drafts = spec.propose_ngram(1, |_| false);
    assert_eq!(drafts, vec![1]);
    let draft_tok = drafts[0];
    let target_dist = s_spec.distribution(&target_logits).unwrap();
    let draft_dist = [(draft_tok, 1.0_f64)];

    let draws = 40_000usize;
    for _ in 0..draws {
        let r = s_ref.sample(&target_logits).unwrap();
        counts_ref[r as usize] += 1;

        let u_accept = s_spec.draw_unit();
        let u_resid = s_spec.draw_unit();
        let (_, tok) = verify_draft_token(&target_dist, &draft_dist, draft_tok, u_accept, u_resid);
        counts_spec[tok as usize] += 1;
    }

    let tvd: f64 = counts_ref
        .iter()
        .zip(&counts_spec)
        .map(|(&a, &b)| ((a as f64 - b as f64).abs()) / draws as f64)
        .sum::<f64>()
        * 0.5;
    assert!(
        tvd < 0.015,
        "n-gram rejection sampling TVD={tvd:.5} exceeds 0.015 (ref={counts_ref:?} spec={counts_spec:?})"
    );
}
