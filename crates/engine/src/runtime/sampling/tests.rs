use super::*;

fn options(temperature: f64, top_k: usize, top_p: f64, seed: u64) -> SamplingOptions {
    SamplingOptions {
        temperature,
        top_k,
        top_p,
        seed,
    }
}

#[test]
fn default_is_greedy_and_keeps_first_maximum() {
    let mut sampler = Sampler::new(SamplingOptions::default(), 4).unwrap();
    assert!(sampler.is_greedy());
    assert_eq!(argmax(&[-2.0, -1.0, -1.0, -5.0]), 1);
    assert_eq!(sampler.sample(&[-2.0, -1.0, -1.0, -5.0]).unwrap(), 1);
    assert_eq!(sampler.sample(&[-0.0, 0.0, -1.0, -1.0]).unwrap(), 0);
}

#[test]
fn validates_options_and_vocabulary_bounds() {
    for temperature in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        assert!(matches!(
            Sampler::new(options(temperature, 0, 1.0, 0), 2),
            Err(Error::Invalid(_))
        ));
    }
    for top_p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.1, 1.1] {
        assert!(matches!(
            Sampler::new(options(1.0, 0, top_p, 0), 2),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        Sampler::new(options(1.0, 3, 1.0, 0), 2),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Sampler::new(SamplingOptions::default(), 0),
        Err(Error::Invalid(_))
    ));
    if let Some(too_large) = (u32::MAX as usize).checked_add(2) {
        assert!(matches!(
            Sampler::new(SamplingOptions::default(), too_large),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn invalid_logits_do_not_advance_the_random_state() {
    let settings = options(1.0, 0, 1.0, 17);
    let mut sampler = Sampler::new(settings, 3).unwrap();
    let mut untouched = Sampler::new(settings, 3).unwrap();
    assert!(matches!(
        sampler.sample(&[1.0, 2.0]),
        Err(Error::Invalid(_))
    ));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            sampler.sample(&[1.0, bad, 3.0]),
            Err(Error::Invalid(_))
        ));
    }
    for _ in 0..32 {
        assert_eq!(
            sampler.sample(&[0.0, 0.0, 0.0]).unwrap(),
            untouched.sample(&[0.0, 0.0, 0.0]).unwrap()
        );
    }
}

#[test]
fn fixed_seed_reproduces_nonconstant_sequence() {
    let settings = options(0.7, 0, 1.0, 90210);
    let mut first = Sampler::new(settings, 3).unwrap();
    let mut second = Sampler::new(settings, 3).unwrap();
    assert!(!first.is_greedy());
    let sequence: Vec<_> = (0..64)
        .map(|_| first.sample(&[0.0, 0.0, 0.0]).unwrap())
        .collect();
    let replay: Vec<_> = (0..64)
        .map(|_| second.sample(&[0.0, 0.0, 0.0]).unwrap())
        .collect();
    assert_eq!(sequence, replay);
    assert!(sequence.iter().any(|&id| id != sequence[0]));
}

#[test]
fn top_k_keeps_highest_scores_and_lowest_ids_on_ties() {
    let mut sampler = Sampler::new(options(1.0, 2, 1.0, 3), 5).unwrap();
    for _ in 0..100 {
        assert!(matches!(
            sampler.sample(&[-5.0, 1.0, 1.0, 1.0, 0.0]).unwrap(),
            1 | 2
        ));
    }
    let mut singleton = Sampler::new(options(1.0, 1, 1.0, 3), 5).unwrap();
    assert!(singleton.is_greedy());
    assert_eq!(singleton.sample(&[0.0, 1.0, 1.0, 1.0, 0.0]).unwrap(), 1);
}

#[test]
fn top_p_includes_first_crossing_token_in_score_order() {
    let mut sampler = Sampler::new(options(1.0, 0, 0.26, 4), 4).unwrap();
    let draws: Vec<_> = (0..100)
        .map(|_| sampler.sample(&[0.0, 0.0, 0.0, 0.0]).unwrap())
        .collect();
    assert!(draws.iter().all(|&id| id <= 1));
    assert!(draws.contains(&0) && draws.contains(&1));
    let mut combined = Sampler::new(options(1.0, 3, 0.26, 4), 4).unwrap();
    for _ in 0..100 {
        assert_eq!(combined.sample(&[0.0, 0.0, 0.0, 0.0]).unwrap(), 0);
    }
}

#[test]
fn extreme_finite_logits_remain_stable() {
    let mut sampler = Sampler::new(options(f64::MIN_POSITIVE, 0, 1.0, 1), 3).unwrap();
    for _ in 0..10 {
        assert_eq!(sampler.sample(&[f32::MIN, f32::MAX, 0.0]).unwrap(), 1);
    }
    let mut sampler = Sampler::new(options(1.0e300, 0, 0.6, 1), 3).unwrap();
    for _ in 0..10 {
        assert!(matches!(
            sampler.sample(&[f32::MIN, f32::MAX, 0.0]).unwrap(),
            1 | 2
        ));
    }
}
