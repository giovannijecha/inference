//! Unit regression tests for Qwen4 CUDA speculation policy resolution,
//! precedence, conflicts, controller histories, and unaffected CPU defaults.

use super::{
    gguf_fixture::{FAVORED_TOKEN, TempGguf, build_synthetic_qwen4_gguf},
    policy::resolve_cuda_speculation_policy,
};
use crate::{
    CpuKernel, Device, LoadOptions, Model, SamplingOptions, SpeculationMode,
    runtime::{
        sampling::Sampler,
        speculative::adaptive::{AdaptiveController, DraftSource},
    },
};

#[test]
fn policy_matrix_balanced_and_strict_precedence_and_conflicts() {
    use SpeculationMode::{Auto, Mtp, Ngram, Off};

    // Truly implicit Qwen4 CUDA balanced -> Off (depth 0), identical to explicit Off.
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, None, None).unwrap(),
        (Off, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Off), None).unwrap(),
        (Off, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Off), Some(0)).unwrap(),
        (Off, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Ngram), None).unwrap(),
        (Ngram, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Ngram), Some(0)).unwrap(),
        (Ngram, 0)
    );

    // Explicit opt-in policies and explicit depths (not conflated with fixed Mtp).
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Auto), None).unwrap(),
        (Auto, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Auto), Some(0)).unwrap(),
        (Auto, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Auto), Some(1)).unwrap(),
        (Auto, 1)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Auto), Some(3)).unwrap(),
        (Auto, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Mtp), None).unwrap(),
        (Mtp, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Mtp), Some(1)).unwrap(),
        (Mtp, 1)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, Some(Mtp), Some(2)).unwrap(),
        (Mtp, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, None, Some(0)).unwrap(),
        (Auto, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, None, Some(1)).unwrap(),
        (Auto, 1)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, None, Some(2)).unwrap(),
        (Auto, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, true, None, Some(3)).unwrap(),
        (Auto, 2)
    );

    // Without blk.40 MTP weights, resolved depth stays 0.
    assert_eq!(
        resolve_cuda_speculation_policy(true, false, None, None).unwrap(),
        (Off, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, false, Some(Auto), None).unwrap(),
        (Auto, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(true, false, Some(Mtp), None).unwrap(),
        (Mtp, 0)
    );

    // Unaffected Qwen4 CUDA strict preserves stock 4ba0000 behavior, including
    // explicit depth combinations without the balanced conflict rejections.
    assert_eq!(
        resolve_cuda_speculation_policy(false, true, None, None).unwrap(),
        (Auto, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(false, true, None, Some(0)).unwrap(),
        (Auto, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(false, true, Some(Off), None).unwrap(),
        (Off, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(false, true, Some(Off), Some(2)).unwrap(),
        (Off, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(false, true, Some(Ngram), Some(1)).unwrap(),
        (Ngram, 1)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(false, true, Some(Mtp), None).unwrap(),
        (Mtp, 2)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(false, true, Some(Mtp), Some(0)).unwrap(),
        (Mtp, 0)
    );
    assert_eq!(
        resolve_cuda_speculation_policy(false, false, Some(Off), Some(2)).unwrap(),
        (Off, 0)
    );

    // Explicit contradictions fail only on Qwen4 CUDA balanced.
    for has_mtp in [true, false] {
        assert!(resolve_cuda_speculation_policy(true, has_mtp, Some(Off), Some(1)).is_err());
        assert!(resolve_cuda_speculation_policy(true, has_mtp, Some(Off), Some(2)).is_err());
        assert!(resolve_cuda_speculation_policy(true, has_mtp, Some(Ngram), Some(1)).is_err());
        assert!(resolve_cuda_speculation_policy(true, has_mtp, Some(Mtp), Some(0)).is_err());
    }
}

#[test]
fn deterministic_controller_fast_and_slow_histories_distinguish_off_auto_and_mtp() {
    // Fast verify: 2 tokens in 12 ms (166.7 tok/s) vs plain 1 token in 10 ms (100 tok/s).
    // Slow verify: 2 tokens in 45 ms (44.4 tok/s) vs plain 1 token in 10 ms (100 tok/s).
    let run_history = |mode: SpeculationMode, verify_ms: f64| -> Vec<usize> {
        let mut ctrl = AdaptiveController::new(mode);
        for _ in 0..3 {
            ctrl.record_step(DraftSource::None, 0, 0, 10.0);
        }
        let mut ks = Vec::new();
        for _ in 0..8 {
            let k = ctrl.choose_mtp_k(2);
            ks.push(k);
            if k > 0 {
                ctrl.record_step(DraftSource::Mtp, k, 1, verify_ms);
            } else {
                ctrl.record_step(DraftSource::None, 0, 0, 10.0);
            }
        }
        ks
    };

    // Off never drafts regardless of step timings.
    assert_eq!(run_history(SpeculationMode::Off, 12.0), vec![0; 8]);
    assert_eq!(run_history(SpeculationMode::Off, 45.0), vec![0; 8]);

    // Explicit Auto stays active under fast verify, backs off under slow verify.
    let auto_fast = run_history(SpeculationMode::Auto, 12.0);
    let auto_slow = run_history(SpeculationMode::Auto, 45.0);
    assert!(auto_fast.iter().all(|&k| k > 0), "fast auto: {auto_fast:?}");
    assert!(
        auto_slow.contains(&0),
        "slow auto should back off to K=0: {auto_slow:?}"
    );
    assert_ne!(auto_fast, auto_slow);

    // Explicit Mtp stays fixed at K=2 under both fast and slow histories.
    assert_eq!(run_history(SpeculationMode::Mtp, 12.0), vec![2; 8]);
    assert_eq!(run_history(SpeculationMode::Mtp, 45.0), vec![2; 8]);
}

#[test]
fn qwen4_cpu_unaffected_keeps_auto_default_and_setter_active_drafting() {
    let gguf = TempGguf::write("cpu", &build_synthetic_qwen4_gguf(true));
    let mut model = Model::load_on_configured(
        gguf.path(),
        Device::Cpu(CpuKernel::Scalar),
        LoadOptions::default(),
    )
    .expect("load synthetic Qwen4 CPU");
    assert_eq!(model.speculation_mode(), SpeculationMode::Auto);

    let mut sess_default = model.session(64).expect("default CPU session");
    assert_eq!(sess_default.draft_counts(), None);
    let mut sampler = Sampler::new(SamplingOptions::default(), model.tokenizer().vocab_size())
        .expect("greedy sampler");
    let first = sess_default
        .select_with_tokenizer(&[1, 2, 3], &mut sampler, model.tokenizer())
        .expect("cpu prefill");
    assert_eq!(first, FAVORED_TOKEN);
    drop(sess_default);

    model.set_mtp_draft_depth(2);
    let mut sess_mtp = model.session(64).expect("CPU MTP session");
    let mut tok = sess_mtp
        .select_with_tokenizer(&[1, 2, 3], &mut sampler, model.tokenizer())
        .expect("cpu mtp prefill");
    for _ in 0..6 {
        tok = sess_mtp
            .select_with_tokenizer(std::slice::from_ref(&tok), &mut sampler, model.tokenizer())
            .expect("cpu mtp decode");
    }
    let (proposed, accepted) = sess_mtp.draft_counts().expect("CPU MTP draft counts");
    assert!(
        proposed > 0 && accepted > 0,
        "CPU MTP active drafting expected, got proposed={proposed} accepted={accepted}"
    );
    drop(sess_mtp);

    model.set_mtp_draft_depth(0);
    assert_eq!(
        model.session(64).expect("CPU K=0 session").draft_counts(),
        None
    );

    // CPU Off/Ngram preserves stock setter forwarding (does not gate CPU).
    for spec in [SpeculationMode::Off, SpeculationMode::Ngram] {
        let mut m = Model::load_on_configured(
            gguf.path(),
            Device::Cpu(CpuKernel::Scalar),
            LoadOptions {
                speculation: Some(spec),
                ..Default::default()
            },
        )
        .expect("load CPU explicit mode");
        assert_eq!(m.speculation_mode(), spec);
        assert_eq!(m.session(64).unwrap().draft_counts(), None);
        m.set_mtp_draft_depth(2);
        assert_eq!(m.session(64).unwrap().draft_counts(), Some((0, 0)));
    }
}
