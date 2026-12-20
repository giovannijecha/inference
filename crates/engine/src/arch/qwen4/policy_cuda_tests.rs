//! CUDA-feature synthetic admission ledger and end-to-end GPU route, setter,
//! conversation, and SSD prefix cache isolation tests for Qwen4 policy.

use super::{
    admission::plan_qwen4_admission,
    admission_tests::qwen4_scale_config,
    gguf_fixture::{FAVORED_TOKEN, TempGguf, build_synthetic_qwen4_gguf},
    policy::resolve_cuda_speculation_policy,
    weights_cuda::execution_key,
};
use crate::{
    CudaCompute, Device, GenerationOptions, LoadOptions, Model, SamplingOptions, SpeculationMode,
    runtime::{
        kv::{KvPrecision, SparseKvTier},
        placement::{planner::PlacementPlan, window::DRIVER_HEADROOM},
        sampling::Sampler,
    },
};

#[test]
fn qwen4_balanced_implicit_off_admission_and_ssd_namespace_ledger() {
    const MIB: usize = 1 << 20;
    const LATE_ALLOCATIONS: usize = 128 << 20;

    let (cfg, specs) = qwen4_scale_config();

    let free_vram = 8_300 * MIB;
    let base_alloc = 2_700 * MIB;
    let avail_host = 26_000 * MIB;

    let (m_imp, d_imp) = resolve_cuda_speculation_policy(true, true, None, None).unwrap();
    let (m_off, d_off) =
        resolve_cuda_speculation_policy(true, true, Some(SpeculationMode::Off), None).unwrap();
    let (m_mtp, d_mtp) =
        resolve_cuda_speculation_policy(true, true, Some(SpeculationMode::Mtp), None).unwrap();
    assert_eq!((m_imp, d_imp), (SpeculationMode::Off, 0));
    assert_eq!((m_off, d_off), (SpeculationMode::Off, 0));
    assert_eq!((m_mtp, d_mtp), (SpeculationMode::Mtp, 2));

    let plan_for = |opts: &LoadOptions, mtp_enabled: bool| {
        plan_qwen4_admission(
            &cfg,
            &specs,
            true,
            KvPrecision::Q4_0,
            mtp_enabled,
            opts,
            free_vram,
            base_alloc,
            avail_host,
        )
        .unwrap()
    };

    let dec_imp = plan_for(
        &LoadOptions {
            context: Some(2048),
            ..Default::default()
        },
        d_imp > 0,
    );
    let dec_off = plan_for(
        &LoadOptions {
            context: Some(2048),
            speculation: Some(SpeculationMode::Off),
            ..Default::default()
        },
        d_off > 0,
    );
    let dec_mtp = plan_for(
        &LoadOptions {
            context: Some(2048),
            speculation: Some(SpeculationMode::Mtp),
            ..Default::default()
        },
        d_mtp > 0,
    );

    assert_eq!(dec_imp.kv_tier, SparseKvTier::Vram);
    assert_eq!(dec_imp.workspace_bytes, dec_off.workspace_bytes);
    assert_eq!(dec_imp.planned_kv_vram_bytes, dec_off.planned_kv_vram_bytes);

    let extract = |plan: &PlacementPlan| match plan {
        PlacementPlan::MoeOffload {
            kv_precision,
            gpu_slots_per_layer,
            ram_slots_per_layer,
            gpu_cache_bytes,
            host_ram_bytes,
            disk_backed,
            ..
        } => (
            *kv_precision,
            gpu_slots_per_layer.clone(),
            ram_slots_per_layer.clone(),
            *gpu_cache_bytes,
            *host_ram_bytes,
            *disk_backed,
        ),
        PlacementPlan::Resident { .. } => unreachable!("41-layer Qwen4 exceeds 8.3 GiB"),
    };
    let (kv_imp, g_imp, r_imp, gbytes_imp, hbytes_imp, disk_imp) = extract(&dec_imp.plan);
    let (kv_off, g_off, r_off, gbytes_off, hbytes_off, disk_off) = extract(&dec_off.plan);
    let (kv_mtp, g_mtp, r_mtp, gbytes_mtp, hbytes_mtp, disk_mtp) = extract(&dec_mtp.plan);

    assert_eq!(kv_imp, KvPrecision::Q4_0);
    assert_eq!(kv_off, KvPrecision::Q4_0);
    assert_eq!(kv_mtp, KvPrecision::Q4_0);
    assert!(!disk_imp && !disk_off && !disk_mtp);
    assert_eq!(
        (g_imp.as_slice(), r_imp.as_slice()),
        (g_off.as_slice(), r_off.as_slice())
    );
    assert_eq!((gbytes_imp, hbytes_imp), (gbytes_off, hbytes_off));

    assert!(dec_imp.workspace_bytes < dec_mtp.workspace_bytes);
    let sum_g_imp: usize = g_imp.iter().sum();
    let sum_g_mtp: usize = g_mtp.iter().sum();
    assert!(sum_g_imp > sum_g_mtp);
    assert_eq!(execution_key(&g_imp, &r_imp), execution_key(&g_off, &r_off));
    assert_ne!(execution_key(&g_imp, &r_imp), execution_key(&g_mtp, &r_mtp));

    for (label, dec, gbytes) in [("off", &dec_imp, gbytes_imp), ("mtp", &dec_mtp, gbytes_mtp)] {
        let rem =
            free_vram.saturating_sub(gbytes + dec.workspace_bytes + dec.planned_kv_vram_bytes);
        assert!(
            rem >= DRIVER_HEADROOM + LATE_ALLOCATIONS,
            "{label}: remaining {} MiB below reserve",
            rem >> 20
        );
    }
    eprintln!(
        "QWEN4_LEDGER off: ws={}MiB kv={}MiB gpu_cache={}MiB host_ram={}MiB avg_gpu={}/256 | mtp: ws={}MiB kv={}MiB gpu_cache={}MiB host_ram={}MiB avg_gpu={}/256",
        dec_imp.workspace_bytes >> 20,
        dec_imp.planned_kv_vram_bytes >> 20,
        gbytes_imp >> 20,
        hbytes_imp >> 20,
        sum_g_imp / 41,
        dec_mtp.workspace_bytes >> 20,
        dec_mtp.planned_kv_vram_bytes >> 20,
        gbytes_mtp >> 20,
        hbytes_mtp >> 20,
        sum_g_mtp / 41,
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_qwen4_policy_end_to_end_routes_status_setter_and_ssd_cache() {
    let gguf = TempGguf::write("cuda_e2e", &build_synthetic_qwen4_gguf(true));
    let cache_dir =
        std::env::temp_dir().join(format!("inference_qwen4_policy_ssd_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let dev_bal = Device::Cuda {
        ordinal: 0,
        compute: CudaCompute::Balanced,
    };
    let dev_strict = Device::Cuda {
        ordinal: 0,
        compute: CudaCompute::F32,
    };
    let prompt: Vec<u32> = (1..=32).collect();
    let ssd_prompt: Vec<u32> = (0..1024).map(|i| (i % 200 + 1) as u32).collect();
    let mut ssd_probe = ssd_prompt.clone();
    ssd_probe.extend_from_slice(&[5, 6, 7, 8]);
    let ssd_ctx = 1152;

    // 1. Implicit balanced -> Off, no native MTP2, no drafting, setter stays Off.
    let mut m_imp = Model::load_on_configured(
        gguf.path(),
        dev_bal,
        LoadOptions {
            context: Some(ssd_ctx),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .expect("load implicit balanced");
    assert_eq!(m_imp.speculation_mode(), SpeculationMode::Off);
    assert!(!m_imp.placement().contains("native MTP2"));

    let gen_imp = m_imp
        .generate_ids(&prompt, 6, 64, |_| {})
        .expect("implicit greedy");
    assert_eq!(gen_imp.tokens.len(), 6);
    assert!(gen_imp.tokens.iter().all(|&t| t == FAVORED_TOKEN));

    // Direct Session::step matches generate_ids.
    let mut s_step = m_imp.session(64).expect("direct step session");
    assert_eq!(s_step.draft_counts(), None);
    let mut next = crate::runtime::sampling::argmax(s_step.prefill(&prompt).expect("prefill"));
    let mut step_toks = vec![next];
    for _ in 1..6 {
        next = crate::runtime::sampling::argmax(s_step.step(next).expect("step"));
        step_toks.push(next);
    }
    assert_eq!(step_toks, gen_imp.tokens);
    drop(s_step);

    // Save >= 1024-token prefix to persistent SSD cache from implicit balanced model.
    let mut s_ssd = m_imp.session(ssd_ctx).expect("ssd save session");
    s_ssd.prefill(&ssd_prompt).expect("ssd prefill");
    s_ssd.save_prefix(&ssd_prompt).expect("save SSD prefix");
    drop(s_ssd);

    // Sampled generation and Conversation turn both run target-only.
    let samp_imp = m_imp
        .generate_ids_with(
            &prompt[..4],
            GenerationOptions {
                max_new_tokens: 4,
                sampling: SamplingOptions {
                    temperature: 0.7,
                    top_k: 16,
                    top_p: 0.95,
                    seed: 42,
                },
            },
            64,
            |_| {},
        )
        .expect("implicit sampled");
    assert_eq!(samp_imp.tokens.len(), 4);
    let mut conv = m_imp.conversation(64, None).expect("conversation");
    let turn = conv
        .reply(
            "hi",
            GenerationOptions {
                max_new_tokens: 4,
                ..Default::default()
            },
            |_| Ok(()),
        )
        .expect("conversation reply");
    assert_eq!(turn.tokens.len(), 4);
    drop(conv);

    m_imp.set_mtp_draft_depth(2);
    assert_eq!(m_imp.session(64).unwrap().draft_counts(), None);
    drop(m_imp);

    // 2. Explicit Off matches status, greedy output, and SSD namespace.
    let m_off = Model::load_on_configured(
        gguf.path(),
        dev_bal,
        LoadOptions {
            context: Some(ssd_ctx),
            speculation: Some(SpeculationMode::Off),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .expect("load explicit Off");
    assert_eq!(m_off.speculation_mode(), SpeculationMode::Off);
    assert!(!m_off.placement().contains("native MTP2"));
    let mut s_off = m_off.session(ssd_ctx).expect("explicit Off session");
    assert_eq!(s_off.draft_counts(), None);
    assert_eq!(s_off.prefill_cached(&ssd_probe).expect("SSD hit"), 1024);
    drop(s_off);
    assert_eq!(
        m_off.generate_ids(&prompt, 6, 64, |_| {}).unwrap().tokens,
        gen_imp.tokens
    );
    drop(m_off);

    let check_active_mtp = |model: &mut Model, label: &str| {
        let mut sess = model.session(64).expect(label);
        let mut sampler = Sampler::new(SamplingOptions::default(), model.tokenizer().vocab_size())
            .expect("sampler");
        let mut tok = sess
            .select_with_tokenizer(&prompt[..4], &mut sampler, model.tokenizer())
            .expect(label);
        for _ in 0..6 {
            tok = sess
                .select_with_tokenizer(std::slice::from_ref(&tok), &mut sampler, model.tokenizer())
                .expect(label);
        }
        let (proposed, accepted) = sess.draft_counts().expect(label);
        assert!(
            proposed > 0 && accepted > 0,
            "{label}: expected active drafts & accepts, got proposed={proposed} accepted={accepted}"
        );
    };

    // 3. Explicit Mtp opts in, isolates SSD namespace, and toggles via setter.
    let mut m_mtp = Model::load_on_configured(
        gguf.path(),
        dev_bal,
        LoadOptions {
            context: Some(ssd_ctx),
            speculation: Some(SpeculationMode::Mtp),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .expect("load explicit Mtp");
    assert_eq!(m_mtp.speculation_mode(), SpeculationMode::Mtp);
    assert!(m_mtp.placement().contains("native MTP2"));
    assert_eq!(
        m_mtp
            .session(ssd_ctx)
            .unwrap()
            .prefill_cached(&ssd_probe)
            .unwrap(),
        0
    );
    check_active_mtp(&mut m_mtp, "explicit Mtp");
    m_mtp.set_mtp_draft_depth(0);
    assert_eq!(m_mtp.session(64).unwrap().draft_counts(), None);
    m_mtp.set_mtp_draft_depth(2);
    check_active_mtp(&mut m_mtp, "explicit Mtp re-enabled");
    drop(m_mtp);

    // 4. Explicit Auto and explicit mtp_depth=2 opt in cleanly.
    for (label, opts) in [
        (
            "explicit Auto",
            LoadOptions {
                context: Some(64),
                speculation: Some(SpeculationMode::Auto),
                ..Default::default()
            },
        ),
        (
            "explicit mtp_depth=2",
            LoadOptions {
                context: Some(64),
                mtp_depth: Some(2),
                ..Default::default()
            },
        ),
    ] {
        let mut m = Model::load_on_configured(gguf.path(), dev_bal, opts).expect(label);
        assert_eq!(m.speculation_mode(), SpeculationMode::Auto, "{label}");
        assert!(m.placement().contains("native MTP2"), "{label}");
        check_active_mtp(&mut m, label);
        m.set_mtp_draft_depth(0);
        assert_eq!(m.session(64).unwrap().draft_counts(), None, "{label} K=0");
        m.set_mtp_draft_depth(2);
        check_active_mtp(&mut m, label);
    }

    // 5. Explicit mtp_depth=0 preserves Auto + setter; explicit Ngram keeps MTP off.
    let mut m_d0 = Model::load_on_configured(
        gguf.path(),
        dev_bal,
        LoadOptions {
            context: Some(64),
            mtp_depth: Some(0),
            ..Default::default()
        },
    )
    .expect("explicit mtp_depth=0");
    assert_eq!(m_d0.speculation_mode(), SpeculationMode::Auto);
    assert!(!m_d0.placement().contains("native MTP2"));
    assert_eq!(m_d0.session(64).unwrap().draft_counts(), None);
    m_d0.set_mtp_draft_depth(2);
    check_active_mtp(&mut m_d0, "mtp_depth=0 -> setter 2");
    drop(m_d0);

    let mut m_ng = Model::load_on_configured(
        gguf.path(),
        dev_bal,
        LoadOptions {
            context: Some(64),
            speculation: Some(SpeculationMode::Ngram),
            ..Default::default()
        },
    )
    .expect("explicit Ngram");
    assert_eq!(m_ng.speculation_mode(), SpeculationMode::Ngram);
    assert!(!m_ng.placement().contains("native MTP2"));
    m_ng.set_mtp_draft_depth(2);
    assert_eq!(m_ng.session(64).unwrap().draft_counts(), None);
    drop(m_ng);

    // 6. Balanced contradictions fail before weight upload (distinguishing
    //    context init from persistent weight allocation).
    let ctx_probe = crate::cuda::Cuda::open(0, CudaCompute::Balanced).expect("open CUDA probe");
    let free_before_conflict = ctx_probe.memory().unwrap().free;
    for (spec, depth) in [
        (SpeculationMode::Off, 2),
        (SpeculationMode::Ngram, 1),
        (SpeculationMode::Mtp, 0),
    ] {
        let err = Model::load_on_configured(
            gguf.path(),
            dev_bal,
            LoadOptions {
                context: Some(64),
                speculation: Some(spec),
                mtp_depth: Some(depth),
                ..Default::default()
            },
        );
        assert!(
            err.is_err(),
            "expected conflict error for ({spec:?}, {depth})"
        );
    }
    let free_after_conflict = ctx_probe.memory().unwrap().free;
    assert_eq!(free_before_conflict, free_after_conflict);
    drop(ctx_probe);

    // 7. Service-equivalent options (serve.rs:64-75) resolve to Off on balanced.
    let svc_opts = LoadOptions {
        context: Some(64),
        disk_cache_dir: Some(cache_dir.clone()),
        disk_cache_mib: Some(64),
        max_batch: Some(1),
        ..LoadOptions::default()
    }
    .with_service_limits(2 << 30, 2 << 30);
    let mut m_svc = Model::load_on_configured(gguf.path(), dev_bal, svc_opts).expect("serve opts");
    assert_eq!(m_svc.speculation_mode(), SpeculationMode::Off);
    assert!(!m_svc.placement().contains("native MTP2"));
    assert_eq!(m_svc.session(64).unwrap().draft_counts(), None);
    m_svc.set_mtp_draft_depth(2);
    assert_eq!(m_svc.session(64).unwrap().draft_counts(), None);
    drop(m_svc);

    // 8. Unaffected Qwen4 CUDA strict keeps stock defaults, explicit combos, and setter.
    let mut m_strict = Model::load_on_configured(
        gguf.path(),
        dev_strict,
        LoadOptions {
            context: Some(64),
            ..Default::default()
        },
    )
    .expect("load Qwen4 CUDA strict");
    assert_eq!(m_strict.speculation_mode(), SpeculationMode::Auto);
    assert!(m_strict.placement().contains("native MTP2"));
    check_active_mtp(&mut m_strict, "strict default");
    drop(m_strict);

    for (spec, depth, expect_counts) in [
        (SpeculationMode::Off, 2, Some((0, 0))),
        (SpeculationMode::Ngram, 1, Some((0, 0))),
        (SpeculationMode::Mtp, 0, None),
    ] {
        let m = Model::load_on_configured(
            gguf.path(),
            dev_strict,
            LoadOptions {
                context: Some(64),
                speculation: Some(spec),
                mtp_depth: Some(depth),
                ..Default::default()
            },
        )
        .expect("strict preserves stock explicit combos");
        assert_eq!(m.speculation_mode(), spec);
        assert_eq!(m.session(64).unwrap().draft_counts(), expect_counts);
    }
    for spec in [SpeculationMode::Off, SpeculationMode::Ngram] {
        let mut m = Model::load_on_configured(
            gguf.path(),
            dev_strict,
            LoadOptions {
                context: Some(64),
                speculation: Some(spec),
                ..Default::default()
            },
        )
        .expect("strict Off/Ngram");
        assert_eq!(m.session(64).unwrap().draft_counts(), None);
        m.set_mtp_draft_depth(2);
        assert_eq!(m.session(64).unwrap().draft_counts(), Some((0, 0)));
    }

    // Verify stale target-only SSD entry remained intact after MTP miss.
    let m_recheck = Model::load_on_configured(
        gguf.path(),
        dev_bal,
        LoadOptions {
            context: Some(ssd_ctx),
            disk_cache_dir: Some(cache_dir.clone()),
            disk_cache_mib: Some(64),
            ..Default::default()
        },
    )
    .expect("reload implicit balanced");
    assert_eq!(
        m_recheck
            .session(ssd_ctx)
            .unwrap()
            .prefill_cached(&ssd_probe)
            .unwrap(),
        1024
    );
    drop(m_recheck);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
