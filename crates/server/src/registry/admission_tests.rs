use super::*;
use crate::registry::RegistryConfig;
use inference_engine::{GenerationOptions, json};
use std::{
    env, fs,
    path::PathBuf,
    process,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

pub(super) fn build_tiny_model(tag: &str, seed_init: u64) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("inference-r7c-{}-{}-{tag}", process::id(), id));
    fs::create_dir_all(&dir).unwrap();
    let (vocab, width, hidden, hq, hkv, hd) = (260usize, 64usize, 64usize, 2usize, 1usize, 32usize);
    let mut vocab_entries = Vec::with_capacity(256);
    for b in 0u16..=255 {
        let mut special = 0x100u32;
        let ch = (0u16..=255)
            .find_map(|byte| {
                let p = matches!(byte as u8, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
                if byte == b {
                    Some(char::from_u32(if p { u32::from(byte) } else { special }).unwrap())
                } else {
                    if !p {
                        special += 1;
                    }
                    None
                }
            })
            .unwrap();
        vocab_entries.push(format!("{}:{b}", json::quote(&ch.to_string())));
    }
    fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[{{"id":256,"content":"<|endoftext|>","special":true}},{{"id":257,"content":"<|im_start|>","special":true}},{{"id":258,"content":"<|im_end|>","special":true}}],"pre_tokenizer":{{"type":"Split","pattern":{{"Regex":"(?i:'s)|\\p{{N}}|"}}}}}}"#,
            vocab_entries.join(",")
        ),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>"}"#,
    )
    .unwrap();
    fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"nanbeige","vocab_size":{vocab},"hidden_size":{width},"intermediate_size":{hidden},"num_hidden_layers":1,"num_attention_heads":{hq},"num_key_value_heads":{hkv},"head_dim":{hd},"rope_theta":10000.0,"rms_norm_eps":1e-6,"max_position_embeddings":128,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    let mut payload = Vec::new();
    let mut hdrs = Vec::new();
    let mut seed = seed_init;
    let mut add = |name: &str, shape: &[usize]| {
        let count: usize = shape.iter().product();
        let start = payload.len();
        for _ in 0..count {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            payload.extend_from_slice(&((u * 2.0 - 1.0) * 0.05).to_le_bytes());
        }
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        hdrs.push(format!(
            r#"{}:{{"dtype":"F32","shape":[{}],"data_offsets":[{start},{}]}}"#,
            json::quote(name),
            sh.join(","),
            payload.len()
        ));
    };
    add("model.embed_tokens.weight", &[vocab, width]);
    add("model.norm.weight", &[width]);
    add("model.layers.0.input_layernorm.weight", &[width]);
    add("model.layers.0.post_attention_layernorm.weight", &[width]);
    add("model.layers.0.self_attn.q_proj.weight", &[hq * hd, width]);
    add("model.layers.0.self_attn.k_proj.weight", &[hkv * hd, width]);
    add("model.layers.0.self_attn.v_proj.weight", &[hkv * hd, width]);
    add("model.layers.0.self_attn.o_proj.weight", &[width, hq * hd]);
    add("model.layers.0.mlp.gate_proj.weight", &[hidden, width]);
    add("model.layers.0.mlp.up_proj.weight", &[hidden, width]);
    add("model.layers.0.mlp.down_proj.weight", &[width, hidden]);
    let header = format!("{{{}}}", hdrs.join(","));
    let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
    dir
}

pub(super) fn dir_bytes(dir: &std::path::Path) -> usize {
    fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len() as usize)
        .sum()
}

pub(super) fn gen_opts() -> GenerationOptions {
    GenerationOptions {
        max_new_tokens: 4,
        ..Default::default()
    }
}

pub(super) fn add_model(reg: &mut ModelRegistry, id: &str, path: &std::path::Path) {
    reg.register(ModelSpec {
        id: id.into(),
        path: path.to_path_buf(),
        context: Some(64),
    })
    .unwrap();
}

#[test]
fn r7a_pre_evicts_idle_resident_before_loader_and_preserves_feasible_pair() {
    let dir_a = build_tiny_model("pre-a", 0x1111_0001);
    let dir_b = build_tiny_model("pre-b", 0x2222_0002);
    let one_size = dir_bytes(&dir_a);
    let cap_one = one_size + one_size / 2;

    // 1. Tight 1-model budget (explicit CPU: max_vram_bytes = Some(0)):
    //    alpha MUST be dropped BEFORE beta's loader executes!
    let watched: Arc<Mutex<Option<Weak<Model>>>> = Arc::new(Mutex::new(None));
    let alpha_alive_at_loader_entry = Arc::new(AtomicUsize::new(99));
    let w = Arc::clone(&watched);
    let obs = Arc::clone(&alpha_alive_at_loader_entry);
    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: Some(0),
            max_host_bytes: Some(cap_one),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |path| {
            if let Some(weak) = w.lock().unwrap().as_ref() {
                obs.store(weak.strong_count(), Ordering::SeqCst);
            }
            Model::load(path)
        },
    );
    add_model(&mut reg, "alpha", &dir_a);
    add_model(&mut reg, "beta", &dir_b);

    let h_a = reg.acquire("alpha").unwrap();
    let weak_a = Arc::downgrade(&h_a.model);
    drop(h_a);
    assert_eq!(weak_a.strong_count(), 1);
    *watched.lock().unwrap() = Some(weak_a.clone());

    let h_b = reg.acquire("beta").unwrap();
    assert_eq!(
        alpha_alive_at_loader_entry.load(Ordering::SeqCst),
        0,
        "R-7(a): idle alpha must be evicted before loader allocates beta"
    );
    assert_eq!(weak_a.strong_count(), 0);
    assert_eq!(reg.evictions, 1);
    assert_eq!(reg.active_id(), Some("beta"));
    assert_eq!(reg.charge().host, one_size);
    drop(h_b);

    // 2. Feasible pair budget (3 * one_size): alpha MUST stay resident when beta loads!
    let mut reg2 = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: Some(0),
            max_host_bytes: Some(3 * one_size),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        |p| Model::load(p),
    );
    add_model(&mut reg2, "alpha", &dir_a);
    add_model(&mut reg2, "beta", &dir_b);
    let h_a2 = reg2.acquire("alpha").unwrap();
    let weak_a2 = Arc::downgrade(&h_a2.model);
    drop(h_a2);
    let _h_b2 = reg2.acquire("beta").unwrap();
    assert_eq!(weak_a2.strong_count(), 1);
    assert_eq!(reg2.evictions, 0);
    assert_eq!(reg2.charge().host, 2 * one_size);

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn r7a_rejects_provably_infeasible_503_and_409_before_loader_without_partial_eviction() {
    let dir_a = build_tiny_model("inf-a", 0x3333_0003);
    let dir_b = build_tiny_model("inf-b", 0x4444_0004);
    let dir_c = build_tiny_model("inf-c", 0x5555_0005);
    let one_size = dir_bytes(&dir_a);

    // 1. Provably infeasible 503 alone (combined cap = 1024 + 0 < one_size): 0 loader calls!
    let calls_503 = Arc::new(AtomicUsize::new(0));
    let c503 = Arc::clone(&calls_503);
    let mut reg_small = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: Some(0),
            max_host_bytes: Some(1024),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |p| {
            c503.fetch_add(1, Ordering::SeqCst);
            Model::load(p)
        },
    );
    add_model(&mut reg_small, "alpha", &dir_a);
    let err = reg_small.ensure_loaded("alpha").err().expect("503");
    assert!(err.json().contains("budget_exceeded"));
    assert_eq!(
        calls_503.load(Ordering::SeqCst),
        0,
        "R-7(a): provably infeasible 503 must reject before loader runs"
    );

    // 2. Pinned gamma + idle alpha, cap fits 2 models (alpha + gamma) NOT 2 pinned?
    //    Use cap = 1.5 * one_size? No: to have BOTH idle alpha AND pinned gamma loaded
    //    simultaneously, make gamma + alpha fit in cap = 2.5 * one_size, and make beta's
    //    estimated_bytes larger (2 * one_size > 2.5 - 1 = 1.5 * one_size) so gamma (pinned)
    //    + beta = 3 * one_size > 2.5 * one_size (impossible even if idle alpha is evicted!).
    let pad = dir_b.join("extra.bin");
    fs::write(&pad, vec![0u8; one_size]).unwrap();
    let beta_size = dir_bytes(&dir_b);
    let cap = 2 * one_size + one_size / 2;
    assert!(2 * one_size <= cap);
    assert!(one_size + beta_size > cap);
    assert!(beta_size <= cap);

    let calls_409 = Arc::new(AtomicUsize::new(0));
    let c409 = Arc::clone(&calls_409);
    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: Some(0),
            max_host_bytes: Some(cap),
            idle_ttl: Some(Duration::from_secs(60)),
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |p| {
            c409.fetch_add(1, Ordering::SeqCst);
            Model::load(p)
        },
    );
    add_model(&mut reg, "alpha", &dir_a);
    add_model(&mut reg, "gamma", &dir_c);
    add_model(&mut reg, "beta", &dir_b);

    let h_a = reg.acquire("alpha").unwrap();
    let weak_a = Arc::downgrade(&h_a.model);
    drop(h_a);
    let h_g = reg.acquire("gamma").unwrap();
    let weak_g = Arc::downgrade(&h_g.model);
    reg.pin("gamma").unwrap();
    drop(h_g);
    assert_eq!(calls_409.load(Ordering::SeqCst), 2);

    // Request beta: pinned gamma + beta > cap -> MUST reject 409 with 0 loader calls
    // AND 0 partial eviction of idle alpha!
    let err409 = reg.ensure_loaded("beta").err().expect("409");
    assert!(err409.json().contains("memory_pinned"));
    assert_eq!(
        calls_409.load(Ordering::SeqCst),
        2,
        "R-7(a): provably pinned-blocked switch must reject before loader runs"
    );
    assert_eq!(
        weak_a.strong_count(),
        1,
        "R-7(a): must not partially evict idle alpha on impossible request"
    );
    assert_eq!(weak_g.strong_count(), 1);
    assert_eq!(reg.evictions, 0);

    // Unpin gamma -> now beta fits by evicting both idle residents cleanly before loading beta.
    reg.unpin("gamma");
    reg.ensure_loaded("beta").unwrap();
    assert_eq!(weak_a.strong_count(), 0);
    assert_eq!(weak_g.strong_count(), 0);
    assert_eq!(reg.evictions, 2);
    assert_eq!(calls_409.load(Ordering::SeqCst), 3);

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
    let _ = fs::remove_dir_all(&dir_c);
}

#[test]
fn r7a_loader_failure_after_planned_eviction_and_r7c_allow_session_rollback() {
    let dir_a = build_tiny_model("fail-a", 0x6666_0006);
    let dir_b = build_tiny_model("fail-b", 0x7777_0007);
    let one_size = dir_bytes(&dir_a);
    let fail_next = Arc::new(AtomicBool::new(false));
    let fn_flag = Arc::clone(&fail_next);

    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: Some(0),
            max_host_bytes: Some(one_size + one_size / 2),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |p| {
            if fn_flag.swap(false, Ordering::SeqCst) {
                return Err(Error::Invalid("simulated loader failure".into()));
            }
            Model::load(p)
        },
    );
    add_model(&mut reg, "alpha", &dir_a);
    add_model(&mut reg, "beta", &dir_b);

    // Load alpha, let it become idle, then fail loading beta after planned pre-eviction.
    let h_a = reg.acquire("alpha").unwrap();
    let weak_a = Arc::downgrade(&h_a.model);
    drop(h_a);
    fail_next.store(true, Ordering::SeqCst);
    assert!(reg.ensure_loaded("beta").is_err());
    assert_eq!(weak_a.strong_count(), 0);
    assert_eq!(reg.evictions, 1);
    assert_eq!(reg.active_id(), None);
    assert_eq!(reg.charge().total(), 0);

    // Reload alpha cleanly and test R-7(c) allow_session rollback of retained on failure.
    reg.ensure_loaded("alpha").unwrap();
    reg.entries
        .get_mut("alpha")
        .unwrap()
        .loaded
        .as_mut()
        .unwrap()
        .retained = 4096;
    let huge = WorkspaceMemory {
        host: usize::MAX / 2,
        device: 2048,
    };
    let err = reg.allow_session("alpha", huge).unwrap_err();
    assert!(err.json().contains("budget_exceeded"));
    assert_eq!(
        reg.entries["alpha"].loaded.as_ref().unwrap().retained,
        4096,
        "R-7(c): failed allow_session must roll back retained workspace accounting"
    );

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn r7a_uncertain_tier_avoids_partial_eviction_and_beyond_vram_pre_evicts_idle() {
    let dir_a = build_tiny_model("unc-a", 0x8888_0008);
    let dir_b = build_tiny_model("unc-b", 0x9999_0009);
    let dir_c = build_tiny_model("unc-c", 0xaaaa_000a);
    let one_size = dir_bytes(&dir_a);
    fs::write(dir_b.join("extra.bin"), vec![0u8; one_size]).unwrap();
    let beta_size = dir_bytes(&dir_b);
    let cap = 2 * one_size + one_size / 2;

    // 1. Uncertain tier (max_vram_bytes = None): pinned gamma + idle alpha, beta needs > free host.
    //    Pre-load MUST NOT partially evict idle alpha; post-load install() rejects 409 cleanly.
    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: None,
            max_host_bytes: Some(cap),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        |p| Model::load(p),
    );
    add_model(&mut reg, "alpha", &dir_a);
    add_model(&mut reg, "gamma", &dir_c);
    add_model(&mut reg, "beta", &dir_b);
    let ha = reg.acquire("alpha").unwrap();
    let weak_a = Arc::downgrade(&ha.model);
    drop(ha);
    let hg = reg.acquire("gamma").unwrap();
    reg.pin("gamma").unwrap();
    drop(hg);
    assert!(
        reg.ensure_loaded("beta")
            .err()
            .unwrap()
            .json()
            .contains("memory_pinned")
    );
    assert_eq!(weak_a.strong_count(), 1);
    assert_eq!(reg.evictions, 0);

    // 2. Beyond-VRAM style caps (est > max_vram_bytes, est <= max_host + max_vram):
    //    idle alpha MUST be pre-evicted before loading beta!
    let watched: Arc<Mutex<Option<Weak<Model>>>> = Arc::new(Mutex::new(None));
    let alive_at_load = Arc::new(AtomicUsize::new(99));
    let w = Arc::clone(&watched);
    let obs = Arc::clone(&alive_at_load);
    let mut reg2 = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: Some(one_size),
            max_host_bytes: Some(beta_size + one_size / 2),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |p| {
            if let Some(weak) = w.lock().unwrap().as_ref() {
                obs.store(weak.strong_count(), Ordering::SeqCst);
            }
            Model::load(p)
        },
    );
    add_model(&mut reg2, "alpha", &dir_a);
    add_model(&mut reg2, "beta", &dir_b);
    let ha2 = reg2.acquire("alpha").unwrap();
    let weak_a2 = Arc::downgrade(&ha2.model);
    drop(ha2);
    // Simulate alpha occupying the VRAM cap (GPU resident) before a beyond-VRAM switch.
    let loaded_a2 = reg2
        .entries
        .get_mut("alpha")
        .unwrap()
        .loaded
        .as_mut()
        .unwrap();
    loaded_a2.vram_bytes = one_size;
    loaded_a2.host_bytes = 0;
    *watched.lock().unwrap() = Some(weak_a2.clone());
    reg2.ensure_loaded("beta").unwrap();
    assert_eq!(alive_at_load.load(Ordering::SeqCst), 0);
    assert_eq!(weak_a2.strong_count(), 0);
    assert_eq!(reg2.evictions, 1);

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
    let _ = fs::remove_dir_all(&dir_c);
}
