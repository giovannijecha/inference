use super::*;
use crate::Server;
use crate::registry::{
    ObservedFootprint, RegistryConfig,
    admission::tests::{add_model, build_tiny_model, dir_bytes, gen_opts},
};
use inference_engine::{Error, Model, WorkspaceMemory};
use std::{
    fs,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

const MIB: usize = 1024 * 1024;

fn set_ledger(
    reg: &mut ModelRegistry,
    id: &str,
    host: usize,
    vram: usize,
    shared: WorkspaceMemory,
) {
    let loaded = reg.entries.get_mut(id).unwrap().loaded.as_mut().unwrap();
    loaded.host_bytes = host;
    loaded.vram_bytes = vram;
    loaded.shared = shared;
    loaded.retained = 0;
    loaded.allocated_workspace = 0;
}

#[test]
fn r7c1_case_a_proven_combined_shortage_pre_evicts_idle_before_loader() {
    let dir_p = build_tiny_model("r7c1-a-pin", 0x1010_0001);
    let dir_i = build_tiny_model("r7c1-a-idle", 0x1010_0002);
    let dir_i2 = build_tiny_model("r7c1-a-idle2", 0x1010_0003);
    let dir_n = build_tiny_model("r7c1-a-new", 0x1010_0004);

    // Exact Case A arithmetic counterexample:
    // Caps H=64 MiB, V=128 MiB (combined 192 MiB).
    // Pinned P=(10,50), Idle I=(10,50) => charge=(20,100), total=120 MiB.
    // Incoming cold N est=90 MiB => pinned+est=150 <= 192 (no early 409),
    // total+est=210 > 192 (proven shortage >= 18 MiB).
    let watched: Arc<Mutex<Vec<Weak<Model>>>> = Arc::new(Mutex::new(Vec::new()));
    let observed_counts: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    let loader_calls = Arc::new(AtomicUsize::new(0));
    let w = Arc::clone(&watched);
    let obs = Arc::clone(&observed_counts);
    let calls = Arc::clone(&loader_calls);

    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_host_bytes: Some(64 * MIB),
            max_vram_bytes: Some(128 * MIB),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |p| {
            calls.fetch_add(1, Ordering::SeqCst);
            let counts: Vec<usize> = w.lock().unwrap().iter().map(Weak::strong_count).collect();
            *obs.lock().unwrap() = counts;
            Model::load(p)
        },
    );
    add_model(&mut reg, "pinned", &dir_p);
    add_model(&mut reg, "idle", &dir_i);
    add_model(&mut reg, "newcomer", &dir_n);

    // Load pinned and idle residents, set exact synthetic ledger charges, pin via pin() only.
    let hp = reg.acquire("pinned").unwrap();
    let weak_p = Arc::downgrade(&hp.model);
    drop(hp);
    reg.pin("pinned").unwrap();
    set_ledger(
        &mut reg,
        "pinned",
        10 * MIB,
        50 * MIB,
        WorkspaceMemory::default(),
    );

    let hi = reg.acquire("idle").unwrap();
    let weak_i = Arc::downgrade(&hi.model);
    drop(hi);
    set_ledger(
        &mut reg,
        "idle",
        10 * MIB,
        50 * MIB,
        WorkspaceMemory::default(),
    );

    reg.entries.get_mut("newcomer").unwrap().estimated_bytes = 90 * MIB;
    reg.entries.get_mut("newcomer").unwrap().last_footprint = None;
    assert_eq!(reg.charge().host, 20 * MIB);
    assert_eq!(reg.charge().device, 100 * MIB);

    *watched.lock().unwrap() = vec![weak_p.clone(), weak_i.clone()];
    let before_calls = loader_calls.load(Ordering::SeqCst);
    // Loader runs on CPU so install() rejects host=90 > 64; verify loader-entry state directly.
    let _ = reg.ensure_loaded("newcomer");
    assert_eq!(loader_calls.load(Ordering::SeqCst), before_calls + 1);
    let at_entry = observed_counts.lock().unwrap().clone();
    assert_eq!(
        at_entry,
        vec![1, 0],
        "Case A: pinned must stay alive (1) and idle MUST be evicted (0) before loader enters"
    );
    assert_eq!(weak_p.strong_count(), 1);
    assert_eq!(weak_i.strong_count(), 0);
    assert_eq!(reg.evictions, 1);
    // Confirm a real split H=30, V=60 fits alongside pinned (10,50) => (40,110) <= (64,128).
    reg.reclaim_for(
        WorkspaceMemory {
            host: 30 * MIB,
            device: 60 * MIB,
        },
        0,
        None,
    )
    .expect("real split (30,60) fits after idle eviction");

    // Second check: two idle victims (oldest (10,50) + newer (5,10)) + pinned (10,50), total=135,
    // incoming cold est=90 => combined 225 > 192. Only oldest idle (60) is needed for combined
    // shortage (135-60+90=165 <= 192); newer idle must NOT be speculatively evicted when pinned
    // blocks the uncertain VRAM estimate.
    add_model(&mut reg, "idle2", &dir_i2);
    let hi1 = reg.acquire("idle").unwrap();
    let weak_i1 = Arc::downgrade(&hi1.model);
    drop(hi1);
    set_ledger(
        &mut reg,
        "idle",
        10 * MIB,
        50 * MIB,
        WorkspaceMemory::default(),
    );
    let now = Instant::now();
    reg.entries
        .get_mut("idle")
        .unwrap()
        .loaded
        .as_mut()
        .unwrap()
        .last_used = now - Duration::from_secs(10);

    let hi2 = reg.acquire("idle2").unwrap();
    let weak_i2 = Arc::downgrade(&hi2.model);
    drop(hi2);
    set_ledger(
        &mut reg,
        "idle2",
        5 * MIB,
        10 * MIB,
        WorkspaceMemory::default(),
    );
    reg.entries
        .get_mut("idle2")
        .unwrap()
        .loaded
        .as_mut()
        .unwrap()
        .last_used = now;

    *watched.lock().unwrap() = vec![weak_p.clone(), weak_i1.clone(), weak_i2.clone()];
    let _ = reg.ensure_loaded("newcomer");
    let at_entry2 = observed_counts.lock().unwrap().clone();
    assert_eq!(
        at_entry2,
        vec![1, 0, 1],
        "Case A minimal victims: evict only oldest idle needed for combined shortage, keep newer idle"
    );

    let _ = fs::remove_dir_all(&dir_p);
    let _ = fs::remove_dir_all(&dir_i);
    let _ = fs::remove_dir_all(&dir_i2);
    let _ = fs::remove_dir_all(&dir_n);
}

#[test]
fn r7c1_case_b_cold_unknown_split_preserves_idle_and_distinguishes_history() {
    let dir_i = build_tiny_model("r7c1-b-idle", 0x2020_0001);
    let dir_p = build_tiny_model("r7c1-b-pin", 0x2020_0002);
    let dir_n = build_tiny_model("r7c1-b-new", 0x2020_0003);

    // Exact Case B arithmetic counterexample:
    // Caps H=64 MiB, V=128 MiB. One idle resident I=(10,50). Incoming cold N est=60 MiB.
    // Loader fails: healthy resident I MUST survive (not evicted by double-counting 60 on both tiers).
    let fail_loader = Arc::new(AtomicBool::new(false));
    let idle_alive_at_entry = Arc::new(AtomicUsize::new(99));
    let watched: Arc<Mutex<Option<Weak<Model>>>> = Arc::new(Mutex::new(None));
    let fl = Arc::clone(&fail_loader);
    let obs = Arc::clone(&idle_alive_at_entry);
    let w = Arc::clone(&watched);

    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_host_bytes: Some(64 * MIB),
            max_vram_bytes: Some(128 * MIB),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |p| {
            if let Some(weak) = w.lock().unwrap().as_ref() {
                obs.store(weak.strong_count(), Ordering::SeqCst);
            }
            if fl.load(Ordering::SeqCst) {
                return Err(Error::Invalid("simulated cold load error".into()));
            }
            Model::load(p)
        },
    );
    add_model(&mut reg, "idle", &dir_i);
    add_model(&mut reg, "newcomer", &dir_n);

    let hi = reg.acquire("idle").unwrap();
    let weak_i = Arc::downgrade(&hi.model);
    drop(hi);
    set_ledger(
        &mut reg,
        "idle",
        10 * MIB,
        50 * MIB,
        WorkspaceMemory::default(),
    );
    reg.entries.get_mut("newcomer").unwrap().estimated_bytes = 60 * MIB;
    reg.entries.get_mut("newcomer").unwrap().last_footprint = None;

    *watched.lock().unwrap() = Some(weak_i.clone());
    fail_loader.store(true, Ordering::SeqCst);
    assert!(reg.ensure_loaded("newcomer").is_err());
    assert_eq!(
        idle_alive_at_entry.load(Ordering::SeqCst),
        1,
        "Case B: cold 60 MiB load with idle (10,50) under (64,128) must not double-charge and evict idle"
    );
    assert_eq!(weak_i.strong_count(), 1);
    assert_eq!(reg.evictions, 0);
    assert_eq!(reg.charge().host, 10 * MIB);
    assert_eq!(reg.charge().device, 50 * MIB);

    // Real GPU switch contrast: under (64, 128), idle GPU model (0, 100) + cold incoming 60
    // exceeds VRAM under VRAM-first estimate (100+60=160 > 128) -> DOES pre-evict idle before load.
    set_ledger(&mut reg, "idle", 0, 100 * MIB, WorkspaceMemory::default());
    assert!(reg.ensure_loaded("newcomer").is_err());
    assert_eq!(
        idle_alive_at_entry.load(Ordering::SeqCst),
        0,
        "VRAM-first cold estimate must pre-evict idle GPU resident (0,100) for 60 MiB load under V=128"
    );
    assert_eq!(weak_i.strong_count(), 0);
    assert_eq!(reg.evictions, 1);

    // Reload idle (10,50) and contrast with known historical observation (last_footprint: H=60, V=0):
    // Now host projection is 10+60=70 > 64 -> pre-eviction of idle IS justified before loader runs.
    fail_loader.store(false, Ordering::SeqCst);
    let hi2 = reg.acquire("idle").unwrap();
    let weak_i2 = Arc::downgrade(&hi2.model);
    drop(hi2);
    set_ledger(
        &mut reg,
        "idle",
        10 * MIB,
        50 * MIB,
        WorkspaceMemory::default(),
    );
    reg.entries.get_mut("newcomer").unwrap().last_footprint = Some(ObservedFootprint {
        host_bytes: 60 * MIB,
        vram_bytes: 0,
        shared: WorkspaceMemory::default(),
        estimated_bytes: 60 * MIB,
    });
    *watched.lock().unwrap() = Some(weak_i2.clone());
    fail_loader.store(true, Ordering::SeqCst);
    assert!(reg.ensure_loaded("newcomer").is_err());
    assert_eq!(
        idle_alive_at_entry.load(Ordering::SeqCst),
        0,
        "Known historical host footprint (60,0) must pre-evict idle (10,50) under H=64"
    );
    assert_eq!(weak_i2.strong_count(), 0);
    assert_eq!(reg.evictions, 2);

    // Contrast stale last_footprint vs pinned resident: if pinned holds H=50,V=0 and newcomer's
    // stale last_footprint was H=60,V=0 (combined 50+60=110 <= 192), prepare_load must NOT
    // falsely reject early 409 from stale history; loader still runs so a changed split can succeed.
    add_model(&mut reg, "pinned", &dir_p);
    fail_loader.store(false, Ordering::SeqCst);
    let hp = reg.acquire("pinned").unwrap();
    drop(hp);
    reg.pin("pinned").unwrap();
    set_ledger(&mut reg, "pinned", 50 * MIB, 0, WorkspaceMemory::default());
    *watched.lock().unwrap() = None;
    fail_loader.store(true, Ordering::SeqCst);
    let err = reg
        .ensure_loaded("newcomer")
        .err()
        .expect("simulated cold load error");
    assert!(
        err.message.contains("simulated cold load error"),
        "Stale last_footprint must not hard-reject early 409 when combined cap permits a changed split; got: {}",
        err.json()
    );

    let _ = fs::remove_dir_all(&dir_i);
    let _ = fs::remove_dir_all(&dir_p);
    let _ = fs::remove_dir_all(&dir_n);
}

#[test]
fn r7c1_server_acquire_and_change_residency_refresh_budget_after_pre_eviction_failure() {
    let dir_a = build_tiny_model("r7c1-srv-a", 0x3030_0001);
    let dir_b = build_tiny_model("r7c1-srv-b", 0x3030_0002);
    let one_size = dir_bytes(&dir_a);
    let fail_beta = Arc::new(AtomicBool::new(false));
    let fb = Arc::clone(&fail_beta);
    let path_b = dir_b.clone();

    let sample = Model::load(&dir_a).unwrap();
    let sess = sample.session_memory(64).unwrap();
    let sh = sample.shared_memory(64, 1).unwrap();
    drop(sample);
    let cap_one = one_size + sh.host + sess.host + one_size / 2;

    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: Some(0),
            max_host_bytes: Some(cap_one),
            idle_ttl: None,
            default_context: Some(64),
            generation: gen_opts(),
        },
        move |p| {
            if p == path_b && fb.load(Ordering::SeqCst) {
                return Err(Error::Invalid("beta load failed after pre-eviction".into()));
            }
            Model::load(p)
        },
    );
    add_model(&mut reg, "alpha", &dir_a);
    add_model(&mut reg, "beta", &dir_b);
    reg.entries.get_mut("beta").unwrap().estimated_bytes = cap_one - one_size / 4;

    let mut server = Server::scheduled(reg, SchedulingConfig::default()).unwrap();
    let ha = server.acquire("alpha").unwrap();
    drop(ha);
    let synthetic_shared = WorkspaceMemory {
        host: 16 * MIB,
        device: 0,
    };
    server
        .registry
        .entries
        .get_mut("alpha")
        .unwrap()
        .loaded
        .as_mut()
        .unwrap()
        .shared = synthetic_shared;
    server.state.budget.refresh(server.registry.shared(), None);
    assert_eq!(server.state.budget.used(), 16 * MIB);

    // 1. Server::acquire("beta") pre-evicts alpha, then beta's loader fails.
    //    budget.used() MUST drop to 0 immediately (before any route() runs).
    fail_beta.store(true, Ordering::SeqCst);
    assert!(server.acquire("beta").is_err());
    assert_eq!(server.registry.shared().total(), 0);
    assert_eq!(server.registry.active_id(), None);
    assert_eq!(
        server.state.budget.used(),
        0,
        "Server::acquire early error after pre-eviction must refresh budget"
    );
    let health = server.health(None).unwrap();
    assert!(health.contains(r#""workspace_reserved_bytes":0"#));
    assert!(health.contains(r#""active_model":null"#));

    // 2. Reload alpha cleanly, then fail via change_residency("beta", true) (/v1/models/load).
    let ha2 = server.acquire("alpha").unwrap();
    drop(ha2);
    server
        .registry
        .entries
        .get_mut("alpha")
        .unwrap()
        .loaded
        .as_mut()
        .unwrap()
        .shared = synthetic_shared;
    server.state.budget.refresh(server.registry.shared(), None);
    assert_eq!(server.state.budget.used(), 16 * MIB);

    assert!(server.change_residency("beta", true).is_err());
    assert_eq!(
        server.state.budget.used(),
        0,
        "Server::change_residency error after pre-eviction must refresh budget"
    );

    // 3. Healthy retry succeeds cleanly.
    let ha3 = server.acquire("alpha").unwrap();
    assert_eq!(server.registry.active_id(), Some("alpha"));
    drop(ha3);

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}
