use std::{
    collections::BTreeMap,
    fs,
    process::{Child, Command, Stdio},
    sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use inference_engine::json::{self, Value};

use super::{
    args::{Args, Result},
    evidence::{self, Counts, Evidence, Fingerprints, Summary},
    http::{Client, StreamResult},
    monitor::{self, Monitor},
    plan::{self, Job, Probe},
    preflight,
};

mod status;
use status::{cache_status, drain, metric, status, string_field, wait_save};

struct Service(Child);

impl Service {
    fn start(args: &Args, client: &Client) -> Result<Self> {
        client.ensure_free()?;
        let child = Command::new(&args.executable)
            .arg("--config")
            .arg(&args.config)
            .arg("serve")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("start service: {e}"))?;
        let mut service = Self(child);
        let deadline = Instant::now() + Duration::from_secs(300);
        loop {
            if let Some(exit) = service.0.try_wait().map_err(|e| e.to_string())? {
                return Err(format!("service exited during startup: {exit}"));
            }
            if let Ok(body) = client.expect_json("GET", "/health", "") {
                let doc = json::parse(&body).map_err(|e| e.to_string())?;
                if doc.get("status").and_then(Value::as_str) == Some("ok") {
                    return Ok(service);
                }
            }
            if Instant::now() >= deadline {
                return Err("service readiness timed out".into());
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    fn pid(&self) -> u32 {
        self.0.id()
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub fn run(args: Args) -> Result<()> {
    if !cfg!(target_os = "linux") {
        return Err("run this harness in Linux / WSL".into());
    }
    preflight::check(&args)?;
    let fingerprints = Fingerprints::read(&args.config, &args.executable)?;
    let token = fs::read_to_string(&args.token_file).map_err(|e| e.to_string())?;
    let client = Client::new(
        &args.endpoint,
        token.trim_end_matches(['\r', '\n']).to_owned(),
    )?;
    let mut service = None;
    for &block in &args.blocks {
        if fingerprints.verified(&args.out, block)? {
            if !args.resume {
                return Err(format!(
                    "block {block} has a receipt; use --resume or another output directory"
                ));
            }
            println!("block {block}: verified receipt already present");
            evidence::check_trend(&args.out, block)?;
            continue;
        }
        if service.is_none() {
            service = Some(Service::start(&args, &client)?);
        }
        println!("block {block}: starting");
        run_block(&args, &client, &mut service, &fingerprints, block)?;
        if let Err(error) = evidence::check_trend(&args.out, block) {
            let _ = fs::remove_file(args.out.join(format!("block-{block:02}/receipt.json")));
            return Err(error);
        }
        println!("block {block}: verified");
    }
    Ok(())
}

fn run_block(
    args: &Args,
    client: &Client,
    service: &mut Option<Service>,
    fingerprints: &Fingerprints,
    block: u8,
) -> Result<()> {
    let mut evidence = Evidence::open(&args.out, block)?;
    let cache = client.expect_json("POST", "/admin/v1/cache/clear", r#"{"all":true}"#)?;
    evidence.snapshot("cache_clear", "all", &cache)?;
    let pid = service.as_ref().ok_or("service missing")?.pid();
    let baseline = monitor::capture(pid)?;
    let idle = (0..5)
        .map(|_| monitor::capture(pid))
        .collect::<Result<Vec<_>>>()?;
    let mut monitor = Some(Monitor::start(pid));
    let mut samples = Vec::new();
    let mut counts = Counts::default();
    let mut hashes = BTreeMap::<u8, String>::new();
    let mut fifth = None;
    for (group_index, group) in plan::GROUPS.iter().enumerate() {
        if block.is_multiple_of(3) && group_index >= 4 {
            samples.extend(monitor.take().ok_or("monitor missing")?.finish()?);
            drop(service.take());
            *service = Some(Service::start(args, client)?);
            counts.restarts += 1;
            monitor = Some(Monitor::start(service.as_ref().unwrap().pid()));
            evidence.snapshot(
                "restart_health",
                "all",
                &client.expect_json("GET", "/health", "")?,
            )?;
        }
        for &cycle in *group {
            let model = plan::CYCLES[cycle];
            let body = format!(r#"{{"model":{}}}"#, json::quote(model));
            client.expect_json("POST", "/admin/v1/models/load", &body)?;
            counts.loads += 1;
            evidence.snapshot("loaded", model, &status(client, model)?)?;
        }
        for &cycle in *group {
            let model = plan::CYCLES[cycle];
            for probe in plan::PROBES.iter().copied().filter(|p| p.model == model) {
                run_probe(
                    client,
                    &mut evidence,
                    &mut counts,
                    &mut hashes,
                    cycle,
                    probe,
                )?;
            }
        }
        let mut batches = Vec::new();
        let mut plateau = Vec::new();
        for &cycle in *group {
            let mut cycle_jobs = plan::jobs(cycle, group_index < 4 && cycle == group[0]);
            if cycle >= 4 {
                let index = cycle_jobs
                    .iter()
                    .position(|job| job.api == plan::Api::Chat && job.ordinal == 21)
                    .ok_or("missing fixed cache repeat")?;
                plateau.push(cycle_jobs.remove(index));
            }
            batches.push(cycle_jobs);
        }
        let mut jobs = Vec::new();
        for index in 0..batches.iter().map(Vec::len).max().unwrap_or(0) {
            for batch in &batches {
                if let Some(job) = batch.get(index) {
                    jobs.push(job.clone());
                }
            }
        }
        let busy_model = if group_index < 4 {
            Some(plan::CYCLES[group[0]])
        } else {
            None
        };
        run_jobs(client, &mut evidence, &mut counts, jobs, busy_model)?;
        for job in plateau {
            drain(client)?;
            let before = cache_status(client)?;
            evidence.snapshot("plateau_before", job.model(), &before)?;
            let response = client.stream(&job, None)?;
            evidence.event(
                job.cycle,
                job.api,
                "plateau_repeat",
                response.status,
                response.deltas,
            )?;
            counts.record(job.api, false);
            drain(client)?;
            let after = cache_status(client)?;
            evidence.snapshot("plateau_after", job.model(), &after)?;
            if metric(&before, "entries")? != metric(&after, "entries")?
                || metric(&before, "bytes")? != metric(&after, "bytes")?
            {
                return Err(format!(
                    "SSD cache grew on fixed repeated key for {}",
                    job.model()
                ));
            }
        }
        drain(client)?;
        for &cycle in *group {
            let model = plan::CYCLES[cycle];
            let before_unload = status(client, model)?;
            evidence.snapshot("before_unload", model, &before_unload)?;
            if metric(&before_unload, "disk_cache_pending")? != 0
                || metric(&before_unload, "disk_cache_errors")? != 0
            {
                return Err(format!(
                    "model {model}: pending cache writes or disk cache errors"
                ));
            }
            let body = format!(r#"{{"model":{}}}"#, json::quote(model));
            let reply = client.expect_json("POST", "/admin/v1/models/unload", &body)?;
            let doc = json::parse(&reply).map_err(|e| e.to_string())?;
            if doc.get("unloaded").and_then(Value::as_bool) != Some(true) {
                return Err(format!("model {model} was not resident at unload"));
            }
            counts.unloads += 1;
            evidence.snapshot("unloaded", model, &status(client, model)?)?;
            if counts.unloads == 5 {
                drain(client)?;
                fifth = Some(monitor::capture(service.as_ref().unwrap().pid())?);
                evidence.snapshot("fifth_unload", "all", &cache_status(client)?)?;
            }
        }
    }
    drain(client)?;
    let settled = monitor::capture(service.as_ref().unwrap().pid())?;
    let cache = cache_status(client)?;
    evidence.snapshot("settled_cache", "all", &cache)?;
    for model in plan::MODELS {
        let data = status(client, model)?;
        evidence.snapshot("settled_model", model, &data)?;
        if metric(&data, "active")? != 0 || metric(&data, "pending")? != 0 {
            return Err(format!("model {model}: service did not drain"));
        }
    }
    samples.extend(monitor.take().ok_or("monitor missing")?.finish()?);
    let cache_doc = json::parse(&cache).map_err(|e| e.to_string())?;
    let field = |key| {
        cache_doc
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("missing cache {key}"))
    };
    evidence.complete(Summary {
        block,
        fingerprints,
        counts: &counts,
        baseline,
        fifth: fifth.ok_or("missing fifth unload sample")?,
        settled,
        idle: &idle,
        samples: &samples,
        cache_entries: field("entries")?,
        cache_bytes: field("bytes")?,
        cache_limit_mib: field("limit_mib")?,
    })
}

fn run_probe(
    client: &Client,
    evidence: &mut Evidence,
    counts: &mut Counts,
    hashes: &mut BTreeMap<u8, String>,
    cycle: usize,
    probe: Probe,
) -> Result<()> {
    let before = status(client, probe.model)?;
    let result = client.stream_body(
        probe.api,
        probe.api.path(),
        &plan::probe_body(probe),
        false,
        None,
    );
    let result = match result {
        Ok(result) => result,
        Err(error) => {
            evidence.event(cycle, probe.api, "error", 0, 0)?;
            return Err(error);
        }
    };
    evidence.event(
        cycle,
        probe.api,
        if cycle < 4 {
            "cold_probe"
        } else {
            "restore_probe"
        },
        result.status,
        result.deltas,
    )?;
    counts.record(probe.api, false);
    let after = if cycle < 4 {
        wait_save(client, probe.model, metric(&before, "disk_cache_saves")?)?
    } else {
        status(client, probe.model)?
    };
    evidence.snapshot(
        if cycle < 4 { "saved" } else { "restored" },
        probe.model,
        &after,
    )?;
    let hash = string_field(&after, "last_ids_sha256")?.to_owned();
    if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("probe {} did not record output IDs", probe.key));
    }
    if cycle < 4 {
        hashes.insert(probe.key, hash);
    } else {
        if metric(&after, "disk_cache_hits")? <= metric(&before, "disk_cache_hits")? {
            return Err(format!("probe {} had no fresh disk cache hit", probe.key));
        }
        if hashes.get(&probe.key) != Some(&hash) {
            return Err(format!(
                "probe {} output IDs changed after disk restore",
                probe.key
            ));
        }
        counts.probes += 1;
    }
    Ok(())
}

fn run_jobs(
    client: &Client,
    evidence: &mut Evidence,
    counts: &mut Counts,
    mut jobs: Vec<Job>,
    busy_model: Option<&str>,
) -> Result<()> {
    if let Some(model) = busy_model {
        let index = jobs
            .iter()
            .position(|job| job.busy)
            .ok_or("missing busy request")?;
        let job = jobs.remove(index);
        let busy_job = job.clone();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let worker = client.clone();
        let result = thread::spawn(move || {
            worker
                .stream(&job, Some((started_tx, release_rx)))
                .map(|response| (job, response))
        });
        started_rx
            .recv_timeout(Duration::from_secs(120))
            .map_err(|e| format!("busy stream did not start: {e}"))?;
        let body = format!(r#"{{"model":{}}}"#, json::quote(model));
        let (status, rejection) = client.json("POST", "/admin/v1/models/unload", &body)?;
        release_tx.send(()).map_err(|e| e.to_string())?;
        let response = result
            .join()
            .map_err(|_| "busy worker panicked".to_owned())?;
        let (job, response) = match response {
            Ok(value) => value,
            Err(error) => {
                evidence.event(busy_job.cycle, busy_job.api, "error", 0, 0)?;
                return Err(format!("busy generation: {error}"));
            }
        };
        evidence.event(
            job.cycle,
            job.api,
            "busy_complete",
            response.status,
            response.deltas,
        )?;
        counts.record(job.api, false);
        let error = json::parse(&rejection).map_err(|e| e.to_string())?;
        let code = error
            .get("error")
            .and_then(|v| v.get("code"))
            .and_then(Value::as_str);
        if status != 409 || code != Some("model_busy") {
            return Err(format!(
                "busy unload returned HTTP {status} / {code:?}, expected model_busy"
            ));
        }
        counts.busy_rejected += 1;
    }
    let next = AtomicUsize::new(0);
    let barrier = Barrier::new(9);
    let mut outcomes = Vec::new();
    thread::scope(|scope| {
        let mut workers = Vec::new();
        for _ in 0..8 {
            let client = client.clone();
            let jobs = &jobs;
            let next = &next;
            let barrier = &barrier;
            workers.push(scope.spawn(move || {
                let mut results = Vec::new();
                barrier.wait();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(index) else {
                        break;
                    };
                    results.push((job.clone(), client.stream(job, None)));
                }
                results
            }));
        }
        barrier.wait();
        for worker in workers {
            outcomes.extend(
                worker
                    .join()
                    .map_err(|_| "request worker panicked".to_owned())?,
            );
        }
        Ok::<(), String>(())
    })?;
    let mut first_error = None;
    for (job, result) in outcomes {
        match result {
            Ok(StreamResult { status, deltas }) => {
                evidence.event(
                    job.cycle,
                    job.api,
                    if job.cut {
                        "cut_3"
                    } else if job.tool {
                        "tool"
                    } else {
                        "complete"
                    },
                    status,
                    deltas,
                )?;
                counts.record(job.api, job.cut);
            }
            Err(error) => {
                evidence.event(job.cycle, job.api, "error", 0, 0)?;
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    if let Some(error) = first_error {
        Err(error)
    } else {
        Ok(())
    }
}
