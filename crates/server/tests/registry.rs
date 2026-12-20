//! End-to-end tests for the multi-model registry: lazy load, switching,
//! explicit `/v1/models/load` & `/v1/models/unload`, LRU idle eviction,
//! `503 budget_exceeded`, and `409 model_busy` / `409 memory_pinned`.

use std::{
    fs,
    io::{Read, Write},
    net::TcpStream,
    thread,
    time::Duration,
};

use inference_engine::json::{self, Value};
use inference_engine::{GenerationOptions, Model};
use inference_server::{ModelRegistry, ModelSpec, RegistryConfig, Server, bind};

#[path = "support/registry.rs"]
mod fixture;
use fixture::build_tiny_model_dir;

#[path = "support/access.rs"]
mod access;
fn http_call(port: u16, method: &str, path: &str, body: Option<&str>) -> (String, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let auth = access::header(path);
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Connection: close\r\n\r\n"
        ),
    };
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap();
    (head.to_string(), resp_body.to_string())
}

#[test]
fn registry_lazy_load_lru_eviction_and_explicit_unload_over_http() {
    let dir_a = build_tiny_model_dir("model-a", 0x1111_2222_3333_4445);
    let dir_b = build_tiny_model_dir("model-b", 0x5555_6666_7777_8889);
    let one_size: usize = fs::read_dir(&dir_a)
        .unwrap()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len() as usize)
        .sum();
    // Admit the first resident plus one real session, but not a second resident.
    let model = Model::load(&dir_a).unwrap();
    let capacity = one_size
        + model.shared_memory(64, 1).unwrap().host
        + model.session_memory(64).unwrap().host;
    assert!(capacity < 2 * one_size);
    drop(model);
    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_vram_bytes: None,
            max_host_bytes: Some(capacity),
            idle_ttl: None,
            default_context: Some(64),
            generation: GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
        },
        |path| Model::load(path),
    );
    reg.register(ModelSpec {
        id: "alpha".into(),
        path: dir_a.clone(),
        context: Some(64),
    })
    .unwrap();
    reg.register(ModelSpec {
        id: "beta".into(),
        path: dir_b.clone(),
        context: Some(64),
    })
    .unwrap();

    let listener = bind(0).unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let mut server = Server::from_registry(reg)
            .unwrap()
            .with_access(access::fixture())
            .unwrap();
        for _ in 0..7 {
            let (stream, _) = listener.accept().unwrap();
            let _ = server.serve_connection(stream);
        }
    });

    // 1. Both models start unloaded.
    let (h, b) = http_call(port, "GET", "/v1/models", None);
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");
    assert!(b.contains(r#""id":"alpha""#) && b.contains(r#""status":"unloaded""#));

    // 2. Chat completion on "alpha" lazily loads it.
    let req_a = r#"{"model":"alpha","messages":[{"role":"user","content":"Hi"}],"max_tokens":4}"#;
    let (h, b) = http_call(port, "POST", "/v1/chat/completions", Some(req_a));
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{b}");
    assert!(b.contains(r#""model":"alpha""#));

    // 3. Explicit load of "beta" triggers LRU eviction of idle "alpha" under 65 KB cap.
    let (h, b) = http_call(port, "POST", "/v1/models/load", Some(r#"{"model":"beta"}"#));
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{b}");
    let (h, b) = http_call(port, "GET", "/health?detail=1", None);
    assert!(h.starts_with("HTTP/1.1 200 OK"));
    let health = json::parse(&b).unwrap();
    assert_eq!(
        health.get("active_model").and_then(Value::as_str),
        Some("beta")
    );
    assert_eq!(
        health.get("model_evictions").and_then(Value::as_u64),
        Some(1)
    );
    let loaded = health
        .get("loaded_models")
        .and_then(Value::as_array)
        .unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].as_str(), Some("beta"));

    // 4. Explicit unload of "beta".
    let (h, b) = http_call(
        port,
        "POST",
        "/v1/models/unload",
        Some(r#"{"model":"beta"}"#),
    );
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}\n{b}");
    assert!(b.contains(r#""unloaded":true"#));

    // 5. Unknown model returns explicit 404.
    let (h, _) = http_call(
        port,
        "POST",
        "/v1/models/load",
        Some(r#"{"model":"missing"}"#),
    );
    assert!(h.starts_with("HTTP/1.1 404"), "{h}");

    // 6. Reload alpha directly to finish loop cleanly.
    let (h, _) = http_call(
        port,
        "POST",
        "/v1/models/load",
        Some(r#"{"model":"alpha"}"#),
    );
    assert!(h.starts_with("HTTP/1.1 200 OK"), "{h}");

    handle.join().unwrap();
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn registry_enforces_budget_503_and_pinned_conflict_409_and_ttl() {
    let dir_a = build_tiny_model_dir("pin-a", 0x9999_1111_2222_3335);
    let dir_b = build_tiny_model_dir("pin-b", 0xaaaa_bbbb_cccc_dddf);

    // 503 when single model exceeds cap (1024 bytes).
    let mut tiny_cap = ModelRegistry::new(
        RegistryConfig {
            max_host_bytes: Some(1024),
            generation: GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
            ..Default::default()
        },
        |path| Model::load(path),
    );
    tiny_cap
        .register(ModelSpec {
            id: "alpha".into(),
            path: dir_a.clone(),
            context: Some(128),
        })
        .unwrap();
    let err = tiny_cap
        .ensure_loaded("alpha")
        .err()
        .expect("must fail 503");
    assert!(err.json().contains("budget_exceeded"));

    let one_size: usize = fs::read_dir(&dir_a)
        .unwrap()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len() as usize)
        .sum();
    // 409 when loaded model is pinned and either unload or eviction is attempted.
    let mut reg = ModelRegistry::new(
        RegistryConfig {
            max_host_bytes: Some(one_size + one_size / 2),
            idle_ttl: Some(Duration::from_millis(1)),
            generation: GenerationOptions {
                max_new_tokens: 8,
                ..Default::default()
            },
            ..Default::default()
        },
        |path| Model::load(path),
    );
    reg.register(ModelSpec {
        id: "alpha".into(),
        path: dir_a.clone(),
        context: Some(128),
    })
    .unwrap();
    reg.register(ModelSpec {
        id: "beta".into(),
        path: dir_b.clone(),
        context: Some(128),
    })
    .unwrap();
    reg.ensure_loaded("alpha").unwrap();
    reg.pin("alpha").unwrap();
    let err_unload = reg.unload("alpha").unwrap_err();
    assert!(err_unload.json().contains("model_busy"));
    let err_evict = reg.ensure_loaded("beta").err().expect("must fail 409");
    assert!(err_evict.json().contains("memory_pinned"));

    // Unpinning allows idle TTL expiry to evict cleanly.
    reg.unpin("alpha");
    thread::sleep(Duration::from_millis(10));
    assert_eq!(reg.evict_expired(std::time::Instant::now()), 1);

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}
