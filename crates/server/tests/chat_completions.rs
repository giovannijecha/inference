//! End-to-end loopback HTTP integration tests for OpenAI `/v1/chat/completions`,
//! JSON Schema constrained decoding, streaming SSE, and explicit `profile` reporting.

use std::{
    env, fs,
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
    process,
    sync::atomic::{AtomicU64, Ordering},
    thread,
};

use inference_engine::json::{self, Value};
use inference_engine::{GenerationOptions, Model};
use inference_server::{SchedulingConfig, Server, ServerConfig, bind};

fn temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("inference-chatapi-{}-{}-{tag}", process::id(), id));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn byte_to_gpt2_char(b: u8) -> char {
    let mut special = 0x100u32;
    for byte in 0u16..=255 {
        let printable = matches!(byte as u8, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        if byte as u8 == b {
            return char::from_u32(if printable { u32::from(b) } else { special }).unwrap();
        }
        if !printable {
            special += 1;
        }
    }
    unreachable!()
}

/// Builds a tiny valid 1-layer Nanbeige Safetensors checkpoint directory on disk.
fn build_tiny_nanbeige_dir(tag: &str) -> PathBuf {
    let dir = temp_dir(tag);
    let vocab = 260usize;
    let width = 64usize;
    let hidden = 64usize;
    let heads_q = 2usize;
    let heads_kv = 1usize;
    let head_dim = 32usize;

    let mut vocab_entries = Vec::with_capacity(256);
    for b in 0u16..256 {
        let ch = byte_to_gpt2_char(b as u8);
        vocab_entries.push(format!("{}:{b}", json::quote(&ch.to_string())));
    }
    let tok_json = format!(
        r#"{{
          "model": {{"type":"BPE","vocab":{{{}}},"merges":[]}},
          "added_tokens": [
            {{"id":256,"content":"<|endoftext|>","special":true}},
            {{"id":257,"content":"<|im_start|>","special":true}},
            {{"id":258,"content":"<|im_end|>","special":true}}
          ],
          "pre_tokenizer": {{"type":"Split","pattern":{{"Regex":"(?i:'s)|\\p{{N}}|"}}}}
        }}"#,
        vocab_entries.join(",")
    );
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>"}"#,
    )
    .unwrap();
    fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
              "model_type": "nanbeige",
              "vocab_size": {vocab},
              "hidden_size": {width},
              "intermediate_size": {hidden},
              "num_hidden_layers": 1,
              "num_attention_heads": {heads_q},
              "num_key_value_heads": {heads_kv},
              "head_dim": {head_dim},
              "rope_theta": 10000.0,
              "rms_norm_eps": 1e-6,
              "max_position_embeddings": 128,
              "tie_word_embeddings": true
            }}"#
        ),
    )
    .unwrap();

    // Build single model.safetensors with deterministic finite F32 weights.
    let mut payload = Vec::<u8>::new();
    let mut header_entries = Vec::<String>::new();
    let mut seed: u64 = 0x1234_5678_9abc_def1;
    let mut add_tensor = |name: &str, shape: &[usize]| {
        let count: usize = shape.iter().product();
        let start = payload.len();
        for _ in 0..count {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            let val = (u * 2.0 - 1.0) * 0.05;
            payload.extend_from_slice(&val.to_le_bytes());
        }
        let end = payload.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        header_entries.push(format!(
            r#"{}:{{"dtype":"F32","shape":[{}],"data_offsets":[{start},{end}]}}"#,
            json::quote(name),
            sh.join(",")
        ));
    };

    add_tensor("model.embed_tokens.weight", &[vocab, width]);
    add_tensor("model.norm.weight", &[width]);
    add_tensor("model.layers.0.input_layernorm.weight", &[width]);
    add_tensor("model.layers.0.post_attention_layernorm.weight", &[width]);
    add_tensor(
        "model.layers.0.self_attn.q_proj.weight",
        &[heads_q * head_dim, width],
    );
    add_tensor(
        "model.layers.0.self_attn.k_proj.weight",
        &[heads_kv * head_dim, width],
    );
    add_tensor(
        "model.layers.0.self_attn.v_proj.weight",
        &[heads_kv * head_dim, width],
    );
    add_tensor(
        "model.layers.0.self_attn.o_proj.weight",
        &[width, heads_q * head_dim],
    );
    add_tensor("model.layers.0.mlp.gate_proj.weight", &[hidden, width]);
    add_tensor("model.layers.0.mlp.up_proj.weight", &[hidden, width]);
    add_tensor("model.layers.0.mlp.down_proj.weight", &[width, hidden]);

    let header = format!("{{{}}}", header_entries.join(","));
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header.as_bytes());
    st.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), st).unwrap();
    dir
}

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
fn chat_completions_health_json_schema_and_streaming_end_to_end() {
    let dir = build_tiny_nanbeige_dir("e2e");
    let model = Model::load(&dir).unwrap();
    assert_eq!(model.profile().name(), "strict");
    assert!(model.supports_chat());

    let listener = bind(0).unwrap();
    let port = listener.local_addr().unwrap().port();

    let handle = thread::spawn(move || {
        let mut server = Server::new(
            model.into(),
            ServerConfig {
                model_id: "nanbeige-tiny".into(),
                context: 128,
                generation: GenerationOptions {
                    max_new_tokens: 32,
                    ..Default::default()
                },
            },
        )
        .unwrap()
        .with_access(access::fixture())
        .unwrap();
        for _ in 0..6 {
            let (stream, _) = listener.accept().unwrap();
            let _ = server.serve_connection(stream);
        }
    });

    // 1. GET /health exposes explicit profile=strict and capabilities
    let (h1, b1) = http_call(port, "GET", "/health?detail=1", None);
    assert!(h1.starts_with("HTTP/1.1 200 OK"));
    let health = json::parse(&b1).unwrap();
    assert_eq!(
        health.get("profile").and_then(Value::as_str),
        Some("strict")
    );
    assert!(health.get("sessions").is_none());
    assert!(health.get("session_limit").is_none());

    for (method, path, body) in [
        ("POST", "/v1/sessions", Some(r#"{"model":"nanbeige-tiny"}"#)),
        ("GET", "/v1/sessions/old", None),
    ] {
        let (headers, response) = http_call(port, method, path, body);
        assert!(headers.starts_with("HTTP/1.1 404"), "{headers}");
        assert!(response.contains("route_not_found"));
    }

    // 2. POST /v1/chat/completions with json_schema guarantees schema-valid JSON
    let schema_req = r#"{
      "model": "nanbeige-tiny",
      "messages": [{"role":"user","content":"Return ok"}],
      "response_format": {
        "type": "json_schema",
        "json_schema": {
          "name": "flag",
          "schema": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
          }
        }
      },
      "max_tokens": 24
    }"#;
    let (h2, b2) = http_call(port, "POST", "/v1/chat/completions", Some(schema_req));
    assert!(h2.starts_with("HTTP/1.1 200 OK"), "{h2}\n{b2}");
    assert!(h2.contains("X-Inference-Profile: strict"));
    let resp = json::parse(&b2).unwrap();
    assert_eq!(resp.get("profile").and_then(Value::as_str), Some("strict"));
    let content = resp.get("choices").and_then(Value::as_array).unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .and_then(Value::as_str)
        .unwrap();
    let parsed_content = json::parse(content).expect("constrained output must be valid JSON");
    assert!(parsed_content.get("ok").and_then(Value::as_bool).is_some());
    assert_eq!(parsed_content.as_object().unwrap().len(), 1);

    // 3. POST /v1/chat/completions streaming SSE emits chunks, usage, and [DONE]
    let stream_req = r#"{
      "model": "nanbeige-tiny",
      "messages": [{"role":"user","content":"Hello"}],
      "max_tokens": 6,
      "stream": true
    }"#;
    let (h3, b3) = http_call(port, "POST", "/v1/chat/completions", Some(stream_req));
    assert!(h3.starts_with("HTTP/1.1 200 OK"), "{h3}");
    assert!(h3.contains("text/event-stream"));
    assert!(h3.contains("X-Inference-Profile: strict"));
    assert!(b3.contains("chat.completion.chunk"));
    assert!(b3.contains("\"profile\":\"strict\""));
    assert!(b3.contains("data: [DONE]"));

    // 4. Reject invalid request cleanly with HTTP 400
    let (h4, _) = http_call(
        port,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"nanbeige-tiny","messages":[],"n":1}"#),
    );
    assert!(h4.starts_with("HTTP/1.1 400"));

    handle.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_chat_completions_chunked_prefill_streaming_and_schema() {
    let dir = build_tiny_nanbeige_dir("concurrent-e2e");
    let model = Model::load(&dir).unwrap();
    let listener = bind(0).unwrap();
    let port = listener.local_addr().unwrap().port();
    let dir_cleanup = dir.clone();

    thread::spawn(move || {
        let mut server = Server::with_scheduling(
            model.into(),
            ServerConfig {
                model_id: "nanbeige-tiny".into(),
                context: 128,
                generation: GenerationOptions {
                    max_new_tokens: 24,
                    ..Default::default()
                },
            },
            SchedulingConfig {
                max_active: 4,
                max_batch: 1,
                max_pending: 16,
                workspace_mib: 512,
                prefill_quantum: Some(8),
                timing: false,
            },
        )
        .unwrap()
        .with_access(access::fixture())
        .unwrap();
        let _ = server.run(&listener);
    });

    // Launch 4 concurrent /v1/chat/completions requests (2 SSE, 1 JSON, 1 JSON Schema)
    let bodies = [
        r#"{"model":"nanbeige-tiny","messages":[{"role":"user","content":"Hello world one two three"}],"max_tokens":6,"stream":true,"stream_options":{"include_usage":true}}"#,
        r#"{"model":"nanbeige-tiny","messages":[{"role":"user","content":"Another concurrent stream prompt"}],"max_tokens":6,"stream":true}"#,
        r#"{"model":"nanbeige-tiny","messages":[{"role":"user","content":"Non-streaming concurrent request"}],"max_tokens":6,"stream":false}"#,
        r#"{"model":"nanbeige-tiny","messages":[{"role":"user","content":"Return ok"}],"response_format":{"type":"json_schema","json_schema":{"name":"flag","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}},"max_tokens":20}"#,
    ];
    let clients: Vec<_> = bodies
        .iter()
        .map(|&body| {
            let b = body.to_owned();
            thread::spawn(move || http_call(port, "POST", "/v1/chat/completions", Some(&b)))
        })
        .collect();
    let results: Vec<_> = clients.into_iter().map(|h| h.join().unwrap()).collect();

    assert!(
        results[0].0.starts_with("HTTP/1.1 200 OK"),
        "{}",
        results[0].0
    );
    assert!(results[0].0.contains("text/event-stream"));
    assert!(results[0].1.contains("prompt_tokens_details"));
    assert!(results[0].1.contains("data: [DONE]"));

    assert!(
        results[1].0.starts_with("HTTP/1.1 200 OK"),
        "{}",
        results[1].0
    );
    assert!(results[1].1.contains("data: [DONE]"));

    assert!(
        results[2].0.starts_with("HTTP/1.1 200 OK"),
        "{}",
        results[2].0
    );
    let r2 = json::parse(&results[2].1).unwrap();
    assert!(
        r2.get("usage")
            .unwrap()
            .get("prompt_tokens_details")
            .is_some()
    );

    assert!(
        results[3].0.starts_with("HTTP/1.1 200 OK"),
        "{}",
        results[3].0
    );
    let r3 = json::parse(&results[3].1).unwrap();
    let content = r3.get("choices").and_then(Value::as_array).unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .and_then(Value::as_str)
        .unwrap();
    let parsed = json::parse(content).expect("concurrent json_schema output must be valid JSON");
    assert!(parsed.get("ok").and_then(Value::as_bool).is_some());

    let (hh, hb) = http_call(port, "GET", "/health?detail=1", None);
    assert!(hh.starts_with("HTTP/1.1 200 OK"), "{hh}");
    let health = json::parse(&hb).unwrap();
    assert!(health.get("kv_blocks_total").is_some());
    assert!(health.get("prefix_cache_cached_tokens").is_some());
    assert!(health.get("preemptions").is_some());
    assert!(health.get("peak_active").is_some());

    let _ = fs::remove_dir_all(&dir_cleanup);
}
